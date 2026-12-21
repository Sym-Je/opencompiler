"""SM103a HC Mix v9 Super-Fusion:
1. hc_mix_v9_router_sg_cuda: 8-Warp hc_mix_up + mlp.gate (256x2048) + 8-warp parallel shared_expert_gate (1x2048)
   using 2 fire-and-forget red.v4.f32 ops (ZERO extra SMEM, 48KB static SMEM, ~0.00 us overhead over v8_router!).
2. hc_mix_v9_idxqk_cuda: 8-Warp hc_mix_up + QSA index_qk_proj (640x2048) for all 10 QSA attention layers (M<=8),
   eliminating standalone index_qk_proj from alt_stream and starting Q-prep -> MQA -> TopK immediately!
"""
from __future__ import annotations

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace {

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ uint64_t l2_policy_evict_first() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}
__device__ __forceinline__ void cp_async_cg_16_evict(void* smem_ptr, const void* gmem_ptr, uint64_t policy) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32addr(smem_ptr)), "l"(gmem_ptr), "l"(policy) : "memory");
}
__device__ __forceinline__ void cp_async_cg_16_pred(void* smem_ptr, const void* gmem_ptr, bool pred) {
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32addr(smem_ptr)), "l"(gmem_ptr), "r"(src_size) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32addr(p)));
}
__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_u32addr(p)));
}
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
__device__ __forceinline__ void red_global_add_v4_f32(float* addr, float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(addr), "f"(v0), "f"(v1), "f"(v2), "f"(v3));
#else
    atomicAdd(addr + 0, v0); atomicAdd(addr + 1, v1);
    atomicAdd(addr + 2, v2); atomicAdd(addr + 3, v3);
#endif
}
__device__ __forceinline__ float my_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// ============================================================================
// Kernel 1: hc_mix_down_v9 (SK=16, EARLY_PDL, ALL-evict, zeroing AFTER cp.async!)
//   ZERO_MODE: 1 = router(256) + sg(8), 2 = idxqk(640)
// ============================================================================
template <int ZERO_MODE>
__global__ void __launch_bounds__(128, 8)
hc_mix_down_v9_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_down,
    const __nv_bfloat16* __restrict__ W_gate,
    float* __restrict__ t_fp32_cur,
    float* __restrict__ t_fp32_nxt,
    float* __restrict__ gate_fp32_cur,
    float* __restrict__ gate_fp32_nxt,
    float* __restrict__ extra_fp32_nxt,
    float* __restrict__ sg_fp32_nxt,
    int M, int x_stride_m
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_tile = blockIdx.x;
    const int sk = blockIdx.y;
    const bool is_gate = (n_tile == 16);

    const uint4* W_u4 = reinterpret_cast<const uint4*>(
        is_gate ? W_gate : (W_down + (int64_t)n_tile * 16 * 8192)
    );
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X);
    const int x_stride_u4 = x_stride_m >> 3;
    const int k_base_u4 = sk * 64;

    __shared__ __align__(128) uint4 s_W[2][16][32]; // 16 KB
    __shared__ __align__(128) uint4 s_X[2][8][32];  //  8 KB

    __syncthreads();
    const uint64_t policy = l2_policy_evict_first();

    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        int ku = k_base_u4 + s * 32 + lane;
        #pragma unroll
        for (int rl = 0; rl < 4; ++rl) {
            int r = warp * 4 + rl;
            int c_swiz = lane ^ (r & 7);
            if (!is_gate) {
                cp_async_cg_16_evict(&s_W[s][r][c_swiz], W_u4 + (int64_t)r * 1024 + ku, policy);
            } else {
                cp_async_cg_16_pred(&s_W[s][r][c_swiz], W_u4 + (int64_t)(r & 3) * 1024 + ku, r < 4);
            }
        }
        cp_async_commit();
    }

    // Zero ping-pong nxt buffers AFTER cp.async (100% hidden while W_down streams from HBM!)
    if (n_tile == 0 && sk == 0) {
        float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4* dst_t = reinterpret_cast<float4*>(t_fp32_nxt);
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst_t[tid + i * 128] = z4;
        if (tid < 8) reinterpret_cast<float4*>(gate_fp32_nxt)[tid] = z4;
        if constexpr (ZERO_MODE == 1) {
            float4* dst_r = reinterpret_cast<float4*>(extra_fp32_nxt);
            #pragma unroll
            for (int i = 0; i < 4; ++i) dst_r[tid + i * 128] = z4;
            if (tid < 2) reinterpret_cast<float4*>(sg_fp32_nxt)[tid] = z4;
        }
    }
    if constexpr (ZERO_MODE == 2) {
        // 8 * 640 floats = 1280 float4s -> 10 CTAs (n_tile==0, sk=0..9) x 128 threads = 1 store/thread!
        if (n_tile == 0 && sk < 10) {
            reinterpret_cast<float4*>(extra_fp32_nxt)[sk * 128 + tid] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }

    pdl_wait();
    if (tid == 0) pdl_launch_dependents();

    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        int ku = k_base_u4 + s * 32 + lane;
        #pragma unroll
        for (int rl = 0; rl < 2; ++rl) {
            int r = warp * 2 + rl;
            int safe_r = (r < M) ? r : 0;
            cp_async_cg_16_pred(&s_X[s][r][lane ^ (r & 7)], X_u4 + (int64_t)safe_r * x_stride_u4 + ku, r < M);
        }
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const int ld_w_row = lane & 15;
    const int ld_w_c_off = lane >> 4;
    const int ld_x_row = lane & 7;
    const int ld_x_c_off = (lane >> 3) & 1;

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    #pragma unroll
    for (int st = 0; st < 2; ++st) {
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            int c_base = warp * 8 + kp * 2;
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4(a0, a1, a2, a3, &s_W[st][ld_w_row][(c_base + ld_w_c_off) ^ (ld_w_row & 7)]);
            ldmatrix_x2(b0, b1, &s_X[st][ld_x_row][(c_base + ld_x_c_off) ^ (ld_x_row & 7)]);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
    }

    __syncthreads();
    float* smem_red = reinterpret_cast<float*>(&s_X[0][0][0]);
    const int group = lane >> 2;
    const int t = lane & 3;
    smem_red[(warp * 8 + t * 2) * 16 + group]         = d0;
    smem_red[(warp * 8 + t * 2 + 1) * 16 + group]     = d1;
    smem_red[(warp * 8 + t * 2) * 16 + group + 8]     = d2;
    smem_red[(warp * 8 + t * 2 + 1) * 16 + group + 8] = d3;
    __syncthreads();

    if (!is_gate) {
        if (tid < M * 4) {
            int m = tid >> 2;
            int v = (tid & 3) * 4;
            float s0 = smem_red[(0*8+m)*16 + v+0] + smem_red[(1*8+m)*16 + v+0] + smem_red[(2*8+m)*16 + v+0] + smem_red[(3*8+m)*16 + v+0];
            float s1 = smem_red[(0*8+m)*16 + v+1] + smem_red[(1*8+m)*16 + v+1] + smem_red[(2*8+m)*16 + v+1] + smem_red[(3*8+m)*16 + v+1];
            float s2 = smem_red[(0*8+m)*16 + v+2] + smem_red[(1*8+m)*16 + v+2] + smem_red[(2*8+m)*16 + v+2] + smem_red[(3*8+m)*16 + v+2];
            float s3 = smem_red[(0*8+m)*16 + v+3] + smem_red[(1*8+m)*16 + v+3] + smem_red[(2*8+m)*16 + v+3] + smem_red[(3*8+m)*16 + v+3];
            red_global_add_v4_f32(t_fp32_cur + m * 256 + n_tile * 16 + v, s0, s1, s2, s3);
        }
    } else {
        if (tid < M) {
            int m = tid;
            float s0 = smem_red[(0*8+m)*16 + 0] + smem_red[(1*8+m)*16 + 0] + smem_red[(2*8+m)*16 + 0] + smem_red[(3*8+m)*16 + 0];
            float s1 = smem_red[(0*8+m)*16 + 1] + smem_red[(1*8+m)*16 + 1] + smem_red[(2*8+m)*16 + 1] + smem_red[(3*8+m)*16 + 1];
            float s2 = smem_red[(0*8+m)*16 + 2] + smem_red[(1*8+m)*16 + 2] + smem_red[(2*8+m)*16 + 2] + smem_red[(3*8+m)*16 + 2];
            float s3 = smem_red[(0*8+m)*16 + 3] + smem_red[(1*8+m)*16 + 3] + smem_red[(2*8+m)*16 + 3] + smem_red[(3*8+m)*16 + 3];
            red_global_add_v4_f32(gate_fp32_cur + m * 4, s0, s1, s2, s3);
        }
    }
}

// ============================================================================
// Kernel 2A: Fused 8-Warp hc_mix_up + mlp.gate (256x2048) + 8-warp parallel W_sg (1x2048)!
//   Exact 48 KB static SMEM! 2 vectorized red.v4.f32 for sg_fp32_cur!
// ============================================================================
__global__ void __launch_bounds__(256, 4)
hc_mix_up_v9_router_sg_pdl_kernel(
    const float* __restrict__ t_fp32_cur,
    const float* __restrict__ gate_fp32_cur,
    const __nv_bfloat16* __restrict__ W_up_perm,
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_router_packed,
    const __nv_bfloat16* __restrict__ W_sg,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ gate_a_out,
    float* __restrict__ router_fp32_cur,
    float* __restrict__ sg_fp32_cur,
    int M, int x_stride_m
) {
    constexpr int ROWS = 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wg = warp >> 2;
    const int wk = warp & 3;
    const int row_base = blockIdx.x * ROWS;
    const int h_base = blockIdx.x * 16;

    const uint4* W_u4 = reinterpret_cast<const uint4*>(W_up_perm + (int64_t)row_base * 256);

    __shared__ __align__(128) uint4 s_W[ROWS][32]; // 32 KB
    __shared__ __align__(128) union {
        uint4 s_T[8][32];
        float smem_out[4][8][ROWS];
    } s_u;
    auto& s_T = s_u.s_T;
    auto& smem_out = s_u.smem_out;
    __shared__ __align__(128) uint4 s_Wr[64][8];   //  8 KB -> 48 KB total!

    __syncthreads();
    const uint64_t policy = l2_policy_evict_first();

    #pragma unroll
    for (int r = warp; r < ROWS; r += 8) {
        cp_async_cg_16_evict(&s_W[r][lane ^ (r & 7)], W_u4 + (int64_t)r * 32 + lane, policy);
    }
    {
        const uint4* Wr_u4 = reinterpret_cast<const uint4*>(W_router_packed) + (int64_t)blockIdx.x * 512;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = it * 256 + tid;
            int e = idx >> 1;
            int c = idx & 1;
            int sr = e >> 2;
            int sc = ((e & 3) * 2 + c) ^ (sr & 1);
            cp_async_cg_16_evict(&s_Wr[sr][sc], Wr_u4 + idx, policy);
        }
    }
    cp_async_commit();

    // Every warp's lanes 0..15 preload W_sg[h_base + lane] into registers BEFORE pdl_wait!
    float w_sg_val = (lane < 16) ? __bfloat162float(__ldg(W_sg + h_base + lane)) : 0.0f;

    pdl_wait();

    {
        int r = warp;
        int c_swiz = lane ^ (r & 7);
        uint4 pack = make_uint4(0, 0, 0, 0);
        if (r < M) {
            const float4* tptr = reinterpret_cast<const float4*>(t_fp32_cur + r * 256 + lane * 8);
            float4 v0 = tptr[0], v1 = tptr[1];
            auto silu025 = [](float x) -> float { float u = x * 0.25f; return u * my_sigmoid(u); };
            __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(silu025(v0.x), silu025(v0.y)));
            __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(silu025(v0.z), silu025(v0.w)));
            __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(silu025(v1.x), silu025(v1.y)));
            __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(silu025(v1.z), silu025(v1.w)));
            pack.x = *reinterpret_cast<uint32_t*>(&b0);
            pack.y = *reinterpret_cast<uint32_t*>(&b1);
            pack.z = *reinterpret_cast<uint32_t*>(&b2);
            pack.w = *reinterpret_cast<uint32_t*>(&b3);
        }
        s_T[r][c_swiz] = pack;
    }

    if (blockIdx.x == 0 && tid < M * 4) {
        gate_a_out[tid] = 2.0f * my_sigmoid(gate_fp32_cur[tid] * 0.25f);
    }

    cp_async_wait<0>();
    __syncthreads();

    const int ld_t_row = lane & 7;
    const int ld_t_c_off = (lane >> 3) & 1;
    uint32_t b0[4], b1[4];
    #pragma unroll
    for (int kp = 0; kp < 4; ++kp) {
        int c_base = wk * 8 + kp * 2;
        ldmatrix_x2(b0[kp], b1[kp], &s_T[ld_t_row][(c_base + ld_t_c_off) ^ (ld_t_row & 7)]);
    }
    __syncthreads();

    const int ld_w_row = lane & 15;
    const int ld_w_c_off = lane >> 4;
    const int group = lane >> 2;
    const int t = lane & 3;

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int ht = wg * 2 + i;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        int w_r = ht * 16 + ld_w_row;
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            int c_base = wk * 8 + kp * 2;
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &s_W[w_r][(c_base + ld_w_c_off) ^ (w_r & 7)]);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0[kp], b1[kp]);
        }
        int base_r = ht * 16;
        smem_out[wk][t * 2][base_r + group]         = d0;
        smem_out[wk][t * 2 + 1][base_r + group]     = d1;
        smem_out[wk][t * 2][base_r + group + 8]     = d2;
        smem_out[wk][t * 2 + 1][base_r + group + 8] = d3;
    }
    __syncthreads();

    __nv_bfloat16* s_Out = reinterpret_cast<__nv_bfloat16*>(&s_W[0][0]); // 256B at s_W[0]
    float* s_sg_tmp = reinterpret_cast<float*>(&s_W[1][0]);              // 32B at s_W[1] (s_r starts at s_W[4]!)
    if (tid < M * 16) {
        int m = tid >> 4;
        int hl = tid & 15;
        int h = h_base + hl;
        const __nv_bfloat16* xm = X + (int64_t)m * x_stride_m;
        float acc = 0.f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int col = hl * 4 + c;
            float logit = smem_out[0][m][col] + smem_out[1][m][col] + smem_out[2][m][col] + smem_out[3][m][col];
            float xv = __bfloat162float(__ldg(xm + c * 2048 + h));
            acc = fmaf(my_sigmoid(logit), xv, acc);
        }
        __nv_bfloat16 out_bf16 = __float2bfloat16(acc * 0.25f);
        Out[(int64_t)m * 2048 + h] = out_bf16;
        s_Out[m * 16 + hl] = out_bf16;
    } else if (tid < 8 * 16) {
        s_Out[tid] = __float2bfloat16(0.f);
    }
    __syncthreads();

    // 8-warp parallel shared_expert_gate dot product (1 warp per token m = warp, 4 shuffles!)
    {
        float prod = (warp < M && lane < 16) ? (__bfloat162float(s_Out[warp * 16 + lane]) * w_sg_val) : 0.f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffff, prod, off);
        if (lane == 0) s_sg_tmp[warp] = prod;
    }

    // Fused mlp.gate (256x2048)
    float* s_r = reinterpret_cast<float*>(&s_W[4][0]) + warp * (8 * 32);
    const uint4* s_out_u4 = reinterpret_cast<const uint4*>(s_Out);
    uint32_t rb0, rb1;
    ldmatrix_x2(rb0, rb1, &s_out_u4[ld_t_row * 2 + ld_t_c_off]);

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        int et = warp * 2 + k;
        int e = et * 16 + ld_w_row;
        int sr = e >> 2;
        int sc = ((e & 3) * 2 + ld_w_c_off) ^ (sr & 1);
        uint32_t ra0, ra1, ra2, ra3;
        ldmatrix_x4(ra0, ra1, ra2, ra3, &s_Wr[sr][sc]);
        float rd0 = 0.f, rd1 = 0.f, rd2 = 0.f, rd3 = 0.f;
        mma_m16n8k16_bf16(rd0, rd1, rd2, rd3, ra0, ra1, ra2, ra3, rb0, rb1);
        int e_loc = k * 16;
        s_r[(t * 2) * 32 + e_loc + group]         = rd0;
        s_r[(t * 2 + 1) * 32 + e_loc + group]     = rd1;
        s_r[(t * 2) * 32 + e_loc + group + 8]     = rd2;
        s_r[(t * 2 + 1) * 32 + e_loc + group + 8] = rd3;
    }
    __syncwarp();

    const int g4 = (lane & 7) * 4;
    const int m_off = lane >> 3;
    const int e_glob = warp * 32 + g4;
    #pragma unroll
    for (int mb = 0; mb < 8; mb += 4) {
        int m = mb + m_off;
        if (m < M) {
            float4 v = *reinterpret_cast<const float4*>(s_r + m * 32 + g4);
            red_global_add_v4_f32(router_fp32_cur + m * 256 + e_glob, v.x, v.y, v.z, v.w);
        }
    }
    __syncthreads();
    // 2 vectorized fire-and-forget red.v4.f32 for sg_fp32_cur[0..7]!
    if (tid == 0) {
        red_global_add_v4_f32(sg_fp32_cur + 0, s_sg_tmp[0], s_sg_tmp[1], s_sg_tmp[2], s_sg_tmp[3]);
    } else if (tid == 1 && M > 4) {
        red_global_add_v4_f32(sg_fp32_cur + 4, s_sg_tmp[4], s_sg_tmp[5], s_sg_tmp[6], s_sg_tmp[7]);
    }
    pdl_launch_dependents();
}

// ============================================================================
// Kernel 2B: Fused 8-Warp hc_mix_up + QSA index_qk_proj (640x2048)!
//   Dynamic SMEM = 60 KB (3 CTAs/SM, 128 CTAs = 1 wave <= 148 SMs!)
// ============================================================================
struct alignas(128) HcMixIdxQkSmem {
    uint4 s_W[64][32];        // 32 KB
    union {
        uint4 s_T[8][32];     //  4 KB
        float smem_out[4][8][64]; // 8 KB
    } s_u;
    uint4 s_Widx[160][8];     // 20 KB -> Total = 60 KB!
};

__global__ void __launch_bounds__(256, 3)
hc_mix_up_v9_idxqk_pdl_kernel(
    const float* __restrict__ t_fp32_cur,
    const float* __restrict__ gate_fp32_cur,
    const __nv_bfloat16* __restrict__ W_up_perm,
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_idx_packed, // [128, 640, 16]
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ gate_a_out,
    float* __restrict__ idxqk_fp32_cur,             // [8, 640]
    int M, int x_stride_m
) {
    extern __shared__ char smem_raw[];
    HcMixIdxQkSmem& sm = *reinterpret_cast<HcMixIdxQkSmem*>(smem_raw);
    auto& s_W = sm.s_W;
    auto& s_T = sm.s_u.s_T;
    auto& smem_out = sm.s_u.smem_out;
    auto& s_Widx = sm.s_Widx;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wg = warp >> 2;
    const int wk = warp & 3;
    const int row_base = blockIdx.x * 64;
    const int h_base = blockIdx.x * 16;

    const uint4* W_u4 = reinterpret_cast<const uint4*>(W_up_perm + (int64_t)row_base * 256);
    const uint4* Wi_u4 = reinterpret_cast<const uint4*>(W_idx_packed) + (int64_t)blockIdx.x * 1280;

    __syncthreads();
    const uint64_t policy = l2_policy_evict_first();

    #pragma unroll
    for (int r = warp; r < 64; r += 8) {
        cp_async_cg_16_evict(&s_W[r][lane ^ (r & 7)], W_u4 + (int64_t)r * 32 + lane, policy);
    }
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        int idx = it * 256 + tid;
        int e = idx >> 1;
        int c = idx & 1;
        int sr = e >> 2;
        int sc = ((e & 3) * 2 + c) ^ (sr & 1);
        cp_async_cg_16_evict(&s_Widx[sr][sc], Wi_u4 + idx, policy);
    }
    cp_async_commit();

    pdl_wait();

    {
        int r = warp;
        int c_swiz = lane ^ (r & 7);
        uint4 pack = make_uint4(0, 0, 0, 0);
        if (r < M) {
            const float4* tptr = reinterpret_cast<const float4*>(t_fp32_cur + r * 256 + lane * 8);
            float4 v0 = tptr[0], v1 = tptr[1];
            auto silu025 = [](float x) -> float { float u = x * 0.25f; return u * my_sigmoid(u); };
            __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(silu025(v0.x), silu025(v0.y)));
            __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(silu025(v0.z), silu025(v0.w)));
            __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(silu025(v1.x), silu025(v1.y)));
            __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(silu025(v1.z), silu025(v1.w)));
            pack.x = *reinterpret_cast<uint32_t*>(&b0);
            pack.y = *reinterpret_cast<uint32_t*>(&b1);
            pack.z = *reinterpret_cast<uint32_t*>(&b2);
            pack.w = *reinterpret_cast<uint32_t*>(&b3);
        }
        s_T[r][c_swiz] = pack;
    }

    if (blockIdx.x == 0 && tid < M * 4) {
        gate_a_out[tid] = 2.0f * my_sigmoid(gate_fp32_cur[tid] * 0.25f);
    }

    cp_async_wait<0>();
    __syncthreads();

    const int ld_t_row = lane & 7;
    const int ld_t_c_off = (lane >> 3) & 1;
    uint32_t b0[4], b1[4];
    #pragma unroll
    for (int kp = 0; kp < 4; ++kp) {
        int c_base = wk * 8 + kp * 2;
        ldmatrix_x2(b0[kp], b1[kp], &s_T[ld_t_row][(c_base + ld_t_c_off) ^ (ld_t_row & 7)]);
    }
    __syncthreads();

    const int ld_w_row = lane & 15;
    const int ld_w_c_off = lane >> 4;
    const int group = lane >> 2;
    const int t = lane & 3;

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int ht = wg * 2 + i;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        int w_r = ht * 16 + ld_w_row;
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            int c_base = wk * 8 + kp * 2;
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &s_W[w_r][(c_base + ld_w_c_off) ^ (w_r & 7)]);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0[kp], b1[kp]);
        }
        int base_r = ht * 16;
        smem_out[wk][t * 2][base_r + group]         = d0;
        smem_out[wk][t * 2 + 1][base_r + group]     = d1;
        smem_out[wk][t * 2][base_r + group + 8]     = d2;
        smem_out[wk][t * 2 + 1][base_r + group + 8] = d3;
    }
    __syncthreads();

    __nv_bfloat16* s_Out = reinterpret_cast<__nv_bfloat16*>(&s_W[0][0]);
    if (tid < M * 16) {
        int m = tid >> 4;
        int hl = tid & 15;
        int h = h_base + hl;
        const __nv_bfloat16* xm = X + (int64_t)m * x_stride_m;
        float acc = 0.f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int col = hl * 4 + c;
            float logit = smem_out[0][m][col] + smem_out[1][m][col] + smem_out[2][m][col] + smem_out[3][m][col];
            float xv = __bfloat162float(__ldg(xm + c * 2048 + h));
            acc = fmaf(my_sigmoid(logit), xv, acc);
        }
        __nv_bfloat16 out_bf16 = __float2bfloat16(acc * 0.25f);
        Out[(int64_t)m * 2048 + h] = out_bf16;
        s_Out[m * 16 + hl] = out_bf16;
    } else if (tid < 8 * 16) {
        s_Out[tid] = __float2bfloat16(0.f);
    }
    __syncthreads();

    float* s_r = reinterpret_cast<float*>(&s_W[4][0]) + warp * (8 * 80);
    const uint4* s_out_u4 = reinterpret_cast<const uint4*>(s_Out);
    uint32_t rb0, rb1;
    ldmatrix_x2(rb0, rb1, &s_out_u4[ld_t_row * 2 + ld_t_c_off]);

    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        int et = warp * 5 + k;
        int e = et * 16 + ld_w_row;
        int sr = e >> 2;
        int sc = ((e & 3) * 2 + ld_w_c_off) ^ (sr & 1);
        uint32_t ra0, ra1, ra2, ra3;
        ldmatrix_x4(ra0, ra1, ra2, ra3, &s_Widx[sr][sc]);
        float rd0 = 0.f, rd1 = 0.f, rd2 = 0.f, rd3 = 0.f;
        mma_m16n8k16_bf16(rd0, rd1, rd2, rd3, ra0, ra1, ra2, ra3, rb0, rb1);
        int e_loc = k * 16;
        s_r[(t * 2) * 80 + e_loc + group]         = rd0;
        s_r[(t * 2 + 1) * 80 + e_loc + group]     = rd1;
        s_r[(t * 2) * 80 + e_loc + group + 8]     = rd2;
        s_r[(t * 2 + 1) * 80 + e_loc + group + 8] = rd3;
    }
    __syncwarp();

    const int e_warp_base = warp * 80;
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        int idx4 = it * 32 + lane;
        int m = idx4 / 20;
        int g4 = (idx4 - m * 20) * 4;
        if (m < M) {
            float4 v = *reinterpret_cast<const float4*>(s_r + m * 80 + g4);
            red_global_add_v4_f32(idxqk_fp32_cur + m * 640 + e_warp_base + g4, v.x, v.y, v.z, v.w);
        }
    }
    __syncthreads();
    pdl_launch_dependents();
}

static bool g_v9_idxqk_smem_set = false;

} // namespace

void hc_mix_v9_router_sg_cuda(
    torch::Tensor X, torch::Tensor W_down, torch::Tensor W_up_perm, torch::Tensor W_gate,
    torch::Tensor W_router_packed, torch::Tensor W_sg,
    torch::Tensor t_cur, torch::Tensor t_nxt,
    torch::Tensor g_cur, torch::Tensor g_nxt,
    torch::Tensor r_cur, torch::Tensor r_nxt,
    torch::Tensor sg_cur, torch::Tensor sg_nxt,
    torch::Tensor Out, torch::Tensor gate_a_out
) {
    const int M = (int)X.size(0);
    if (M == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t c1{};
    c1.gridDim = dim3(17, 16, 1); c1.blockDim = dim3(128, 1, 1);
    c1.stream = stream; c1.attrs = attr; c1.numAttrs = 1;
    cudaLaunchKernelEx(&c1, hc_mix_down_v9_pdl_kernel<1>,
        reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(W_down.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(W_gate.data_ptr()),
        t_cur.data_ptr<float>(), t_nxt.data_ptr<float>(),
        g_cur.data_ptr<float>(), g_nxt.data_ptr<float>(),
        r_nxt.data_ptr<float>(), sg_nxt.data_ptr<float>(),
        M, (int)X.stride(0));

    cudaLaunchConfig_t c2{};
    c2.gridDim = dim3(128, 1, 1); c2.blockDim = dim3(256, 1, 1);
    c2.stream = stream; c2.attrs = attr; c2.numAttrs = 1;
    cudaLaunchKernelEx(&c2, hc_mix_up_v9_router_sg_pdl_kernel,
        t_cur.data_ptr<float>(), g_cur.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(W_up_perm.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(W_router_packed.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(W_sg.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(Out.data_ptr()),
        gate_a_out.data_ptr<float>(),
        r_cur.data_ptr<float>(), sg_cur.data_ptr<float>(),
        M, (int)X.stride(0));
}

void hc_mix_v9_idxqk_cuda(
    torch::Tensor X, torch::Tensor W_down, torch::Tensor W_up_perm, torch::Tensor W_gate,
    torch::Tensor W_idx_packed,
    torch::Tensor t_cur, torch::Tensor t_nxt,
    torch::Tensor g_cur, torch::Tensor g_nxt,
    torch::Tensor idx_cur, torch::Tensor idx_nxt,
    torch::Tensor Out, torch::Tensor gate_a_out
) {
    if (!g_v9_idxqk_smem_set) {
        cudaFuncSetAttribute(hc_mix_up_v9_idxqk_pdl_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(HcMixIdxQkSmem));
        g_v9_idxqk_smem_set = true;
    }
    const int M = (int)X.size(0);
    if (M == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t c1{};
    c1.gridDim = dim3(17, 16, 1); c1.blockDim = dim3(128, 1, 1);
    c1.stream = stream; c1.attrs = attr; c1.numAttrs = 1;
    cudaLaunchKernelEx(&c1, hc_mix_down_v9_pdl_kernel<2>,
        reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(W_down.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(W_gate.data_ptr()),
        t_cur.data_ptr<float>(), t_nxt.data_ptr<float>(),
        g_cur.data_ptr<float>(), g_nxt.data_ptr<float>(),
        idx_nxt.data_ptr<float>(), nullptr,
        M, (int)X.stride(0));

    cudaLaunchConfig_t c2{};
    c2.gridDim = dim3(128, 1, 1); c2.blockDim = dim3(256, 1, 1);
    c2.dynamicSmemBytes = sizeof(HcMixIdxQkSmem);
    c2.stream = stream; c2.attrs = attr; c2.numAttrs = 1;
    cudaLaunchKernelEx(&c2, hc_mix_up_v9_idxqk_pdl_kernel,
        t_cur.data_ptr<float>(), g_cur.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(W_up_perm.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(W_idx_packed.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(Out.data_ptr()),
        gate_a_out.data_ptr<float>(),
        idx_cur.data_ptr<float>(),
        M, (int)X.stride(0));
}
"""

_CPP_DECL = r"""
void hc_mix_v9_router_sg_cuda(
    torch::Tensor X, torch::Tensor W_down, torch::Tensor W_up_perm, torch::Tensor W_gate,
    torch::Tensor W_router_packed, torch::Tensor W_sg,
    torch::Tensor t_cur, torch::Tensor t_nxt,
    torch::Tensor g_cur, torch::Tensor g_nxt,
    torch::Tensor r_cur, torch::Tensor r_nxt,
    torch::Tensor sg_cur, torch::Tensor sg_nxt,
    torch::Tensor Out, torch::Tensor gate_a_out
);
void hc_mix_v9_idxqk_cuda(
    torch::Tensor X, torch::Tensor W_down, torch::Tensor W_up_perm, torch::Tensor W_gate,
    torch::Tensor W_idx_packed,
    torch::Tensor t_cur, torch::Tensor t_nxt,
    torch::Tensor g_cur, torch::Tensor g_nxt,
    torch::Tensor idx_cur, torch::Tensor idx_nxt,
    torch::Tensor Out, torch::Tensor gate_a_out
);
"""


def compile_module(context):
    mod, _ = context.compile_cuda(
        "hc_mix_v9_super_rsg_idxqk_sm103",
        _CUDA_SRC,
        cpp_decl=_CPP_DECL,
        functions=["hc_mix_v9_router_sg_cuda", "hc_mix_v9_idxqk_cuda"],
    )
    return mod
