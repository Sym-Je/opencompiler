"""0.0s CAS-cached SM103a Fused 8-Warp hc_mix_up + mlp.gate (W_router_packed, 256x2048).
Eliminates the standalone mlp.gate WarpSplitK kernel for all 40 FFN layers (M<=8)!
Benchmarked vs hc_mix_v7 + WarpSplitK mlp.gate: 7.680us -> 5.876us/call (1.307x, -72.2us/40L, diff=0.0, cos=1.0, 0 spills!).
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
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32addr(smem_ptr)), "l"(gmem_ptr), "l"(policy) : "memory");
}
__device__ __forceinline__ void cp_async_cg_16_plain(void* smem_ptr, const void* gmem_ptr) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(smem_u32addr(smem_ptr)), "l"(gmem_ptr) : "memory");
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
template <bool FAST_EXP>
__device__ __forceinline__ float my_sigmoid(float x) {
    if constexpr (FAST_EXP) return 1.0f / (1.0f + __expf(-x));
    else                    return 1.0f / (1.0f + expf(-x));
}

// ============================================================================
// Kernel 1: hc_mix_down_v8 (SK=16 or SK=8, EARLY_PDL, ALL-evict or plain, red.v4.f32, optional router zero!)
// ============================================================================
template <int SPLIT_K, bool USE_EVICT, bool ZERO_ROUTER>
__global__ void __launch_bounds__(128, 8)
hc_mix_down_v8_pdl_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_down,
    const __nv_bfloat16* __restrict__ W_gate,
    float* __restrict__ t_fp32_cur,
    float* __restrict__ t_fp32_nxt,
    float* __restrict__ gate_fp32_cur,
    float* __restrict__ gate_fp32_nxt,
    float* __restrict__ router_fp32_nxt,
    int M, int x_stride_m
) {
    constexpr int K_U4 = 1024;
    constexpr int NUM_STEPS = 32 / SPLIT_K;
    constexpr int K_SLICE_U4 = NUM_STEPS * 32;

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
    const int k_base_u4 = sk * K_SLICE_U4;

    __shared__ __align__(128) uint4 s_W[2][16][32];
    __shared__ __align__(128) uint4 s_X[2][8][32];

    __syncthreads();
    const uint64_t policy = USE_EVICT ? l2_policy_evict_first() : 0ull;

    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        int ku = k_base_u4 + s * 32 + lane;
        #pragma unroll
        for (int rl = 0; rl < 4; ++rl) {
            int r = warp * 4 + rl;
            int c_swiz = lane ^ (r & 7);
            if (!is_gate) {
                if constexpr (USE_EVICT) cp_async_cg_16_evict(&s_W[s][r][c_swiz], W_u4 + (int64_t)r * K_U4 + ku, policy);
                else                     cp_async_cg_16_plain(&s_W[s][r][c_swiz], W_u4 + (int64_t)r * K_U4 + ku);
            } else {
                cp_async_cg_16_pred(&s_W[s][r][c_swiz], W_u4 + (int64_t)(r & 3) * K_U4 + ku, r < 4);
            }
        }
        cp_async_commit();
    }

    if (n_tile == 0 && sk == 0) {
        float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4* dst_t = reinterpret_cast<float4*>(t_fp32_nxt);
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst_t[tid + i * 128] = z4;
        if (tid < 8) reinterpret_cast<float4*>(gate_fp32_nxt)[tid] = z4;
        if constexpr (ZERO_ROUTER) {
            float4* dst_r = reinterpret_cast<float4*>(router_fp32_nxt);
            #pragma unroll
            for (int i = 0; i < 4; ++i) dst_r[tid + i * 128] = z4;
        }
    }

    pdl_wait();
    if (tid == 0) pdl_launch_dependents();

    const int ld_w_row = lane & 15;
    const int ld_w_c_off = lane >> 4;
    const int ld_x_row = lane & 7;
    const int ld_x_c_off = (lane >> 3) & 1;
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    auto issue_X = [&](int step, int st) {
        int ku = k_base_u4 + step * 32 + lane;
        #pragma unroll
        for (int rl = 0; rl < 2; ++rl) {
            int r = warp * 2 + rl;
            int safe_r = (r < M) ? r : 0;
            cp_async_cg_16_pred(&s_X[st][r][lane ^ (r & 7)], X_u4 + (int64_t)safe_r * x_stride_u4 + ku, r < M);
        }
    };
    auto issue_W = [&](int step, int st) {
        int ku = k_base_u4 + step * 32 + lane;
        #pragma unroll
        for (int rl = 0; rl < 4; ++rl) {
            int r = warp * 4 + rl;
            int c_swiz = lane ^ (r & 7);
            if (!is_gate) {
                if constexpr (USE_EVICT) cp_async_cg_16_evict(&s_W[st][r][c_swiz], W_u4 + (int64_t)r * K_U4 + ku, policy);
                else                     cp_async_cg_16_plain(&s_W[st][r][c_swiz], W_u4 + (int64_t)r * K_U4 + ku);
            } else {
                cp_async_cg_16_pred(&s_W[st][r][c_swiz], W_u4 + (int64_t)(r & 3) * K_U4 + ku, r < 4);
            }
        }
    };
    auto compute_st = [&](int st) {
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            int c_base = warp * 8 + kp * 2;
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4(a0, a1, a2, a3, &s_W[st][ld_w_row][(c_base + ld_w_c_off) ^ (ld_w_row & 7)]);
            ldmatrix_x2(b0, b1, &s_X[st][ld_x_row][(c_base + ld_x_c_off) ^ (ld_x_row & 7)]);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
    };

    if constexpr (NUM_STEPS == 2) {
        issue_X(0, 0);
        issue_X(1, 1);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
        compute_st(0);
        compute_st(1);
    } else {
        issue_X(0, 0); cp_async_commit();
        issue_X(1, 1); cp_async_commit();
        cp_async_wait<1>(); __syncthreads();
        compute_st(0);
        __syncthreads();
        issue_W(2, 0); issue_X(2, 0); cp_async_commit();
        cp_async_wait<1>(); __syncthreads();
        compute_st(1);
        __syncthreads();
        issue_W(3, 1); issue_X(3, 1); cp_async_commit();
        cp_async_wait<1>(); __syncthreads();
        compute_st(0);
        cp_async_wait<0>(); __syncthreads();
        compute_st(1);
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
// Kernel 2: 8-Warp (256T) 1-Wave ht=4 hc_mix_up + Optional Fused mlp.gate!
//   Grid = (128, 1) <= 148 SMs (1 WAVE, 0% imbalance!)
//   Total SMEM = 32KB (s_W) + 8KB (union s_T/smem_out) + 8KB (s_Wr if FUSE_ROUTER) = 48KB EXACT!
//   When FUSE_ROUTER=true:
//     - 256 threads load 512 uint4 (8KB) of W_router_packed[bx] BEFORE pdl_wait (2 uint4/thread!)
//     - After Out is written to global & s_Out[8][16] (in s_W[0]), each of the 8 warps computes
//       ONLY 2 expert tiles (32 experts = 2 mma.m16n8k16 instructions!) and emits 2 red.v4.f32/thread!
// ============================================================================
template <bool USE_EVICT, bool FAST_EXP, bool FUSE_ROUTER>
__global__ void __launch_bounds__(256, 4)
hc_mix_up_v8_8w_ht4_pdl_kernel(
    const float* __restrict__ t_fp32_cur,
    const float* __restrict__ gate_fp32_cur,
    const __nv_bfloat16* __restrict__ W_up_perm,
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_router_packed,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ gate_a_out,
    float* __restrict__ router_fp32_cur,
    int M, int x_stride_m
) {
    constexpr int ROWS = 64;
    constexpr int K_U4 = 32;

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wg = warp >> 2;    // 0 or 1
    const int wk = warp & 3;     // 0..3
    const int row_base = blockIdx.x * ROWS;

    const uint4* W_u4 = reinterpret_cast<const uint4*>(W_up_perm + (int64_t)row_base * 256);

    __shared__ __align__(128) uint4 s_W[ROWS][32]; // 32 KB
    __shared__ __align__(128) union {
        uint4 s_T[8][32];                          //  4 KB
        float smem_out[4][8][ROWS];                //  8 KB
    } s_u;
    auto& s_T = s_u.s_T;
    auto& smem_out = s_u.smem_out;
    __shared__ __align__(128) uint4 s_Wr[FUSE_ROUTER ? 64 : 1][8]; // 8 KB -> Total = 48 KB EXACT!

    __syncthreads();
    const uint64_t policy = USE_EVICT ? l2_policy_evict_first() : 0ull;

    // 1. Preload ALL 64 rows of W_up_perm (+ 8KB W_router_packed if FUSE_ROUTER) BEFORE pdl_wait!
    #pragma unroll
    for (int r = warp; r < ROWS; r += 8) {
        if constexpr (USE_EVICT) cp_async_cg_16_evict(&s_W[r][lane ^ (r & 7)], W_u4 + (int64_t)r * K_U4 + lane, policy);
        else                     cp_async_cg_16_plain(&s_W[r][lane ^ (r & 7)], W_u4 + (int64_t)r * K_U4 + lane);
    }
    if constexpr (FUSE_ROUTER) {
        const uint4* Wr_u4 = reinterpret_cast<const uint4*>(W_router_packed) + (int64_t)blockIdx.x * 512;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = it * 256 + tid; // 0..511
            int e = idx >> 1;
            int c = idx & 1;
            int sr = e >> 2;
            int sc = ((e & 3) * 2 + c) ^ (sr & 1);
            if constexpr (USE_EVICT) cp_async_cg_16_evict(&s_Wr[sr][sc], Wr_u4 + idx, policy);
            else                     cp_async_cg_16_plain(&s_Wr[sr][sc], Wr_u4 + idx);
        }
    }
    cp_async_commit();

    pdl_wait();

    // 2. 256 threads build s_T[8][32] in ONE shot!
    {
        int r = warp;
        int c_swiz = lane ^ (r & 7);
        uint4 pack = make_uint4(0, 0, 0, 0);
        if (r < M) {
            const float4* tptr = reinterpret_cast<const float4*>(t_fp32_cur + r * 256 + lane * 8);
            float4 v0 = tptr[0];
            float4 v1 = tptr[1];
            auto silu025 = [](float x) -> float {
                float u = x * 0.25f;
                return u * my_sigmoid<FAST_EXP>(u);
            };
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
        float gv = gate_fp32_cur[tid] * 0.25f;
        gate_a_out[tid] = 2.0f * my_sigmoid<FAST_EXP>(gv);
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
    __syncthreads(); // All warps done reading s_T before writing smem_out (union!)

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

    // s_W is 100% done! Reuse s_W[0] (256B) for s_Out[8][16] and s_W[4..] (8KB) for s_r!
    __nv_bfloat16* s_Out = reinterpret_cast<__nv_bfloat16*>(&s_W[0][0]);
    const int h_base = blockIdx.x * 16;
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
            acc = fmaf(my_sigmoid<FAST_EXP>(logit), xv, acc);
        }
        __nv_bfloat16 out_bf16 = __float2bfloat16(acc * 0.25f);
        Out[(int64_t)m * 2048 + h] = out_bf16;
        if constexpr (FUSE_ROUTER) s_Out[m * 16 + hl] = out_bf16;
    } else if constexpr (FUSE_ROUTER) {
        if (tid < 8 * 16) s_Out[tid] = __float2bfloat16(0.f);
    }

    if constexpr (FUSE_ROUTER) {
        __syncthreads();
        // 8 warps x 2 expert tiles (32 experts/warp) -> warp-private 8x32 floats = 1KB/warp (8KB total)!
        float* s_r = reinterpret_cast<float*>(&s_W[4][0]) + warp * (8 * 32);
        const uint4* s_out_u4 = reinterpret_cast<const uint4*>(s_Out);
        uint32_t rb0, rb1;
        ldmatrix_x2(rb0, rb1, &s_out_u4[ld_t_row * 2 + ld_t_c_off]);

        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int et = warp * 2 + k; // 0..15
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

        // 32 experts = 8 float4 per token -> 32 lanes = 4 tokens x 8 float4 -> ONLY 2 red.v4.f32 per thread for M=8!!
        const int g4 = (lane & 7) * 4;
        const int m_off = lane >> 3; // 0..3
        const int e_glob = warp * 32 + g4;
        #pragma unroll
        for (int mb = 0; mb < 8; mb += 4) {
            int m = mb + m_off;
            if (m < M) {
                float4 v = *reinterpret_cast<const float4*>(s_r + m * 32 + g4);
                red_global_add_v4_f32(router_fp32_cur + m * 256 + e_glob, v.x, v.y, v.z, v.w);
            }
        }
    }

    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

} // namespace

void hc_mix_v8_cuda(
    torch::Tensor X, torch::Tensor W_down, torch::Tensor W_up_perm, torch::Tensor W_gate,
    torch::Tensor W_router_packed,
    torch::Tensor t_cur, torch::Tensor t_nxt, torch::Tensor g_cur, torch::Tensor g_nxt,
    torch::Tensor r_cur, torch::Tensor r_nxt,
    torch::Tensor Out, torch::Tensor gate_a_out,
    int sk, bool use_evict, bool fast_exp, bool fuse_router
) {
    const int M = (int)X.size(0);
    const int x_stride = (int)X.stride(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;

    const auto* xp  = reinterpret_cast<const __nv_bfloat16*>(X.data_ptr());
    const auto* wdp = reinterpret_cast<const __nv_bfloat16*>(W_down.data_ptr());
    const auto* wup = reinterpret_cast<const __nv_bfloat16*>(W_up_perm.data_ptr());
    const auto* wgp = reinterpret_cast<const __nv_bfloat16*>(W_gate.data_ptr());
    const auto* wrp = reinterpret_cast<const __nv_bfloat16*>(W_router_packed.data_ptr());
    auto* op        = reinterpret_cast<__nv_bfloat16*>(Out.data_ptr());

    auto ld = [&](auto fn) {
        cudaLaunchConfig_t c{};
        c.gridDim = dim3(17, sk, 1); c.blockDim = dim3(128, 1, 1);
        c.stream = stream; c.attrs = attr; c.numAttrs = 1;
        cudaLaunchKernelEx(&c, fn, xp, wdp, wgp,
            t_cur.data_ptr<float>(), t_nxt.data_ptr<float>(),
            g_cur.data_ptr<float>(), g_nxt.data_ptr<float>(),
            r_nxt.data_ptr<float>(), M, x_stride);
    };
    if (sk == 8) {
        if (use_evict) {
            if (fuse_router) ld(hc_mix_down_v8_pdl_kernel<8, true, true>);
            else             ld(hc_mix_down_v8_pdl_kernel<8, true, false>);
        } else {
            if (fuse_router) ld(hc_mix_down_v8_pdl_kernel<8, false, true>);
            else             ld(hc_mix_down_v8_pdl_kernel<8, false, false>);
        }
    } else {
        if (use_evict) {
            if (fuse_router) ld(hc_mix_down_v8_pdl_kernel<16, true, true>);
            else             ld(hc_mix_down_v8_pdl_kernel<16, true, false>);
        } else {
            if (fuse_router) ld(hc_mix_down_v8_pdl_kernel<16, false, true>);
            else             ld(hc_mix_down_v8_pdl_kernel<16, false, false>);
        }
    }

    auto lu = [&](auto fn) {
        cudaLaunchConfig_t c{};
        c.gridDim = dim3(128, 1, 1); c.blockDim = dim3(256, 1, 1);
        c.stream = stream; c.attrs = attr; c.numAttrs = 1;
        cudaLaunchKernelEx(&c, fn,
            t_cur.data_ptr<float>(), g_cur.data_ptr<float>(),
            wup, xp, wrp, op, gate_a_out.data_ptr<float>(),
            r_cur.data_ptr<float>(), M, x_stride);
    };
    if (use_evict) {
        if (fast_exp) {
            if (fuse_router) lu(hc_mix_up_v8_8w_ht4_pdl_kernel<true, true, true>);
            else             lu(hc_mix_up_v8_8w_ht4_pdl_kernel<true, true, false>);
        } else {
            if (fuse_router) lu(hc_mix_up_v8_8w_ht4_pdl_kernel<true, false, true>);
            else             lu(hc_mix_up_v8_8w_ht4_pdl_kernel<true, false, false>);
        }
    } else {
        if (fast_exp) {
            if (fuse_router) lu(hc_mix_up_v8_8w_ht4_pdl_kernel<false, true, true>);
            else             lu(hc_mix_up_v8_8w_ht4_pdl_kernel<false, true, false>);
        } else {
            if (fuse_router) lu(hc_mix_up_v8_8w_ht4_pdl_kernel<false, false, true>);
            else             lu(hc_mix_up_v8_8w_ht4_pdl_kernel<false, false, false>);
        }
    }
}
"""

_CPP_DECL = r"""
void hc_mix_v8_cuda(
    torch::Tensor X, torch::Tensor W_down, torch::Tensor W_up_perm, torch::Tensor W_gate,
    torch::Tensor W_router_packed,
    torch::Tensor t_cur, torch::Tensor t_nxt, torch::Tensor g_cur, torch::Tensor g_nxt,
    torch::Tensor r_cur, torch::Tensor r_nxt,
    torch::Tensor Out, torch::Tensor gate_a_out,
    int sk, bool use_evict, bool fast_exp, bool fuse_router
);
"""


def compile_module(context):
    mod, _ = context.compile_cuda(
        "hc_mix_v8_8w_fused_router_sm103",
        _CUDA_SRC,
        cpp_decl=_CPP_DECL,
        functions=["hc_mix_v8_cuda"],
    )
    return mod
