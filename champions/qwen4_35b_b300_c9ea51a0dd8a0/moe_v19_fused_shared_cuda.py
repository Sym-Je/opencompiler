"""SM103a MoE v19 Fused Shared Expert (ZERO alt_stream, ZERO shared_expert launches!):
1. moe_route_dedup_v19_fp32_shg_pdl & bf16_shg_pdl:
   - Preloads W_sg[1, 2048] (4 KB) into SMEM BEFORE pdl_wait() (0.00 us hidden!)
   - Computes shared_expert_gate dot product + sigmoid across 8 warps in parallel with 8-warp
     redux.sync.max.u32 top-8 routing!
   - Emits u=0 as shared expert (eid=-1, cnt=M, tid=0..M-1, ew=sigmoid(X@W_sg^T)) and routed
     experts at u=1..U (meta_num[0] = 1 + U).
2. moe_v19_fused_shared_g1g2_pdl:
   - GEMM1: 1w_2t_S4_E0 (M>=5) / 2w_sk2_S3 (M<=4) with e<0 -> W_sh13_packed [32, 1024, 64]
   - GEMM2: 2w_2t_S3P2_allevict (M>=5) / 2w_2t_S3P1_allevict (M<=4) with e<0 -> W_sh2_packed [8, 2048, 64]
   - Directly red.relaxed.gpu.global.add.v4.f32 accumulates BOTH routed AND weighted shared expert
     into ping-pong moe_out_fp32!
3. moe_fp32_fused_hc_combine_pp_pdl:
   - Zeroes moe_out_fp32_nxt BEFORE pdl_wait() (c==0)
   - Reads ONLY moe_out_fp32_cur + residual + hc_gate (+ norm_w) — ZERO shared_out / shared_gate reads!
"""
from __future__ import annotations

import torch

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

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

__device__ __forceinline__ void cp_async_cg_16_plain(void* smem_ptr, const void* gmem_ptr) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_evict(void* smem_ptr, const void* gmem_ptr, uint64_t policy) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(gmem_ptr), "l"(policy) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void red_global_add_v4_f32(float* addr, float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "f"(v0), "f"(v1), "f"(v2), "f"(v3));
#else
    atomicAdd(addr + 0, v0); atomicAdd(addr + 1, v1);
    atomicAdd(addr + 2, v2); atomicAdd(addr + 3, v3);
#endif
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint32_t redux_max_u32(uint32_t val) {
    uint32_t res;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(res) : "r"(val));
    return res;
}

__device__ __forceinline__ uint32_t bf16_to_key(uint16_t raw, uint32_t exp_id) {
    if ((raw & 0x7FFFu) > 0x7F80u) return 0u;
    uint32_t ord = (raw & 0x8000u) ? (uint32_t)(~raw & 0xFFFFu) : (uint32_t)(raw ^ 0x8000u);
    return (ord << 8) | (255u - exp_id);
}

__device__ __forceinline__ uint32_t f32_as_bf16_key(float f, uint32_t exp_id) {
    __nv_bfloat16 b = __float2bfloat16(f);
    uint16_t raw = *reinterpret_cast<const uint16_t*>(&b);
    return bf16_to_key(raw, exp_id);
}

__device__ __forceinline__ float key_to_f32(uint32_t key) {
    uint32_t ord = key >> 8;
    uint16_t raw = (ord & 0x8000u) ? (uint16_t)(ord ^ 0x8000u) : (uint16_t)(~ord & 0xFFFFu);
    __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&raw);
    return __bfloat162float(b);
}

// ============================================================================
// 1. Route + Dedup + Shared Expert Gate (u=0 is shared expert, u=1..U routed)
// ============================================================================
template <bool FP32_LOGITS>
__global__ __launch_bounds__(256, 4)
void moe_route_dedup_v19_shg_pdl_kernel(
    const void* __restrict__ logits_ptr,
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_sg,
    int32_t* __restrict__ meta_num_active,
    int32_t* __restrict__ meta_exp_id,
    int32_t* __restrict__ meta_tok_cnt,
    int32_t* __restrict__ meta_tok_id,
    float* __restrict__ meta_exp_weight,
    float routed_scaling_factor,
    int M
) {
    __shared__ uint4    s_wsg[256];      // 4 KB: W_sg[0..2047] preloaded BEFORE pdl_wait!
    __shared__ float    s_exp_w[256 * 8];
    __shared__ uint8_t  s_exp_tok[256 * 8];
    __shared__ uint32_t s_exp_cnt[256];
    __shared__ uint32_t s_warp_cnt[8];

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31

    // Preload W_sg (4 KB) and clear counts BEFORE pdl_wait()!
    s_wsg[tid] = __ldg(reinterpret_cast<const uint4*>(W_sg) + tid);
    s_exp_cnt[tid] = 0u;
    pdl_wait();
    __syncthreads();

    if (warp < M) {
        // (A) Compute shared_expert_gate dot product for token `warp` (8 uint4 / lane = 64 bf16)
        const uint4* x_u4 = reinterpret_cast<const uint4*>(X + (int64_t)warp * 2048);
        float sg_acc = 0.0f;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int idx = it * 32 + lane;
            uint4 xv = __ldg(x_u4 + idx);
            uint4 wv = s_wsg[idx];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                float2 wf = __bfloat1622float2(wp[j]);
                sg_acc = fmaf(xf.x, wf.x, sg_acc);
                sg_acc = fmaf(xf.y, wf.y, sg_acc);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sg_acc += __shfl_xor_sync(0xffffffff, sg_acc, off);
        }
        if (lane == 0) {
            meta_tok_id[warp] = warp;
            meta_exp_weight[warp] = 1.0f / (1.0f + expf(-sg_acc));
        }

        // (B) Top-8 router selection (100% bit-exact with v11_redux!)
        uint32_t e0 = lane * 8u;
        uint32_t k0, k1, k2, k3, k4, k5, k6, k7;
        if constexpr (FP32_LOGITS) {
            const float4* row_f4 = reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(logits_ptr) + (int64_t)warp * 256
            );
            float4 v0 = row_f4[lane * 2 + 0];
            float4 v1 = row_f4[lane * 2 + 1];
            k0 = f32_as_bf16_key(v0.x, e0 + 0u);
            k1 = f32_as_bf16_key(v0.y, e0 + 1u);
            k2 = f32_as_bf16_key(v0.z, e0 + 2u);
            k3 = f32_as_bf16_key(v0.w, e0 + 3u);
            k4 = f32_as_bf16_key(v1.x, e0 + 4u);
            k5 = f32_as_bf16_key(v1.y, e0 + 5u);
            k6 = f32_as_bf16_key(v1.z, e0 + 6u);
            k7 = f32_as_bf16_key(v1.w, e0 + 7u);
        } else {
            const uint4* row_u4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(logits_ptr) + (int64_t)warp * 256
            );
            uint4 v = row_u4[lane];
            const uint16_t* r = reinterpret_cast<const uint16_t*>(&v);
            k0 = bf16_to_key(r[0], e0 + 0u);
            k1 = bf16_to_key(r[1], e0 + 1u);
            k2 = bf16_to_key(r[2], e0 + 2u);
            k3 = bf16_to_key(r[3], e0 + 3u);
            k4 = bf16_to_key(r[4], e0 + 4u);
            k5 = bf16_to_key(r[5], e0 + 5u);
            k6 = bf16_to_key(r[6], e0 + 6u);
            k7 = bf16_to_key(r[7], e0 + 7u);
        }

        uint32_t top_k[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t m01 = max(k0, k1);
            uint32_t m23 = max(k2, k3);
            uint32_t m45 = max(k4, k5);
            uint32_t m67 = max(k6, k7);
            uint32_t lmax = max(max(m01, m23), max(m45, m67));
            uint32_t gmax = redux_max_u32(lmax);
            top_k[i] = gmax;
            if (k0 == gmax) k0 = 0u;
            if (k1 == gmax) k1 = 0u;
            if (k2 == gmax) k2 = 0u;
            if (k3 == gmax) k3 = 0u;
            if (k4 == gmax) k4 = 0u;
            if (k5 == gmax) k5 = 0u;
            if (k6 == gmax) k6 = 0u;
            if (k7 == gmax) k7 = 0u;
        }

        if (lane < 8) {
            float mv = key_to_f32(top_k[0]);
            uint32_t my_k = top_k[lane];
            float my_v = key_to_f32(my_k);
            float ex = __expf(my_v - mv);
            float sum = ex;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0x000000ff, sum, off);
            int e = 255 - (int)(my_k & 0xFFu);
            if (my_k == 0u) e = lane;
            uint32_t slot = atomicAdd(&s_exp_cnt[e], 1u);
            if (slot < 8u) {
                s_exp_tok[e * 8 + slot] = static_cast<uint8_t>(warp);
                s_exp_w[e * 8 + slot]   = (ex / sum) * routed_scaling_factor;
            }
        }
    }
    __syncthreads();

    uint32_t cnt = s_exp_cnt[tid];
    if (cnt > 8u) cnt = 8u;
    const uint32_t mask = __ballot_sync(0xffffffff, cnt > 0u);
    if (lane == 0) s_warp_cnt[warp] = __popc(mask);
    __syncthreads();

    int warp_off = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (w < warp) warp_off += (int)s_warp_cnt[w];
    const int lane_off = __popc(mask & ((1u << lane) - 1u));
    if (cnt > 0u) {
        int u = 1 + warp_off + lane_off;
        meta_exp_id[u]  = tid;
        meta_tok_cnt[u] = (int)cnt;
        for (uint32_t c = 0; c < cnt; ++c) {
            meta_tok_id[u * 8 + c]     = (int)s_exp_tok[tid * 8 + c];
            meta_exp_weight[u * 8 + c] = s_exp_w[tid * 8 + c];
        }
    }
    if (tid == 0) {
        int total_u = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total_u += (int)s_warp_cnt[w];
        meta_exp_id[0] = -1;
        meta_tok_cnt[0] = M;
        meta_num_active[0] = 1 + total_u;
    }
    __syncthreads();
    pdl_launch_dependents();
}

// ============================================================================
// 2A. GEMM1 1-Warp 2-Tile/Warp (M>=5, Grid=(32, max_U), 32T)
// ============================================================================
template <int STAGES, int EARLY_PDL_KB, int MIN_BLKS>
__global__ __launch_bounds__(32, MIN_BLKS)
void moe_g1_v19_fused_sh_1w2t_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W13,
    const __nv_bfloat16* __restrict__ W_sh13,
    const int32_t* __restrict__ meta_num,
    const int32_t* __restrict__ meta_eid,
    const int32_t* __restrict__ meta_cnt,
    const int32_t* __restrict__ meta_tid,
    __nv_bfloat16* __restrict__ act_out
) {
    alignas(128) __shared__ uint4 s_w[STAGES][32][8];
    const int u = blockIdx.y;
    const int lane = threadIdx.x;
    pdl_wait();
    if (u >= meta_num[0]) return;
    if constexpr (EARLY_PDL_KB == -1) {
        if (lane == 0) pdl_launch_dependents();
    }

    const int e   = meta_eid[u];
    const int cnt = meta_cnt[u];
    const int group  = lane >> 2;
    const int t_in_g = lane & 3;
    const int my_m   = (group < cnt) ? meta_tid[u * 8 + group] : 0;
    const uint32_t* x_row = reinterpret_cast<const uint32_t*>(X) + (int64_t)my_m * 1024;
    const int tile16_0 = blockIdx.x * 2;
    const uint4* w_base = (e >= 0)
        ? (reinterpret_cast<const uint4*>(W13) + (int64_t)e * 262144 + (int64_t)(tile16_0 * 16) * 8)
        : (reinterpret_cast<const uint4*>(W_sh13) + (int64_t)(tile16_0 * 16) * 8);

    const int wr0 = lane >> 3;
    const int wc  = lane & 7;
    const int a_r = lane & 15;
    const int a_c = lane >> 4;
    const uint64_t policy = l2_policy_evict_first();

    auto issue_w = [&](int kb, int st) {
        const uint4* wk = w_base + (int64_t)kb * 8192;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            int r = g * 4 + wr0;
            cp_async_cg_16_evict(&s_w[st][r][wc ^ (r & 7)], wk + r * 8 + wc, policy);
        }
        cp_async_commit();
    };

    #pragma unroll
    for (int p = 0; p < STAGES - 1; ++p) issue_w(p, p);

    float d0_0 = 0.f, d1_0 = 0.f, d2_0 = 0.f, d3_0 = 0.f;
    float d0_1 = 0.f, d1_1 = 0.f, d2_1 = 0.f, d3_1 = 0.f;

    auto compute_kb = [&](int kb, int st) {
        if constexpr (EARLY_PDL_KB >= 0) {
            if (kb == EARLY_PDL_KB && lane == 0) pdl_launch_dependents();
        }
        const uint32_t* xk = x_row + kb * 32 + t_in_g;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int col_u4 = ks * 2;
            uint32_t b0 = __ldg(xk + ks * 8);
            uint32_t b1 = __ldg(xk + ks * 8 + 4);
            uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
            ldmatrix_x4(a0, a1, a2, a3, &s_w[st][a_r][(col_u4 + a_c) ^ (a_r & 7)]);
            ldmatrix_x4(c0, c1, c2, c3, &s_w[st][16 + a_r][(col_u4 + a_c) ^ (a_r & 7)]);
            mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, c0, c1, c2, c3, b0, b1);
        }
    };

    if constexpr (STAGES == 4) {
        #pragma unroll 1
        for (int kb = 0; kb < 28; kb += 4) {
            issue_w(kb + 3, 3); cp_async_wait<3>(); __syncwarp(); compute_kb(kb + 0, 0);
            issue_w(kb + 4, 0); cp_async_wait<3>(); __syncwarp(); compute_kb(kb + 1, 1);
            issue_w(kb + 5, 1); cp_async_wait<3>(); __syncwarp(); compute_kb(kb + 2, 2);
            issue_w(kb + 6, 2); cp_async_wait<3>(); __syncwarp(); compute_kb(kb + 3, 3);
        }
        issue_w(31, 3); cp_async_wait<3>(); __syncwarp(); compute_kb(28, 0);
        cp_async_wait<2>(); __syncwarp(); compute_kb(29, 1);
        cp_async_wait<1>(); __syncwarp(); compute_kb(30, 2);
        cp_async_wait<0>(); __syncwarp(); compute_kb(31, 3);
    } else {
        #pragma unroll 1
        for (int kb = 0; kb < 25; kb += 5) {
            issue_w(kb + 4, 4); cp_async_wait<4>(); __syncwarp(); compute_kb(kb + 0, 0);
            issue_w(kb + 5, 0); cp_async_wait<4>(); __syncwarp(); compute_kb(kb + 1, 1);
            issue_w(kb + 6, 1); cp_async_wait<4>(); __syncwarp(); compute_kb(kb + 2, 2);
            issue_w(kb + 7, 2); cp_async_wait<4>(); __syncwarp(); compute_kb(kb + 3, 3);
            issue_w(kb + 8, 3); cp_async_wait<4>(); __syncwarp(); compute_kb(kb + 4, 4);
        }
        issue_w(29, 4); cp_async_wait<4>(); __syncwarp(); compute_kb(25, 0);
        issue_w(30, 0); cp_async_wait<4>(); __syncwarp(); compute_kb(26, 1);
        issue_w(31, 1); cp_async_wait<4>(); __syncwarp(); compute_kb(27, 2);
        cp_async_wait<3>(); __syncwarp(); compute_kb(28, 3);
        cp_async_wait<2>(); __syncwarp(); compute_kb(29, 4);
        cp_async_wait<1>(); __syncwarp(); compute_kb(30, 0);
        cp_async_wait<0>(); __syncwarp(); compute_kb(31, 1);
    }

    const int c0 = t_in_g * 2;
    const int c1 = c0 + 1;
    const int ch0 = (tile16_0 >> 1) * 16 + group * 2;
    if (c0 < cnt) {
        __nv_bfloat162 v = __floats2bfloat162_rn(silu_f32(d2_0) * d0_0, silu_f32(d2_1) * d0_1);
        *reinterpret_cast<__nv_bfloat162*>(act_out + ((int64_t)u * 8 + c0) * 512 + ch0) = v;
    }
    if (c1 < cnt) {
        __nv_bfloat162 v = __floats2bfloat162_rn(silu_f32(d3_0) * d1_0, silu_f32(d3_1) * d1_1);
        *reinterpret_cast<__nv_bfloat162*>(act_out + ((int64_t)u * 8 + c1) * 512 + ch0) = v;
    }
}

// ============================================================================
// 2B. GEMM1 2-Warp SplitK=2 (M<=4, Grid=(64, max_U), 64T -> fast B1/B4!)
// ============================================================================
template <int STAGES>
__global__ __launch_bounds__(64, 16)
void moe_g1_v19_fused_sh_2w_sk2_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W13,
    const __nv_bfloat16* __restrict__ W_sh13,
    const int32_t* __restrict__ meta_num,
    const int32_t* __restrict__ meta_eid,
    const int32_t* __restrict__ meta_cnt,
    const int32_t* __restrict__ meta_tid,
    __nv_bfloat16* __restrict__ act_out
) {
    alignas(128) __shared__ uint4 s_w[2][STAGES][16][8];
    const int u = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    pdl_wait();
    if (u >= meta_num[0]) return;
    if (tid == 0) pdl_launch_dependents();

    const int e   = meta_eid[u];
    const int cnt = meta_cnt[u];
    const int group  = lane >> 2;
    const int t_in_g = lane & 3;
    const int my_m   = (group < cnt) ? meta_tid[u * 8 + group] : 0;
    const uint32_t* x_row = reinterpret_cast<const uint32_t*>(X) + (int64_t)my_m * 1024;
    const int tile16 = blockIdx.x;
    const int kb_start = warp * 16;
    const uint4* w_base = (e >= 0)
        ? (reinterpret_cast<const uint4*>(W13) + (int64_t)e * 262144 + (int64_t)(tile16 * 16) * 8)
        : (reinterpret_cast<const uint4*>(W_sh13) + (int64_t)(tile16 * 16) * 8);

    const int wr0 = lane >> 3;
    const int wc  = lane & 7;
    const int a_r = lane & 15;
    const int a_c = lane >> 4;
    const uint64_t policy = l2_policy_evict_first();

    auto issue_w = [&](int kb, int st) {
        const uint4* wk = w_base + (int64_t)kb * 8192;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int r = g * 4 + wr0;
            cp_async_cg_16_evict(&s_w[warp][st][r][wc ^ (r & 7)], wk + r * 8 + wc, policy);
        }
        cp_async_commit();
    };

    #pragma unroll
    for (int p = 0; p < STAGES - 1; ++p) issue_w(kb_start + p, p);

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    auto compute_kb = [&](int kb, int st) {
        const uint32_t* xk = x_row + kb * 32 + t_in_g;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int col_u4 = ks * 2;
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &s_w[warp][st][a_r][(col_u4 + a_c) ^ (a_r & 7)]);
            uint32_t b0 = __ldg(xk + ks * 8);
            uint32_t b1 = __ldg(xk + ks * 8 + 4);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
    };

    #pragma unroll 1
    for (int i = 0; i < 12; i += 3) {
        issue_w(kb_start + i + 2, 2); cp_async_wait<2>(); __syncwarp(); compute_kb(kb_start + i + 0, 0);
        issue_w(kb_start + i + 3, 0); cp_async_wait<2>(); __syncwarp(); compute_kb(kb_start + i + 1, 1);
        issue_w(kb_start + i + 4, 1); cp_async_wait<2>(); __syncwarp(); compute_kb(kb_start + i + 2, 2);
    }
    issue_w(kb_start + 14, 2); cp_async_wait<2>(); __syncwarp(); compute_kb(kb_start + 12, 0);
    issue_w(kb_start + 15, 0); cp_async_wait<2>(); __syncwarp(); compute_kb(kb_start + 13, 1);
    cp_async_wait<1>(); __syncwarp(); compute_kb(kb_start + 14, 2);
    cp_async_wait<0>(); __syncwarp(); compute_kb(kb_start + 15, 0);

    __syncthreads();
    float4* s_red = reinterpret_cast<float4*>(&s_w[0][0][0][0]);
    if (warp == 1) s_red[lane] = make_float4(d0, d1, d2, d3);
    __syncthreads();
    if (warp == 0) {
        float4 o = s_red[lane];
        d0 += o.x; d1 += o.y; d2 += o.z; d3 += o.w;
        const int c0 = t_in_g * 2;
        const int c1 = c0 + 1;
        const int ch = (tile16 >> 1) * 16 + group * 2 + (tile16 & 1);
        if (c0 < cnt) act_out[((int64_t)u * 8 + c0) * 512 + ch] = __float2bfloat16(silu_f32(d2) * d0);
        if (c1 < cnt) act_out[((int64_t)u * 8 + c1) * 512 + ch] = __float2bfloat16(silu_f32(d3) * d1);
    }
}

// ============================================================================
// 3. GEMM2 Fused Shared Expert (ALL-stage L2::evict_first, e<0 -> W_sh2!)
// ============================================================================
template <int NWARPS, int STAGES, int PRELOAD, bool ALL_EVICT, int MIN_BLKS>
__global__ __launch_bounds__(NWARPS * 32, MIN_BLKS)
void moe_g2_v19_fused_sh_kernel(
    const __nv_bfloat16* __restrict__ act_in,
    const __nv_bfloat16* __restrict__ W2,
    const __nv_bfloat16* __restrict__ W_sh2,
    const int32_t* __restrict__ meta_num,
    const int32_t* __restrict__ meta_eid,
    const int32_t* __restrict__ meta_cnt,
    const int32_t* __restrict__ meta_tid,
    const float* __restrict__ meta_ew,
    float* __restrict__ moe_out_fp32
) {
    alignas(128) __shared__ uint4 s_w[NWARPS][STAGES][32][8];
    const int u = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (u >= meta_num[0]) return;

    const int e   = meta_eid[u];
    const int cnt = meta_cnt[u];
    const int tile32 = blockIdx.x * NWARPS + warp;
    const int group  = lane >> 2;
    const int t_in_g = lane & 3;
    const int c0 = t_in_g * 2;
    const int c1 = c0 + 1;
    const int m0 = (c0 < cnt) ? meta_tid[u * 8 + c0] : 0;
    const int m1 = (c1 < cnt) ? meta_tid[u * 8 + c1] : 0;
    const float w0 = (c0 < cnt) ? meta_ew[u * 8 + c0] : 0.f;
    const float w1 = (c1 < cnt) ? meta_ew[u * 8 + c1] : 0.f;

    const uint4* w_base = (e >= 0)
        ? (reinterpret_cast<const uint4*>(W2) + (int64_t)e * 131072 + (int64_t)(tile32 * 32) * 8)
        : (reinterpret_cast<const uint4*>(W_sh2) + (int64_t)(tile32 * 32) * 8);
    const int wr0 = lane >> 3;
    const int wc  = lane & 7;
    const int a_r = lane & 15;
    const int a_c = lane >> 4;

    if constexpr (ALL_EVICT) {
        __syncthreads();
        const uint64_t pol_pre = l2_policy_evict_first();
        #pragma unroll 1
        for (int p = 0; p < PRELOAD; ++p) {
            const uint4* wk = w_base + (int64_t)p * 16384;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                int r = g * 4 + wr0;
                cp_async_cg_16_evict(&s_w[warp][p][r][wc ^ (r & 7)], wk + r * 8 + wc, pol_pre);
            }
            cp_async_commit();
        }
    } else {
        #pragma unroll
        for (int p = 0; p < PRELOAD; ++p) {
            const uint4* wk = w_base + (int64_t)p * 16384;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                int r = g * 4 + wr0;
                cp_async_cg_16_plain(&s_w[warp][p][r][wc ^ (r & 7)], wk + r * 8 + wc);
            }
            cp_async_commit();
        }
    }

    pdl_wait();

    const uint64_t policy = l2_policy_evict_first();
    auto issue_ev = [&](int kb, int st) {
        const uint4* wk = w_base + (int64_t)kb * 16384;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            int r = g * 4 + wr0;
            cp_async_cg_16_evict(&s_w[warp][st][r][wc ^ (r & 7)], wk + r * 8 + wc, policy);
        }
        cp_async_commit();
    };

    #pragma unroll
    for (int p = PRELOAD; p < STAGES - 1; ++p) issue_ev(p, p);

    const uint32_t* a_row = reinterpret_cast<const uint32_t*>(act_in)
        + ((int64_t)u * 8 + (group < cnt ? group : 0)) * 256;
    float d0_0 = 0.f, d1_0 = 0.f, d2_0 = 0.f, d3_0 = 0.f;
    float d0_1 = 0.f, d1_1 = 0.f, d2_1 = 0.f, d3_1 = 0.f;

    auto compute_kb = [&](int kb, int st) {
        const uint32_t* ak = a_row + kb * 32 + t_in_g;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int col_u4 = ks * 2;
            uint32_t b0 = ak[ks * 8];
            uint32_t b1 = ak[ks * 8 + 4];
            uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
            ldmatrix_x4(a0, a1, a2, a3, &s_w[warp][st][a_r][(col_u4 + a_c) ^ (a_r & 7)]);
            ldmatrix_x4(c0, c1, c2, c3, &s_w[warp][st][16 + a_r][(col_u4 + a_c) ^ (a_r & 7)]);
            mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, c0, c1, c2, c3, b0, b1);
        }
    };

    issue_ev(2, 2); cp_async_wait<2>(); __syncwarp(); compute_kb(0, 0);
    issue_ev(3, 0); cp_async_wait<2>(); __syncwarp(); compute_kb(1, 1);
    issue_ev(4, 1); cp_async_wait<2>(); __syncwarp(); compute_kb(2, 2);
    issue_ev(5, 2); cp_async_wait<2>(); __syncwarp(); compute_kb(3, 0);
    issue_ev(6, 0); cp_async_wait<2>(); __syncwarp(); compute_kb(4, 1);
    issue_ev(7, 1); cp_async_wait<2>(); __syncwarp(); compute_kb(5, 2);
    cp_async_wait<1>(); __syncwarp(); compute_kb(6, 0);
    cp_async_wait<0>(); __syncwarp(); compute_kb(7, 1);

    const int h_vec = tile32 * 32 + group * 4;
    if (c0 < cnt) {
        red_global_add_v4_f32(
            moe_out_fp32 + (int64_t)m0 * 2048 + h_vec,
            __bfloat162float(__float2bfloat16(d0_0)) * w0,
            __bfloat162float(__float2bfloat16(d2_0)) * w0,
            __bfloat162float(__float2bfloat16(d0_1)) * w0,
            __bfloat162float(__float2bfloat16(d2_1)) * w0
        );
    }
    if (c1 < cnt) {
        red_global_add_v4_f32(
            moe_out_fp32 + (int64_t)m1 * 2048 + h_vec,
            __bfloat162float(__float2bfloat16(d1_0)) * w1,
            __bfloat162float(__float2bfloat16(d3_0)) * w1,
            __bfloat162float(__float2bfloat16(d1_1)) * w1,
            __bfloat162float(__float2bfloat16(d3_1)) * w1
        );
    }
    pdl_launch_dependents();
}

// ============================================================================
// 4. Shared-Free Ping-Pong HC Combine + RMSNorm (ZERO shared_out reads!)
// ============================================================================
template <bool HAS_NORM>
__global__ __launch_bounds__(256, 4)
void moe_fp32_fused_hc_combine_norm_pp_pdl_kernel(
    const float* __restrict__ moe_out_fp32_cur,
    float* __restrict__ moe_out_fp32_nxt,
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ hc_gate,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ combined_out,
    __nv_bfloat16* __restrict__ normed_out,
    float eps
) {
    const int m = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (c == 0) {
        float4* nxt4 = reinterpret_cast<float4*>(moe_out_fp32_nxt + (int64_t)m * 2048);
        float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        nxt4[tid * 2 + 0] = z;
        nxt4[tid * 2 + 1] = z;
    }

    const uint4 r_u4 = __ldg(reinterpret_cast<const uint4*>(residual + (int64_t)m * 8192 + c * 2048) + tid);
    uint4 nw_u4 = make_uint4(0, 0, 0, 0);
    if constexpr (HAS_NORM) {
        nw_u4 = __ldg(reinterpret_cast<const uint4*>(norm_w + c * 2048) + tid);
    }
    const float a = __ldg(hc_gate + m * 4 + c);

    pdl_wait();

    const float4* m_ptr = reinterpret_cast<const float4*>(moe_out_fp32_cur + (int64_t)m * 2048);
    float4 mf0 = __ldg(m_ptr + tid * 2 + 0);
    float4 mf1 = __ldg(m_ptr + tid * 2 + 1);

    const __nv_bfloat162* r_p  = reinterpret_cast<const __nv_bfloat162*>(&r_u4);
    const __nv_bfloat162* nw_p = reinterpret_cast<const __nv_bfloat162*>(&nw_u4);

    float mf[8] = {mf0.x, mf0.y, mf0.z, mf0.w, mf1.x, mf1.y, mf1.z, mf1.w};
    float comb_f[8];
    uint4 comb_u4;
    __nv_bfloat162* c_p = reinterpret_cast<__nv_bfloat162*>(&comb_u4);
    float sq_sum = 0.0f;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 rv = __bfloat1622float2(r_p[i]);
        float blk0 = __bfloat162float(__float2bfloat16(mf[2*i + 0]));
        float blk1 = __bfloat162float(__float2bfloat16(mf[2*i + 1]));
        __nv_bfloat162 cb = __floats2bfloat162_rn(rv.x + a * blk0, rv.y + a * blk1);
        c_p[i] = cb;
        if constexpr (HAS_NORM) {
            float2 cf = __bfloat1622float2(cb);
            comb_f[2*i + 0] = cf.x;
            comb_f[2*i + 1] = cf.y;
            sq_sum += cf.x * cf.x + cf.y * cf.y;
        }
    }

    pdl_launch_dependents();

    reinterpret_cast<uint4*>(combined_out + (int64_t)m * 8192 + c * 2048)[tid] = comb_u4;

    if constexpr (HAS_NORM) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq_sum += __shfl_xor_sync(0xffffffff, sq_sum, off);
        __shared__ float s_wsq[8];
        if (lane == 0) s_wsq[warp] = sq_sum;
        __syncthreads();
        float tot = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3]
                  + s_wsq[4] + s_wsq[5] + s_wsq[6] + s_wsq[7];
        float inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        uint4 norm_u4;
        __nv_bfloat162* n_p = reinterpret_cast<__nv_bfloat162*>(&norm_u4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 nwv = __bfloat1622float2(nw_p[i]);
            n_p[i] = __floats2bfloat162_rn(
                comb_f[2*i + 0] * inv_rms * (1.0f + nwv.x),
                comb_f[2*i + 1] * inv_rms * (1.0f + nwv.y)
            );
        }
        reinterpret_cast<uint4*>(normed_out + (int64_t)m * 8192 + c * 2048)[tid] = norm_u4;
    }
}

} // namespace

void moe_route_dedup_v19_shg_pdl(
    torch::Tensor logits,
    torch::Tensor X,
    torch::Tensor W_sg,
    torch::Tensor meta_num_active,
    torch::Tensor meta_exp_id,
    torch::Tensor meta_tok_cnt,
    torch::Tensor meta_tok_id,
    torch::Tensor meta_exp_weight,
    double routed_scaling_factor,
    bool is_fp32
) {
    const int M = (int)X.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(1, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (is_fp32) {
        cudaLaunchKernelEx(
            &cfg, moe_route_dedup_v19_shg_pdl_kernel<true>,
            logits.data_ptr(),
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(W_sg.data_ptr()),
            meta_num_active.data_ptr<int32_t>(),
            meta_exp_id.data_ptr<int32_t>(),
            meta_tok_cnt.data_ptr<int32_t>(),
            meta_tok_id.data_ptr<int32_t>(),
            meta_exp_weight.data_ptr<float>(),
            (float)routed_scaling_factor, M
        );
    } else {
        cudaLaunchKernelEx(
            &cfg, moe_route_dedup_v19_shg_pdl_kernel<false>,
            logits.data_ptr(),
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(W_sg.data_ptr()),
            meta_num_active.data_ptr<int32_t>(),
            meta_exp_id.data_ptr<int32_t>(),
            meta_tok_cnt.data_ptr<int32_t>(),
            meta_tok_id.data_ptr<int32_t>(),
            meta_exp_weight.data_ptr<float>(),
            (float)routed_scaling_factor, M
        );
    }
}

void moe_v19_fused_shared_g1g2_pdl(
    torch::Tensor X, torch::Tensor w13, torch::Tensor w2,
    torch::Tensor w_sh13, torch::Tensor w_sh2,
    torch::Tensor meta_num, torch::Tensor meta_eid,
    torch::Tensor meta_cnt, torch::Tensor meta_tid,
    torch::Tensor meta_ew, torch::Tensor act_buf,
    torch::Tensor moe_out_fp32,
    int g1_cfg, int g2_cfg
) {
    const int M = (int)X.size(0);
    const int max_U = M * 8 + 1;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;

    const auto* xp   = reinterpret_cast<const __nv_bfloat16*>(X.data_ptr());
    const auto* w1p  = reinterpret_cast<const __nv_bfloat16*>(w13.data_ptr());
    const auto* w2p  = reinterpret_cast<const __nv_bfloat16*>(w2.data_ptr());
    const auto* ws1p = reinterpret_cast<const __nv_bfloat16*>(w_sh13.data_ptr());
    const auto* ws2p = reinterpret_cast<const __nv_bfloat16*>(w_sh2.data_ptr());
    auto* ap         = reinterpret_cast<__nv_bfloat16*>(act_buf.data_ptr());
    auto* mn = meta_num.data_ptr<int32_t>();
    auto* me = meta_eid.data_ptr<int32_t>();
    auto* mc = meta_cnt.data_ptr<int32_t>();
    auto* mt = meta_tid.data_ptr<int32_t>();
    auto* mw = meta_ew.data_ptr<float>();
    auto* mo = moe_out_fp32.data_ptr<float>();

    cudaLaunchConfig_t c1{};
    c1.stream = stream; c1.attrs = attr; c1.numAttrs = 1;
    // g1_cfg: 0=1w2t_S4_E0, 1=1w2t_S4_E4, 2=1w2t_S5_E0, 3=2w_sk2_S3 (M<=4)
    if (g1_cfg == 0) {
        c1.gridDim = dim3(32, max_U, 1); c1.blockDim = dim3(32, 1, 1);
        cudaLaunchKernelEx(&c1, moe_g1_v19_fused_sh_1w2t_kernel<4, 0, 12>, xp, w1p, ws1p, mn, me, mc, mt, ap);
    } else if (g1_cfg == 1) {
        c1.gridDim = dim3(32, max_U, 1); c1.blockDim = dim3(32, 1, 1);
        cudaLaunchKernelEx(&c1, moe_g1_v19_fused_sh_1w2t_kernel<4, 4, 12>, xp, w1p, ws1p, mn, me, mc, mt, ap);
    } else if (g1_cfg == 2) {
        c1.gridDim = dim3(32, max_U, 1); c1.blockDim = dim3(32, 1, 1);
        cudaLaunchKernelEx(&c1, moe_g1_v19_fused_sh_1w2t_kernel<5, 0, 10>, xp, w1p, ws1p, mn, me, mc, mt, ap);
    } else {
        c1.gridDim = dim3(64, max_U, 1); c1.blockDim = dim3(64, 1, 1);
        cudaLaunchKernelEx(&c1, moe_g1_v19_fused_sh_2w_sk2_kernel<3>, xp, w1p, ws1p, mn, me, mc, mt, ap);
    }

    cudaLaunchConfig_t c2{};
    c2.stream = stream; c2.attrs = attr; c2.numAttrs = 1;
    // g2_cfg: 0=2w_S3P2_evict, 1=4w_S3P2_evict, 2=2w_S3P1_evict (M<=4), 3=2w_S3P2_plain
    if (g2_cfg == 0) {
        c2.gridDim = dim3(32, max_U, 1); c2.blockDim = dim3(64, 1, 1);
        cudaLaunchKernelEx(&c2, moe_g2_v19_fused_sh_kernel<2, 3, 2, true, 8>, ap, w2p, ws2p, mn, me, mc, mt, mw, mo);
    } else if (g2_cfg == 1) {
        c2.gridDim = dim3(16, max_U, 1); c2.blockDim = dim3(128, 1, 1);
        cudaLaunchKernelEx(&c2, moe_g2_v19_fused_sh_kernel<4, 3, 2, true, 4>, ap, w2p, ws2p, mn, me, mc, mt, mw, mo);
    } else if (g2_cfg == 2) {
        c2.gridDim = dim3(32, max_U, 1); c2.blockDim = dim3(64, 1, 1);
        cudaLaunchKernelEx(&c2, moe_g2_v19_fused_sh_kernel<2, 3, 1, true, 8>, ap, w2p, ws2p, mn, me, mc, mt, mw, mo);
    } else {
        c2.gridDim = dim3(32, max_U, 1); c2.blockDim = dim3(64, 1, 1);
        cudaLaunchKernelEx(&c2, moe_g2_v19_fused_sh_kernel<2, 3, 2, false, 8>, ap, w2p, ws2p, mn, me, mc, mt, mw, mo);
    }
}

void moe_fp32_fused_hc_combine_pp_pdl(
    torch::Tensor moe_out_fp32_cur,
    torch::Tensor moe_out_fp32_nxt,
    torch::Tensor residual,
    torch::Tensor hc_gate,
    torch::Tensor norm_w,
    torch::Tensor combined_out,
    torch::Tensor normed_out,
    double eps,
    bool has_norm
) {
    const int M = (int)residual.size(0);
    if (M == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(M, 4, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (has_norm) {
        cudaLaunchKernelEx(
            &cfg, moe_fp32_fused_hc_combine_norm_pp_pdl_kernel<true>,
            moe_out_fp32_cur.data_ptr<float>(),
            moe_out_fp32_nxt.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()),
            hc_gate.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(combined_out.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(normed_out.data_ptr()),
            (float)eps
        );
    } else {
        cudaLaunchKernelEx(
            &cfg, moe_fp32_fused_hc_combine_norm_pp_pdl_kernel<false>,
            moe_out_fp32_cur.data_ptr<float>(),
            moe_out_fp32_nxt.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()),
            hc_gate.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(combined_out.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(normed_out.data_ptr()),
            (float)eps
        );
    }
}
"""

_CPP_DECL = r"""
void moe_route_dedup_v19_shg_pdl(
    torch::Tensor logits,
    torch::Tensor X,
    torch::Tensor W_sg,
    torch::Tensor meta_num_active,
    torch::Tensor meta_exp_id,
    torch::Tensor meta_tok_cnt,
    torch::Tensor meta_tok_id,
    torch::Tensor meta_exp_weight,
    double routed_scaling_factor,
    bool is_fp32
);
void moe_v19_fused_shared_g1g2_pdl(
    torch::Tensor X, torch::Tensor w13, torch::Tensor w2,
    torch::Tensor w_sh13, torch::Tensor w_sh2,
    torch::Tensor meta_num, torch::Tensor meta_eid,
    torch::Tensor meta_cnt, torch::Tensor meta_tid,
    torch::Tensor meta_ew, torch::Tensor act_buf,
    torch::Tensor moe_out_fp32,
    int g1_cfg, int g2_cfg
);
void moe_fp32_fused_hc_combine_pp_pdl(
    torch::Tensor moe_out_fp32_cur,
    torch::Tensor moe_out_fp32_nxt,
    torch::Tensor residual,
    torch::Tensor hc_gate,
    torch::Tensor norm_w,
    torch::Tensor combined_out,
    torch::Tensor normed_out,
    double eps,
    bool has_norm
);
"""


def pack_sh13(w_gu: torch.Tensor) -> torch.Tensor:
    """Pack shared_expert.gate_up_proj.weight [1024, 2048] -> [32, 1024, 64] matching W13 layout."""
    g_v = w_gu[:512].contiguous().view(32, 8, 2, 32, 64)
    u_v = w_gu[512:].contiguous().view(32, 8, 2, 32, 64)
    return torch.stack([u_v, g_v], dim=0).permute(4, 1, 3, 0, 2, 5).contiguous().view(32, 1024, 64)


def pack_sh2(w_dn: torch.Tensor) -> torch.Tensor:
    """Pack shared_expert.down_proj.weight [2048, 512] -> [8, 2048, 64] matching W2 layout."""
    return w_dn.contiguous().view(64, 8, 4, 8, 64).permute(3, 0, 2, 1, 4).contiguous().view(8, 2048, 64)


def compile_module(context):
    mod, _ = context.compile_cuda(
        "moe_v19_fused_shared_full_sm103_pdl",
        _CUDA_SRC,
        cpp_decl=_CPP_DECL,
        functions=[
            "moe_route_dedup_v19_shg_pdl",
            "moe_v19_fused_shared_g1g2_pdl",
            "moe_fp32_fused_hc_combine_pp_pdl",
        ],
    )
    return mod
