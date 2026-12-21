"""SM103a Fast Route+Dedup for M<=32 (B=16/B=32 Decode!) with Fused Shared-Expert Gate (C-ABI, 0 spills).

Splits any expert with cnt > 8 (including shared expert eid=-1 with cnt=M) into ceil(cnt/8)
8-token slices so moe_v23 3D TMA G1/G2 + moe_fp32_fused_hc_combine_pp_pdl runs natively at B=32!
"""
from __future__ import annotations

import ctypes
import torch

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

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
__device__ __forceinline__ float key_to_f32(uint32_t key) {
    uint32_t ord = key >> 8;
    uint16_t raw = (ord & 0x8000u) ? (uint16_t)(ord ^ 0x8000u) : (uint16_t)(~ord & 0xFFFFu);
    __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&raw);
    return __bfloat162float(b);
}

// 1 CTA x 256 threads (8 warps), static SMEM = 46 KB (<48 KB!).
// Handles M in [1, 32], 256 experts, top-8, plus shared expert (eid = -1).
__global__ __launch_bounds__(256, 1)
void moe_route_dedup_b32_shg_pdl_kernel(
    const __nv_bfloat16* __restrict__ logits_bf16, // [M, 256]
    const __nv_bfloat16* __restrict__ X,           // [M, 2048]
    const __nv_bfloat16* __restrict__ W_sg,        // [1, 2048]
    int32_t* __restrict__ meta_num_active,
    int32_t* __restrict__ meta_exp_id,
    int32_t* __restrict__ meta_tok_cnt,
    int32_t* __restrict__ meta_tok_id,
    float* __restrict__ meta_exp_weight,
    float routed_scaling_factor,
    int M
) {
    __shared__ float    s_exp_w[256 * 32];   // 32 KB
    __shared__ uint8_t  s_exp_tok[256 * 32]; // 8 KB
    __shared__ uint4    s_wsg[256];          // 4 KB (2048 bf16)
    __shared__ uint32_t s_exp_cnt[256];      // 1 KB
    __shared__ float    s_sg_w[32];          // 128 B
    __shared__ int32_t  s_warp_slices[8];    // 32 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Preload W_sg and zero s_exp_cnt BEFORE pdl_wait()!
    s_wsg[tid] = __ldg(reinterpret_cast<const uint4*>(W_sg) + tid);
    s_exp_cnt[tid] = 0u;

    pdl_wait();
    __syncthreads();

    // 8 warps loop over M tokens (up to 4 iterations for M=32)
    #pragma unroll 1
    for (int m = warp; m < M; m += 8) {
        // 1. Shared expert gate: dot(X[m], W_sg) across 32 lanes (8 uint4 = 64 bf16 per lane!)
        const uint4* xm = reinterpret_cast<const uint4*>(X + (int64_t)m * 2048);
        float sg_acc = 0.0f;
        #pragma unroll 2
        for (int k = 0; k < 8; ++k) {
            int idx = k * 32 + lane;
            uint4 xv = __ldg(xm + idx);
            uint4 wv = s_wsg[idx];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 xf = __bfloat1622float2(xp[i]);
                float2 wf = __bfloat1622float2(wp[i]);
                sg_acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, sg_acc));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sg_acc += __shfl_xor_sync(0xffffffff, sg_acc, off);
        if (lane == 0) {
            s_sg_w[m] = 1.0f / (1.0f + expf(-sg_acc));
        }

        // 2. Top-8 routing on bf16 logits (8 bf16 = 1 uint4 per lane)
        uint4 lu = __ldg(reinterpret_cast<const uint4*>(logits_bf16 + (int64_t)m * 256) + lane);
        const uint16_t* lp = reinterpret_cast<const uint16_t*>(&lu);
        uint32_t e0 = lane * 8u;
        uint32_t k0 = bf16_to_key(lp[0], e0 + 0u);
        uint32_t k1 = bf16_to_key(lp[1], e0 + 1u);
        uint32_t k2 = bf16_to_key(lp[2], e0 + 2u);
        uint32_t k3 = bf16_to_key(lp[3], e0 + 3u);
        uint32_t k4 = bf16_to_key(lp[4], e0 + 4u);
        uint32_t k5 = bf16_to_key(lp[5], e0 + 5u);
        uint32_t k6 = bf16_to_key(lp[6], e0 + 6u);
        uint32_t k7 = bf16_to_key(lp[7], e0 + 7u);

        // Keep top-8 in 8 scalar regs (NO local array -> 0 stack!)
        uint32_t tk0=0, tk1=0, tk2=0, tk3=0, tk4=0, tk5=0, tk6=0, tk7=0;
        auto pick_one = [&]() -> uint32_t {
            uint32_t lmax = max(max(max(k0, k1), max(k2, k3)), max(max(k4, k5), max(k6, k7)));
            uint32_t gmax = redux_max_u32(lmax);
            if (k0 == gmax) k0 = 0u;
            if (k1 == gmax) k1 = 0u;
            if (k2 == gmax) k2 = 0u;
            if (k3 == gmax) k3 = 0u;
            if (k4 == gmax) k4 = 0u;
            if (k5 == gmax) k5 = 0u;
            if (k6 == gmax) k6 = 0u;
            if (k7 == gmax) k7 = 0u;
            return gmax;
        };
        tk0 = pick_one(); tk1 = pick_one(); tk2 = pick_one(); tk3 = pick_one();
        tk4 = pick_one(); tk5 = pick_one(); tk6 = pick_one(); tk7 = pick_one();

        if (lane < 8) {
            float mv = key_to_f32(tk0);
            uint32_t my_k = (lane == 0) ? tk0 : (lane == 1) ? tk1 : (lane == 2) ? tk2 : (lane == 3) ? tk3
                          : (lane == 4) ? tk4 : (lane == 5) ? tk5 : (lane == 6) ? tk6 : tk7;
            float my_v = key_to_f32(my_k);
            float ex = __expf(my_v - mv);
            float sum = ex;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0x000000ff, sum, off);
            int e = 255 - (int)(my_k & 0xFFu);
            if (my_k == 0u) e = lane;
            uint32_t slot = atomicAdd(&s_exp_cnt[e], 1u);
            if (slot < 32u) {
                s_exp_tok[e * 32 + slot] = static_cast<uint8_t>(m);
                s_exp_w[e * 32 + slot]   = (ex / sum) * routed_scaling_factor;
            }
        }
    }
    __syncthreads();

    // Prefix sum n_slices = ceil(cnt / 8) across all 256 experts (1 thread per expert!)
    int cnt = (int)s_exp_cnt[tid];
    if (cnt > 32) cnt = 32;
    int my_slices = (cnt + 7) >> 3;

    // Warp inclusive scan of my_slices
    int scan = my_slices;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int v = __shfl_up_sync(0xffffffff, scan, off);
        if (lane >= off) scan += v;
    }
    if (lane == 31) s_warp_slices[warp] = scan;
    __syncthreads();

    int warp_off = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) warp_off += s_warp_slices[w];
    }
    int n_sh_slices = (M + 7) >> 3;
    int u_base = n_sh_slices + warp_off + (scan - my_slices);

    #pragma unroll 1
    for (int s = 0; s < my_slices; ++s) {
        int u = u_base + s;
        int c_start = s * 8;
        int c_len = min(8, cnt - c_start);
        meta_exp_id[u]  = tid;
        meta_tok_cnt[u] = c_len;
        for (int c = 0; c < c_len; ++c) {
            meta_tok_id[u * 8 + c]     = (int)s_exp_tok[tid * 32 + c_start + c];
            meta_exp_weight[u * 8 + c] = s_exp_w[tid * 32 + c_start + c];
        }
    }

    // Emit shared expert slices u = 0 .. n_sh_slices - 1
    if (tid < M) {
        meta_tok_id[tid]     = tid;
        meta_exp_weight[tid] = s_sg_w[tid];
    }
    if (tid < n_sh_slices) {
        meta_exp_id[tid]  = -1;
        meta_tok_cnt[tid] = min(8, M - tid * 8);
    }
    if (tid == 0) {
        int total_routed = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total_routed += s_warp_slices[w];
        meta_num_active[0] = n_sh_slices + total_routed;
    }
    __syncthreads();
    pdl_launch_dependents();
}

} // namespace

extern "C" void launch_moe_route_dedup_b32_shg_pdl(
    const void* logits_bf16, const void* X, const void* W_sg,
    void* meta_num, void* meta_eid, void* meta_cnt, void* meta_tid, void* meta_ew,
    float routed_scaling_factor, int M, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(1, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(
        &cfg, moe_route_dedup_b32_shg_pdl_kernel,
        reinterpret_cast<const __nv_bfloat16*>(logits_bf16),
        reinterpret_cast<const __nv_bfloat16*>(X),
        reinterpret_cast<const __nv_bfloat16*>(W_sg),
        reinterpret_cast<int32_t*>(meta_num),
        reinterpret_cast<int32_t*>(meta_eid),
        reinterpret_cast<int32_t*>(meta_cnt),
        reinterpret_cast<int32_t*>(meta_tid),
        reinterpret_cast<float*>(meta_ew),
        routed_scaling_factor, M
    );
}
"""


def compile_module(context):
    lib, _ = context.compile_cuda_raw("moe_route_b32_shg_pdl_v1", _CUDA_SRC)
    fn = lib.launch_moe_route_dedup_b32_shg_pdl
    fn.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
    fn.restype = None
    return fn
