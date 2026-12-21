"""SM103a Prefill + Large-M HyperConnection Kernels (C-ABI, ~2s compile, 0 spills):
1. hc_silu_gate_split_cuda: takes [M, 272] bf16 output of F.linear(X, [W_down; W_inject; pad])
   -> writes t_act [M, 256] bf16 = silu(x * 0.25) AND gate_a [M, 4] fp32 = 2 * sigmoid(g * 0.25)
2. hc_mix_epilogue_cuda: 128-bit uint4 vectorized sigmoid(up) * hyper_normed -> mean over 4 branches -> [M, 2048] bf16
   (replaces torch.compile's slow triton_poi_fused_mean_mul_sigmoid_view_1!)
3. hc_combine_apply_norm_prefill_cuda: 128-bit uint4 fused combine + per-branch Gemma RMSNorm for any M (no PDL wait stall)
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

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// Kernel 1: Split [M, stride_dg] (first 256 = down logits, next 4 = gate logits)
// Grid: dim3(M, 1, 1), Block: 32 threads (1 warp -> 8 bf16/lane = 256 elems!)
__global__ void __launch_bounds__(256)
hc_silu_gate_split_kernel(
    const __nv_bfloat16* __restrict__ dg,   // [M, stride_dg]
    __nv_bfloat16* __restrict__ t_act,      // [M, 256]
    float* __restrict__ gate_a,             // [M, 4] or nullptr
    int M, int stride_dg, int has_gate
) {
    // 8 rows per CTA (256 threads = 8 warps, 1 warp per row)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * 8 + warp;
    if (m >= M) return;

    const __nv_bfloat16* row = dg + (int64_t)m * stride_dg;
    uint4 u = __ldg(reinterpret_cast<const uint4*>(row) + lane);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
    uint4 out_u;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        float u0 = f.x * 0.25f;
        float u1 = f.y * 0.25f;
        op[i] = __floats2bfloat162_rn(u0 * fast_sigmoid(u0), u1 * fast_sigmoid(u1));
    }
    reinterpret_cast<uint4*>(t_act + (int64_t)m * 256)[lane] = out_u;

    if (has_gate && lane < 4) {
        float g = __bfloat162float(__ldg(row + 256 + lane)) * 0.25f;
        gate_a[(int64_t)m * 4 + lane] = 2.0f * fast_sigmoid(g);
    }
}

// Kernel 2: 128-bit vectorized HC mix epilogue
// out[m, d] = 0.25 * sum_{c=0..3} sigmoid(up[m, c*2048 + d]) * hyper_normed[m, c*2048 + d]
// Grid: dim3(M, 1, 1), Block: 256 threads (1 thread = 8 contiguous bf16 -> 2048 elems!)
__global__ void __launch_bounds__(256)
hc_mix_epilogue_kernel(
    const __nv_bfloat16* __restrict__ up,           // [M, 8192]
    const __nv_bfloat16* __restrict__ hyper_normed, // [M, 8192]
    __nv_bfloat16* __restrict__ out,                // [M, 2048]
    int64_t stride_up, int64_t stride_hn
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 -> 8 bf16 each

    const uint4* up_base = reinterpret_cast<const uint4*>(up + (int64_t)m * stride_up) + tid;
    const uint4* hn_base = reinterpret_cast<const uint4*>(hyper_normed + (int64_t)m * stride_hn) + tid;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint4 u_u4 = __ldg(up_base + c * 256);
        uint4 h_u4 = __ldg(hn_base + c * 256);
        const __nv_bfloat162* up2 = reinterpret_cast<const __nv_bfloat162*>(&u_u4);
        const __nv_bfloat162* hn2 = reinterpret_cast<const __nv_bfloat162*>(&h_u4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 uf = __bfloat1622float2(up2[i]);
            float2 hf = __bfloat1622float2(hn2[i]);
            acc[2 * i + 0] = fmaf(fast_sigmoid(uf.x), hf.x, acc[2 * i + 0]);
            acc[2 * i + 1] = fmaf(fast_sigmoid(uf.y), hf.y, acc[2 * i + 1]);
        }
    }

    uint4 out_u4;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        op[i] = __floats2bfloat162_rn(acc[2 * i + 0] * 0.25f, acc[2 * i + 1] * 0.25f);
    }
    reinterpret_cast<uint4*>(out + (int64_t)m * 2048)[tid] = out_u4;
}

// Kernel 3: Fused HC combine + optional Gemma RMSNorm for any M (prefill & large decode)
// Uses 1 CTA per row (M CTAs) with 4 branches processed in 1 CTA or (M, 4) CTAs!
// Wait: with (M, 4) CTAs, block_out [M, 2048] is read 4 times (from L2 cache, 100% L2 hit!)
// Actually: 1 CTA per (m, c) with 256 threads -> 32768 CTAs at M=8192, 100% coalesced,
// AND if 1 CTA handles all 4 branches (grid=(M,), block=256), block_out is read ONCE into registers!!
// Let's check: 1 CTA = 1 row m, 256 threads, each thread owns 8 bf16 of d in 0..2047!
// Loads block_out[m, d..d+7] ONCE into registers (8 floats!), then loops c=0..3:
//   loads residual[m, c*2048+d..d+7], computes combined, reduces sum_sq across 256 threads (1 warp-reduce + 1 tiny smem),
//   writes combined AND normed!
// Wait: 4x fewer block_out reads AND 4x fewer CTA launches! Let's support BOTH or test 1-CTA-per-row!
template <bool HAS_NORM>
__global__ void __launch_bounds__(256)
hc_combine_norm_1row_kernel(
    const __nv_bfloat16* __restrict__ block_out, // [M, 2048]
    const __nv_bfloat16* __restrict__ residual,  // [M, 8192]
    const float* __restrict__ gate_a,            // [M, 4]
    const __nv_bfloat16* __restrict__ norm_w,    // [8192]
    __nv_bfloat16* __restrict__ combined,        // [M, 8192]
    __nv_bfloat16* __restrict__ normed,          // [M, 8192]
    float eps,
    int64_t stride_bm, int64_t stride_rm, int64_t stride_cm, int64_t stride_om
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Load block_out ONCE into registers!
    const uint4 b_u4 = __ldg(reinterpret_cast<const uint4*>(block_out + (int64_t)m * stride_bm) + tid);
    float bf[8];
    {
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b_u4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(bp[i]);
            bf[2 * i + 0] = f.x;
            bf[2 * i + 1] = f.y;
        }
    }
    const float4 g4 = __ldg(reinterpret_cast<const float4*>(gate_a + (int64_t)m * 4));
    const float ga[4] = {g4.x, g4.y, g4.z, g4.w};

    __shared__ float s_wsum[8];
    __shared__ float s_inv_rms;

    const uint4* r_row  = reinterpret_cast<const uint4*>(residual + (int64_t)m * stride_rm) + tid;
    uint4* c_row        = reinterpret_cast<uint4*>(combined + (int64_t)m * stride_cm) + tid;
    const uint4* nw_row = HAS_NORM ? (reinterpret_cast<const uint4*>(norm_w) + tid) : nullptr;
    uint4* n_row        = HAS_NORM ? (reinterpret_cast<uint4*>(normed + (int64_t)m * stride_om) + tid) : nullptr;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float a = ga[c];
        const uint4 r_u4 = __ldg(r_row + c * 256);
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&r_u4);

        uint4 comb_u4;
        __nv_bfloat162* cp = reinterpret_cast<__nv_bfloat162*>(&comb_u4);
        float cf[8];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 rf = __bfloat1622float2(rp[i]);
            float v0 = fmaf(a, bf[2 * i + 0], rf.x);
            float v1 = fmaf(a, bf[2 * i + 1], rf.y);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
            cp[i] = b2;
            if constexpr (HAS_NORM) {
                float2 f2 = __bfloat1622float2(b2);
                cf[2 * i + 0] = f2.x;
                cf[2 * i + 1] = f2.y;
                sum_sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sum_sq));
            }
        }
        c_row[c * 256] = comb_u4;

        if constexpr (HAS_NORM) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
            if (lane == 0) s_wsum[warp] = sum_sq;
            __syncthreads();
            float tot = 0.0f;
            if (warp == 0) {
                tot = (lane < 8) ? s_wsum[lane] : 0.0f;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, off);
                if (lane == 0) s_inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            }
            __syncthreads();
            const float inv_rms = s_inv_rms;

            const uint4 nw_u4 = __ldg(nw_row + c * 256);
            const __nv_bfloat162* nwp = reinterpret_cast<const __nv_bfloat162*>(&nw_u4);
            uint4 out_u4;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 nwf = __bfloat1622float2(nwp[i]);
                float y0 = cf[2 * i + 0] * inv_rms * (1.0f + nwf.x);
                float y1 = cf[2 * i + 1] * inv_rms * (1.0f + nwf.y);
                op[i] = __floats2bfloat162_rn(y0, y1);
            }
            n_row[c * 256] = out_u4;
            if (c < 3) __syncthreads();
        }
    }
}

} // namespace

extern "C" void launch_hc_silu_gate_split(
    void* dg, void* t_act, void* gate_a,
    int M, int stride_dg, int has_gate, void* stream_ptr
) {
    if (M <= 0) return;
    dim3 grid((M + 7) / 8, 1, 1);
    hc_silu_gate_split_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        reinterpret_cast<const __nv_bfloat16*>(dg),
        reinterpret_cast<__nv_bfloat16*>(t_act),
        reinterpret_cast<float*>(gate_a),
        M, stride_dg, has_gate
    );
}

extern "C" void launch_hc_mix_epilogue(
    void* up, void* hyper_normed, void* out,
    int M, int64_t stride_up, int64_t stride_hn, void* stream_ptr
) {
    if (M <= 0) return;
    hc_mix_epilogue_kernel<<<M, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        reinterpret_cast<const __nv_bfloat16*>(up),
        reinterpret_cast<const __nv_bfloat16*>(hyper_normed),
        reinterpret_cast<__nv_bfloat16*>(out),
        stride_up, stride_hn
    );
}

extern "C" void launch_hc_combine_norm_1row(
    void* block_out, void* residual, void* gate_a, void* norm_w,
    void* combined, void* normed,
    float eps, int M,
    int64_t stride_bm, int64_t stride_rm, int64_t stride_cm, int64_t stride_om,
    int has_norm, void* stream_ptr
) {
    if (M <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto* bp  = reinterpret_cast<const __nv_bfloat16*>(block_out);
    const auto* rp  = reinterpret_cast<const __nv_bfloat16*>(residual);
    const auto* gp  = reinterpret_cast<const float*>(gate_a);
    const auto* nwp = reinterpret_cast<const __nv_bfloat16*>(norm_w);
    auto* cp        = reinterpret_cast<__nv_bfloat16*>(combined);
    auto* np        = reinterpret_cast<__nv_bfloat16*>(normed);
    if (has_norm) {
        hc_combine_norm_1row_kernel<true><<<M, 256, 0, stream>>>(
            bp, rp, gp, nwp, cp, np, eps, stride_bm, stride_rm, stride_cm, stride_om);
    } else {
        hc_combine_norm_1row_kernel<false><<<M, 256, 0, stream>>>(
            bp, rp, gp, nwp, cp, np, eps, stride_bm, stride_rm, stride_cm, stride_om);
    }
}
"""


def compile_module(context):
    lib, _ = context.compile_cuda_raw("hc_prefill_sm103_v1", _CUDA_SRC)

    fn_sg = lib.launch_hc_silu_gate_split
    fn_sg.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    fn_sg.restype = None

    fn_epi = lib.launch_hc_mix_epilogue
    fn_epi.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
    ]
    fn_epi.restype = None

    fn_comb = lib.launch_hc_combine_norm_1row
    fn_comb.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_float, ctypes.c_int,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_void_p,
    ]
    fn_comb.restype = None

    return fn_sg, fn_epi, fn_comb
