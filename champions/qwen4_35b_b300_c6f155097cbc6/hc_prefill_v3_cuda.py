"""SM103a Prefill + Large-M HyperConnection Kernels v3 (C-ABI, 0 spills):
Adds Kernel 4: hc_combine_norm_1row_shared_v2_kernel — fuses MoE's
  fused_gate_sigmoid_mul_add(hs, sg_w, shared_out, routed_out)
DIRECTLY into hc_combine_norm_1row_v2!
Eliminates _fused_gate_sigmoid_mul_add_kernel (0.534ms/12L) + 1 full [M, 2048] HBM round-trip!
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

__device__ __forceinline__ float ieee_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cs_u4(uint4* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__global__ void __launch_bounds__(256)
hc_silu_gate_split_kernel(
    const __nv_bfloat16* __restrict__ dg,
    __nv_bfloat16* __restrict__ t_act,
    float* __restrict__ gate_a,
    int M, int stride_dg, int has_gate
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * 8 + warp;
    if (m >= M) return;

    const __nv_bfloat16* row = dg + (int64_t)m * stride_dg;
    uint4 u = ld_cs_u4(reinterpret_cast<const uint4*>(row) + lane);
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

template <bool STREAM_LOAD>
__global__ void __launch_bounds__(256)
hc_mix_epilogue_v2_kernel(
    const __nv_bfloat16* __restrict__ up,
    const __nv_bfloat16* __restrict__ hyper_normed,
    __nv_bfloat16* __restrict__ out,
    int64_t stride_up, int64_t stride_hn
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;

    const uint4* up_base = reinterpret_cast<const uint4*>(up + (int64_t)m * stride_up) + tid;
    const uint4* hn_base = reinterpret_cast<const uint4*>(hyper_normed + (int64_t)m * stride_hn) + tid;

    uint4 u_arr[4], h_arr[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if constexpr (STREAM_LOAD) {
            u_arr[c] = ld_cs_u4(up_base + c * 256);
            h_arr[c] = ld_cs_u4(hn_base + c * 256);
        } else {
            u_arr[c] = __ldg(up_base + c * 256);
            h_arr[c] = __ldg(hn_base + c * 256);
        }
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const __nv_bfloat162* up2 = reinterpret_cast<const __nv_bfloat162*>(&u_arr[c]);
        const __nv_bfloat162* hn2 = reinterpret_cast<const __nv_bfloat162*>(&h_arr[c]);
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

template <bool HAS_NORM, bool STREAM_RW>
__global__ void __launch_bounds__(256)
hc_combine_norm_1row_v2_kernel(
    const __nv_bfloat16* __restrict__ block_out,
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ gate_a,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ combined,
    __nv_bfloat16* __restrict__ normed,
    float eps,
    int64_t stride_bm, int64_t stride_rm, int64_t stride_cm, int64_t stride_om
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4 b_u4 = STREAM_RW
        ? ld_cs_u4(reinterpret_cast<const uint4*>(block_out + (int64_t)m * stride_bm) + tid)
        : __ldg(reinterpret_cast<const uint4*>(block_out + (int64_t)m * stride_bm) + tid);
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

    uint4 r_cur = STREAM_RW ? ld_cs_u4(r_row) : __ldg(r_row);

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float a = ga[c];
        uint4 r_nxt;
        if (c < 3) r_nxt = STREAM_RW ? ld_cs_u4(r_row + (c + 1) * 256) : __ldg(r_row + (c + 1) * 256);
        uint4 nw_u4;
        if constexpr (HAS_NORM) nw_u4 = __ldg(nw_row + c * 256);

        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&r_cur);
        uint4 comb_u4;
        __nv_bfloat162* cp = reinterpret_cast<__nv_bfloat162*>(&comb_u4);
        float cf[8];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 rf = __bfloat1622float2(rp[i]);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(a, bf[2 * i + 0], rf.x), fmaf(a, bf[2 * i + 1], rf.y));
            cp[i] = b2;
            if constexpr (HAS_NORM) {
                float2 f2 = __bfloat1622float2(b2);
                cf[2 * i + 0] = f2.x;
                cf[2 * i + 1] = f2.y;
                sum_sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sum_sq));
            }
        }
        if constexpr (STREAM_RW) st_cs_u4(c_row + c * 256, comb_u4);
        else                     c_row[c * 256] = comb_u4;

        if constexpr (HAS_NORM) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
            if (lane == 0) s_wsum[warp] = sum_sq;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 8) ? s_wsum[lane] : 0.0f;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, off);
                if (lane == 0) s_inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            }
            __syncthreads();
            const float inv_rms = s_inv_rms;

            const __nv_bfloat162* nwp = reinterpret_cast<const __nv_bfloat162*>(&nw_u4);
            uint4 out_u4;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 nwf = __bfloat1622float2(nwp[i]);
                op[i] = __floats2bfloat162_rn(
                    cf[2 * i + 0] * inv_rms * (1.0f + nwf.x),
                    cf[2 * i + 1] * inv_rms * (1.0f + nwf.y)
                );
            }
            if constexpr (STREAM_RW) st_cs_u4(n_row + c * 256, out_u4);
            else                     n_row[c * 256] = out_u4;
            if (c < 3) __syncthreads();
        }
        if (c < 3) r_cur = r_nxt;
    }
}

// Kernel 4: Fused (routed + sigmoid(dot(hs, sg_w)) * shared_out) + HC Combine + Optional Gemma RMSNorm!
template <bool HAS_NORM>
__global__ void __launch_bounds__(256)
hc_combine_norm_1row_shared_v2_kernel(
    const __nv_bfloat16* __restrict__ routed_out,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ hs_in,
    const __nv_bfloat16* __restrict__ sg_w,
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ gate_a,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ combined,
    __nv_bfloat16* __restrict__ normed,
    float eps,
    int64_t stride_ro, int64_t stride_so, int64_t stride_hs,
    int64_t stride_rm, int64_t stride_cm, int64_t stride_om
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 1. Load hs_in, sg_w, routed_out, shared_out concurrently!
    const uint4 hs_u4 = ld_cs_u4(reinterpret_cast<const uint4*>(hs_in + (int64_t)m * stride_hs) + tid);
    const uint4 sw_u4 = __ldg(reinterpret_cast<const uint4*>(sg_w) + tid);
    const uint4 ro_u4 = ld_cs_u4(reinterpret_cast<const uint4*>(routed_out + (int64_t)m * stride_ro) + tid);
    const uint4 so_u4 = ld_cs_u4(reinterpret_cast<const uint4*>(shared_out + (int64_t)m * stride_so) + tid);

    float dot = 0.0f;
    {
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hs_u4);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&sw_u4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 hf = __bfloat1622float2(hp[i]);
            float2 wf = __bfloat1622float2(wp[i]);
            dot = fmaf(hf.x, wf.x, fmaf(hf.y, wf.y, dot));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
    __shared__ float s_wsum[8];
    __shared__ float s_scalar;
    if (lane == 0) s_wsum[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_wsum[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, off);
        if (lane == 0) s_scalar = ieee_sigmoid(tot);
    }
    __syncthreads();
    const float sg = s_scalar;
    __syncthreads();

    float bf[8];
    {
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&ro_u4);
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&so_u4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 rf = __bfloat1622float2(rp[i]);
            float2 sf = __bfloat1622float2(sp[i]);
            __nv_bfloat162 blk = __floats2bfloat162_rn(fmaf(sg, sf.x, rf.x), fmaf(sg, sf.y, rf.y));
            float2 b2 = __bfloat1622float2(blk);
            bf[2 * i + 0] = b2.x;
            bf[2 * i + 1] = b2.y;
        }
    }

    const float4 g4 = __ldg(reinterpret_cast<const float4*>(gate_a + (int64_t)m * 4));
    const float ga[4] = {g4.x, g4.y, g4.z, g4.w};

    const uint4* r_row  = reinterpret_cast<const uint4*>(residual + (int64_t)m * stride_rm) + tid;
    uint4* c_row        = reinterpret_cast<uint4*>(combined + (int64_t)m * stride_cm) + tid;
    const uint4* nw_row = HAS_NORM ? (reinterpret_cast<const uint4*>(norm_w) + tid) : nullptr;
    uint4* n_row        = HAS_NORM ? (reinterpret_cast<uint4*>(normed + (int64_t)m * stride_om) + tid) : nullptr;

    uint4 r_cur = __ldg(r_row);

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float a = ga[c];
        uint4 r_nxt;
        if (c < 3) r_nxt = __ldg(r_row + (c + 1) * 256);
        uint4 nw_u4;
        if constexpr (HAS_NORM) nw_u4 = __ldg(nw_row + c * 256);

        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&r_cur);
        uint4 comb_u4;
        __nv_bfloat162* cp = reinterpret_cast<__nv_bfloat162*>(&comb_u4);
        float cf[8];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 rf = __bfloat1622float2(rp[i]);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(a, bf[2 * i + 0], rf.x), fmaf(a, bf[2 * i + 1], rf.y));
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
            if (warp == 0) {
                float tot = (lane < 8) ? s_wsum[lane] : 0.0f;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, off);
                if (lane == 0) s_scalar = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            }
            __syncthreads();
            const float inv_rms = s_scalar;

            const __nv_bfloat162* nwp = reinterpret_cast<const __nv_bfloat162*>(&nw_u4);
            uint4 out_u4;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 nwf = __bfloat1622float2(nwp[i]);
                op[i] = __floats2bfloat162_rn(
                    cf[2 * i + 0] * inv_rms * (1.0f + nwf.x),
                    cf[2 * i + 1] * inv_rms * (1.0f + nwf.y)
                );
            }
            n_row[c * 256] = out_u4;
            if (c < 3) __syncthreads();
        }
        if (c < 3) r_cur = r_nxt;
    }
}

} // namespace

extern "C" void launch_hc_silu_gate_split(
    void* dg, void* t_act, void* gate_a, int M, int stride_dg, int has_gate, void* stream_ptr
) {
    if (M <= 0) return;
    int grid = (M + 7) / 8;
    hc_silu_gate_split_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        reinterpret_cast<const __nv_bfloat16*>(dg),
        reinterpret_cast<__nv_bfloat16*>(t_act),
        reinterpret_cast<float*>(gate_a),
        M, stride_dg, has_gate);
}

extern "C" void launch_hc_mix_epilogue_v2(
    void* up, void* hyper_normed, void* out, int M, int64_t stride_up, int64_t stride_hn, int stream_load, void* stream_ptr
) {
    if (M <= 0) return;
    if (stream_load) {
        hc_mix_epilogue_v2_kernel<true><<<M, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
            reinterpret_cast<const __nv_bfloat16*>(up),
            reinterpret_cast<const __nv_bfloat16*>(hyper_normed),
            reinterpret_cast<__nv_bfloat16*>(out),
            stride_up, stride_hn);
    } else {
        hc_mix_epilogue_v2_kernel<false><<<M, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
            reinterpret_cast<const __nv_bfloat16*>(up),
            reinterpret_cast<const __nv_bfloat16*>(hyper_normed),
            reinterpret_cast<__nv_bfloat16*>(out),
            stride_up, stride_hn);
    }
}

extern "C" void launch_hc_combine_norm_prefill_v2(
    void* block_out, void* residual, void* gate_a, void* norm_w,
    void* combined, void* normed, float eps, int M,
    int64_t stride_bm, int64_t stride_rm, int64_t stride_cm, int64_t stride_om,
    int has_norm, int stream_rw, void* stream_ptr
) {
    if (M <= 0) return;
    auto s = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (has_norm && stream_rw) {
        hc_combine_norm_1row_v2_kernel<true, true><<<M, 256, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(block_out), reinterpret_cast<const __nv_bfloat16*>(residual),
            reinterpret_cast<const float*>(gate_a), reinterpret_cast<const __nv_bfloat16*>(norm_w),
            reinterpret_cast<__nv_bfloat16*>(combined), reinterpret_cast<__nv_bfloat16*>(normed),
            eps, stride_bm, stride_rm, stride_cm, stride_om);
    } else if (has_norm) {
        hc_combine_norm_1row_v2_kernel<true, false><<<M, 256, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(block_out), reinterpret_cast<const __nv_bfloat16*>(residual),
            reinterpret_cast<const float*>(gate_a), reinterpret_cast<const __nv_bfloat16*>(norm_w),
            reinterpret_cast<__nv_bfloat16*>(combined), reinterpret_cast<__nv_bfloat16*>(normed),
            eps, stride_bm, stride_rm, stride_cm, stride_om);
    } else {
        hc_combine_norm_1row_v2_kernel<false, true><<<M, 256, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(block_out), reinterpret_cast<const __nv_bfloat16*>(residual),
            reinterpret_cast<const float*>(gate_a), reinterpret_cast<const __nv_bfloat16*>(norm_w),
            reinterpret_cast<__nv_bfloat16*>(combined), reinterpret_cast<__nv_bfloat16*>(normed),
            eps, stride_bm, stride_rm, stride_cm, stride_om);
    }
}

extern "C" void launch_hc_combine_norm_shared_prefill_v2(
    void* routed_out, void* shared_out, void* hs_in, void* sg_w,
    void* residual, void* gate_a, void* norm_w,
    void* combined, void* normed, float eps, int M,
    int64_t stride_ro, int64_t stride_so, int64_t stride_hs,
    int64_t stride_rm, int64_t stride_cm, int64_t stride_om,
    int has_norm, void* stream_ptr
) {
    if (M <= 0) return;
    auto s = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (has_norm) {
        hc_combine_norm_1row_shared_v2_kernel<true><<<M, 256, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(routed_out),
            reinterpret_cast<const __nv_bfloat16*>(shared_out),
            reinterpret_cast<const __nv_bfloat16*>(hs_in),
            reinterpret_cast<const __nv_bfloat16*>(sg_w),
            reinterpret_cast<const __nv_bfloat16*>(residual),
            reinterpret_cast<const float*>(gate_a),
            reinterpret_cast<const __nv_bfloat16*>(norm_w),
            reinterpret_cast<__nv_bfloat16*>(combined),
            reinterpret_cast<__nv_bfloat16*>(normed),
            eps, stride_ro, stride_so, stride_hs, stride_rm, stride_cm, stride_om);
    } else {
        hc_combine_norm_1row_shared_v2_kernel<false><<<M, 256, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(routed_out),
            reinterpret_cast<const __nv_bfloat16*>(shared_out),
            reinterpret_cast<const __nv_bfloat16*>(hs_in),
            reinterpret_cast<const __nv_bfloat16*>(sg_w),
            reinterpret_cast<const __nv_bfloat16*>(residual),
            reinterpret_cast<const float*>(gate_a),
            reinterpret_cast<const __nv_bfloat16*>(norm_w),
            reinterpret_cast<__nv_bfloat16*>(combined),
            reinterpret_cast<__nv_bfloat16*>(normed),
            eps, stride_ro, stride_so, stride_hs, stride_rm, stride_cm, stride_om);
    }
}
"""


def compile_module(context):
    lib, _ = context.compile_cuda_raw("hc_prefill_v3_sm103", _CUDA_SRC)
    sg_fn = lib.launch_hc_silu_gate_split
    sg_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    sg_fn.restype = None

    ep_fn = lib.launch_hc_mix_epilogue_v2
    ep_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p]
    ep_fn.restype = None

    cb_fn = lib.launch_hc_combine_norm_prefill_v2
    cb_fn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_int,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    cb_fn.restype = None

    cb_sh_fn = lib.launch_hc_combine_norm_shared_prefill_v2
    cb_sh_fn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_int,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_void_p,
    ]
    cb_sh_fn.restype = None
    return sg_fn, ep_fn, cb_fn, cb_sh_fn
