"""SM103a Fused PLE Dilated Causal Short-Conv + SiLU + State Update for Prefill (0 stack, 0 spills).

Replaces padded_seq + index_put + transpose + torch.cat + F.conv1d(conv_depthwise2d_generic) + gather + F.silu
with 1 coalesced 128-bit register-shifted CUDA kernel + 1 tiny state-update kernel.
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

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

template <typename StateT>
__device__ __forceinline__ uint4 load_conv_u4(
    const __nv_bfloat16* __restrict__ x,
    const StateT* __restrict__ st_ptr,
    int64_t seq_start,
    int pos,
    int C,
    int c_base,
    int64_t state_stride_c
) {
    if (pos >= 9) {
        return __ldg(reinterpret_cast<const uint4*>(x + (seq_start + (pos - 9)) * C + c_base));
    }
    uint4 u;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        StateT s0 = __ldg(st_ptr + (int64_t)(c_base + 2 * i + 0) * state_stride_c + pos);
        StateT s1 = __ldg(st_ptr + (int64_t)(c_base + 2 * i + 1) * state_stride_c + pos);
        if constexpr (sizeof(StateT) == 2) {
            p[i] = __halves2bfloat162(s0, s1);
        } else {
            p[i] = __floats2bfloat162_rn((float)s0, (float)s1);
        }
    }
    return u;
}

template <typename StateT, int BLOCK_T>
__global__ void __launch_bounds__(128)
ple_short_conv_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w_t,
    const StateT* __restrict__ conv_state,
    const int64_t* __restrict__ cu_seqlens,
    const int64_t* __restrict__ state_indices,
    __nv_bfloat16* __restrict__ out,
    int C,
    int64_t state_stride_slot,
    int64_t state_stride_c
) {
    const int b = blockIdx.z;
    const int64_t seq_start = __ldg(cu_seqlens + b);
    const int64_t seq_end   = __ldg(cu_seqlens + b + 1);
    const int seq_len = (int)(seq_end - seq_start);
    const int t0 = blockIdx.x * BLOCK_T;
    if (t0 >= seq_len) return;
    const int t_end = min(seq_len, t0 + BLOCK_T);

    const int c_base = blockIdx.y * 1024 + threadIdx.x * 8;
    if (c_base >= C) return;

    const float4* wp0 = reinterpret_cast<const float4*>(w_t + (int64_t)0 * C + c_base);
    const float4* wp1 = reinterpret_cast<const float4*>(w_t + (int64_t)1 * C + c_base);
    const float4* wp2 = reinterpret_cast<const float4*>(w_t + (int64_t)2 * C + c_base);
    const float4* wp3 = reinterpret_cast<const float4*>(w_t + (int64_t)3 * C + c_base);

    const float4 w0a = __ldg(wp0 + 0), w0b = __ldg(wp0 + 1);
    const float4 w1a = __ldg(wp1 + 0), w1b = __ldg(wp1 + 1);
    const float4 w2a = __ldg(wp2 + 0), w2b = __ldg(wp2 + 1);
    const float4 w3a = __ldg(wp3 + 0), w3b = __ldg(wp3 + 1);

    const int64_t slot = __ldg(state_indices + b);
    const StateT* st_ptr = conv_state + slot * state_stride_slot;

    // 9 scalar uint4 registers (ZERO stack, ZERO dynamic indexing!)
    uint4 r0 = load_conv_u4(x, st_ptr, seq_start, t0 + 0, C, c_base, state_stride_c);
    uint4 r1 = load_conv_u4(x, st_ptr, seq_start, t0 + 1, C, c_base, state_stride_c);
    uint4 r2 = load_conv_u4(x, st_ptr, seq_start, t0 + 2, C, c_base, state_stride_c);
    uint4 r3 = load_conv_u4(x, st_ptr, seq_start, t0 + 3, C, c_base, state_stride_c);
    uint4 r4 = load_conv_u4(x, st_ptr, seq_start, t0 + 4, C, c_base, state_stride_c);
    uint4 r5 = load_conv_u4(x, st_ptr, seq_start, t0 + 5, C, c_base, state_stride_c);
    uint4 r6 = load_conv_u4(x, st_ptr, seq_start, t0 + 6, C, c_base, state_stride_c);
    uint4 r7 = load_conv_u4(x, st_ptr, seq_start, t0 + 7, C, c_base, state_stride_c);
    uint4 r8 = load_conv_u4(x, st_ptr, seq_start, t0 + 8, C, c_base, state_stride_c);

    auto eval_pair = [](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
                        float wa0, float wa1, float wb0, float wb1,
                        float wc0, float wc1, float wd0, float wd1) -> uint32_t {
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3));
        float y0 = fmaf(wa0, f0.x, fmaf(wb0, f1.x, fmaf(wc0, f2.x, wd0 * f3.x)));
        float y1 = fmaf(wa1, f0.y, fmaf(wb1, f1.y, fmaf(wc1, f2.y, wd1 * f3.y)));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(y0, y1);
        float2 bf = __bfloat1622float2(b2);
        __nv_bfloat162 res = __floats2bfloat162_rn(silu_f(bf.x), silu_f(bf.y));
        return *reinterpret_cast<uint32_t*>(&res);
    };

    for (int t = t0; t < t_end; ++t) {
        uint4 cur = __ldg(reinterpret_cast<const uint4*>(x + (seq_start + t) * C + c_base));
        uint4 out_u4;
        out_u4.x = eval_pair(r0.x, r3.x, r6.x, cur.x, w0a.x, w0a.y, w1a.x, w1a.y, w2a.x, w2a.y, w3a.x, w3a.y);
        out_u4.y = eval_pair(r0.y, r3.y, r6.y, cur.y, w0a.z, w0a.w, w1a.z, w1a.w, w2a.z, w2a.w, w3a.z, w3a.w);
        out_u4.z = eval_pair(r0.z, r3.z, r6.z, cur.z, w0b.x, w0b.y, w1b.x, w1b.y, w2b.x, w2b.y, w3b.x, w3b.y);
        out_u4.w = eval_pair(r0.w, r3.w, r6.w, cur.w, w0b.z, w0b.w, w1b.z, w1b.w, w2b.z, w2b.w, w3b.z, w3b.w);
        *reinterpret_cast<uint4*>(out + (seq_start + t) * C + c_base) = out_u4;

        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = cur;
    }
}

template <typename StateT>
__global__ void __launch_bounds__(256)
ple_short_conv_update_state_kernel(
    const __nv_bfloat16* __restrict__ x,
    StateT* __restrict__ conv_state,
    const int64_t* __restrict__ cu_seqlens,
    const int64_t* __restrict__ src_state_indices,
    const int64_t* __restrict__ dst_state_indices,
    const int64_t* __restrict__ offsets,
    int C,
    int64_t state_stride_slot,
    int64_t state_stride_c
) {
    const int b = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;

    const int64_t seq_start = __ldg(cu_seqlens + b);
    const int64_t src_slot  = __ldg(src_state_indices + b);
    const int64_t dst_slot  = __ldg(dst_state_indices + b);
    const int64_t off       = __ldg(offsets + b);

    const StateT* src_st = conv_state + src_slot * state_stride_slot + (int64_t)c * state_stride_c;
    StateT* dst_st       = conv_state + dst_slot * state_stride_slot + (int64_t)c * state_stride_c;

    auto read_one = [&](int j) -> StateT {
        int64_t pos = off + j;
        if (pos < 9) return src_st[pos];
        __nv_bfloat16 xv = __ldg(x + (seq_start + (pos - 9)) * C + c);
        if constexpr (sizeof(StateT) == 2) return xv;
        else return __bfloat162float(xv);
    };
    StateT v0 = read_one(0), v1 = read_one(1), v2 = read_one(2);
    StateT v3 = read_one(3), v4 = read_one(4), v5 = read_one(5);
    StateT v6 = read_one(6), v7 = read_one(7), v8 = read_one(8);
    dst_st[0] = v0; dst_st[1] = v1; dst_st[2] = v2;
    dst_st[3] = v3; dst_st[4] = v4; dst_st[5] = v5;
    dst_st[6] = v6; dst_st[7] = v7; dst_st[8] = v8;
}

} // namespace

extern "C" void launch_ple_short_conv_prefill(
    void* x, void* w_t, void* conv_state,
    void* cu_seqlens, void* state_indices, void* out,
    void* track_dst_indices, void* track_offsets, int has_track,
    int B, int max_len, int C,
    int64_t state_stride_slot, int64_t state_stride_c,
    int state_is_fp32, void* stream_ptr
) {
    if (B <= 0 || max_len <= 0 || C <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int BLOCK_T = 64;
    int max_t_blocks = (max_len + BLOCK_T - 1) / BLOCK_T;
    dim3 grid1(max_t_blocks, (C + 1023) / 1024, B);
    dim3 grid2((C + 255) / 256, B, 1);

    const auto* xp   = reinterpret_cast<const __nv_bfloat16*>(x);
    const auto* wp   = reinterpret_cast<const float*>(w_t);
    const auto* cup  = reinterpret_cast<const int64_t*>(cu_seqlens);
    const auto* sip  = reinterpret_cast<const int64_t*>(state_indices);
    auto* op         = reinterpret_cast<__nv_bfloat16*>(out);

    if (state_is_fp32) {
        auto* sp = reinterpret_cast<float*>(conv_state);
        ple_short_conv_prefill_kernel<float, BLOCK_T><<<grid1, 128, 0, stream>>>(
            xp, wp, sp, cup, sip, op, C, state_stride_slot, state_stride_c);
        if (has_track) {
            ple_short_conv_update_state_kernel<float><<<grid2, 256, 0, stream>>>(
                xp, sp, cup, sip,
                reinterpret_cast<const int64_t*>(track_dst_indices),
                reinterpret_cast<const int64_t*>(track_offsets),
                C, state_stride_slot, state_stride_c);
        }
    } else {
        auto* sp = reinterpret_cast<__nv_bfloat16*>(conv_state);
        ple_short_conv_prefill_kernel<__nv_bfloat16, BLOCK_T><<<grid1, 128, 0, stream>>>(
            xp, wp, sp, cup, sip, op, C, state_stride_slot, state_stride_c);
        if (has_track) {
            ple_short_conv_update_state_kernel<__nv_bfloat16><<<grid2, 256, 0, stream>>>(
                xp, sp, cup, sip,
                reinterpret_cast<const int64_t*>(track_dst_indices),
                reinterpret_cast<const int64_t*>(track_offsets),
                C, state_stride_slot, state_stride_c);
        }
    }
}

extern "C" void launch_ple_short_conv_update_state(
    void* x, void* conv_state,
    void* cu_seqlens, void* src_state_indices, void* dst_state_indices, void* offsets,
    int B, int C, int64_t state_stride_slot, int64_t state_stride_c,
    int state_is_fp32, void* stream_ptr
) {
    if (B <= 0 || C <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid2((C + 255) / 256, B, 1);
    const auto* xp  = reinterpret_cast<const __nv_bfloat16*>(x);
    const auto* cup = reinterpret_cast<const int64_t*>(cu_seqlens);
    const auto* sip = reinterpret_cast<const int64_t*>(src_state_indices);
    const auto* dip = reinterpret_cast<const int64_t*>(dst_state_indices);
    const auto* ofp = reinterpret_cast<const int64_t*>(offsets);
    if (state_is_fp32) {
        ple_short_conv_update_state_kernel<float><<<grid2, 256, 0, stream>>>(
            xp, reinterpret_cast<float*>(conv_state), cup, sip, dip, ofp, C, state_stride_slot, state_stride_c);
    } else {
        ple_short_conv_update_state_kernel<__nv_bfloat16><<<grid2, 256, 0, stream>>>(
            xp, reinterpret_cast<__nv_bfloat16*>(conv_state), cup, sip, dip, ofp, C, state_stride_slot, state_stride_c);
    }
}
"""


def compile_module(context):
    lib, _ = context.compile_cuda_raw("ple_short_conv_prefill_v2", _CUDA_SRC)
    fn_conv = lib.launch_ple_short_conv_prefill
    fn_conv.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_void_p,
    ]
    fn_conv.restype = None

    fn_upd = lib.launch_ple_short_conv_update_state
    fn_upd.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_void_p,
    ]
    fn_upd.restype = None
    return fn_conv, fn_upd
