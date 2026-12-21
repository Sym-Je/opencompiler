"""SM103a Fused GDN Prefill Gating + Exp (C-ABI, 0 spills):
Fuses fused_gdn_gating(A_log, a, b, dt_bias) + torch.exp(g.float()) + beta.float()
into ONE 1-warp-per-token (32 heads) CUDA kernel outputting float32 (alpha_fi, beta_fi)
directly for FlashInfer SM100 chunk_gated_delta_rule!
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

template <bool DT_IS_BF16>
__global__ void __launch_bounds__(256)
gdn_prefill_gating_exp_h32_kernel(
    const float* __restrict__ A_log,        // [32] fp32
    const __nv_bfloat16* __restrict__ a,    // [T, stride_a] bf16
    const __nv_bfloat16* __restrict__ b,    // [T, stride_b] bf16
    const void* __restrict__ dt_bias,       // [32] bf16 or fp32
    float* __restrict__ alpha_out,          // [T, 32] fp32 = exp(-exp(A_log) * softplus(a + dt_bias))
    float* __restrict__ beta_out,           // [T, 32] fp32 = sigmoid(b)
    int T, int64_t stride_a, int64_t stride_b
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31; // head 0..31

    const float neg_exp_a = -expf(__ldg(A_log + lane));
    float bias;
    if constexpr (DT_IS_BF16) {
        bias = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(dt_bias) + lane));
    } else {
        bias = __ldg(reinterpret_cast<const float*>(dt_bias) + lane);
    }

    const int t = blockIdx.x * 8 + warp;
    if (t >= T) return;

    const float av = __bfloat162float(__ldg(a + (int64_t)t * stride_a + lane));
    const float bv = __bfloat162float(__ldg(b + (int64_t)t * stride_b + lane));
    const float x = av + bias;
    const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
    const float g = neg_exp_a * sp;
    alpha_out[(int64_t)t * 32 + lane] = expf(g);
    beta_out[(int64_t)t * 32 + lane]  = 1.0f / (1.0f + expf(-bv));
}

} // namespace

extern "C" void launch_gdn_prefill_gating_exp_h32(
    void* A_log, void* a, void* b, void* dt_bias,
    void* alpha_out, void* beta_out,
    int T, int64_t stride_a, int64_t stride_b, int dt_is_bf16, void* stream_ptr
) {
    if (T <= 0) return;
    int grid = (T + 7) / 8;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (dt_is_bf16) {
        gdn_prefill_gating_exp_h32_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(A_log),
            reinterpret_cast<const __nv_bfloat16*>(a),
            reinterpret_cast<const __nv_bfloat16*>(b),
            dt_bias,
            reinterpret_cast<float*>(alpha_out),
            reinterpret_cast<float*>(beta_out),
            T, stride_a, stride_b);
    } else {
        gdn_prefill_gating_exp_h32_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(A_log),
            reinterpret_cast<const __nv_bfloat16*>(a),
            reinterpret_cast<const __nv_bfloat16*>(b),
            dt_bias,
            reinterpret_cast<float*>(alpha_out),
            reinterpret_cast<float*>(beta_out),
            T, stride_a, stride_b);
    }
}
"""


def compile_module(context):
    lib, _ = context.compile_cuda_raw("gdn_prefill_gating_exp_h32_v1", _CUDA_SRC)
    fn = lib.launch_gdn_prefill_gating_exp_h32
    fn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
    ]
    fn.restype = None
    return fn
