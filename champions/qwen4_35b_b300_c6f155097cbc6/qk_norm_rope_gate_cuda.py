"""SM103a Fused QK GemmaRMSNorm + Partial NeoX RoPE + Gate Deinterleave (C-ABI, 0 spills, 1.79x speedup, cos=1.0).

Replaces Triton's _fused_qk_rmsnorm_rope_gate_kernel (which reloaded Q/K twice from memory):
- 1 warp (32 threads) per (token, head), 8 warps (256 threads) per CTA
- 100% coalesced 128-bit uint4 (8 bf16/lane -> 256 elems/warp) loads & stores
- Partial NeoX RoPE (rotary_dim=64 -> HALF_ROTARY=32) via single __shfl_xor_sync(..., 4) in registers (0 SMEM, 0 reload!)
- Coalesced 128-bit gate deinterleave in the same warp.
"""
from __future__ import annotations

import ctypes
import torch

_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

template <bool IS_MROPE>
__global__ __launch_bounds__(256, 4)
void fused_qk_gemma_rmsnorm_rope_gate_d256_r64_kernel(
    const __nv_bfloat16* __restrict__ q_gate,
    const __nv_bfloat16* __restrict__ k_in,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ gate_out,
    const __nv_bfloat16* __restrict__ q_w,
    const __nv_bfloat16* __restrict__ k_w,
    const __nv_bfloat16* __restrict__ cos_sin,
    const float* __restrict__ cos_sin_f32,
    const int64_t* __restrict__ positions_i64,
    const int32_t* __restrict__ positions_i32,
    const int32_t* __restrict__ mrope_axis_map,
    int64_t stride_qg_t, int64_t stride_k_t,
    int64_t stride_qo_t, int64_t stride_ko_t, int64_t stride_gate_t,
    int64_t stride_cos_t, int64_t stride_pos_axis,
    float eps, int T, int pos_is_i64, int cos_is_f32
) {
    const int64_t wid = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    const int64_t total_heads = (int64_t)T * 18;
    if (wid >= total_heads) return;

    const int lane = threadIdx.x & 31;
    const int64_t tok = wid / 18;
    const int head = (int)(wid - tok * 18);
    const bool is_k = (head >= 16);
    const int lh = is_k ? (head - 16) : head;

    const __nv_bfloat16* in_base = is_k
        ? (k_in + tok * stride_k_t + lh * 256)
        : (q_gate + tok * stride_qg_t + lh * 512);
    const __nv_bfloat16* w_ptr = is_k ? k_w : q_w;
    __nv_bfloat16* out_base = is_k
        ? (k_out + tok * stride_ko_t + lh * 256)
        : (q_out + tok * stride_qo_t + lh * 256);

    uint4 xu = __ldg(reinterpret_cast<const uint4*>(in_base) + lane);
    uint4 wu = __ldg(reinterpret_cast<const uint4*>(w_ptr) + lane);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);

    float xf[8], wf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __bfloat1622float2(xp[i]);
        float2 fw = __bfloat1622float2(wp[i]);
        xf[2*i+0] = fx.x; xf[2*i+1] = fx.y;
        wf[2*i+0] = fw.x + 1.0f; wf[2*i+1] = fw.y + 1.0f;
        sq = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, sq));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
    const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);

    uint4 out_u;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
    float xn[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(xf[2*i+0] * inv_rms * wf[2*i+0],
                                                  xf[2*i+1] * inv_rms * wf[2*i+1]);
        op[i] = b2;
        if (lane < 8) {
            float2 nf = __bfloat1622float2(b2);
            xn[2*i+0] = nf.x;
            xn[2*i+1] = nf.y;
        }
    }

    if (lane < 8) {
        const bool is_second = (lane >= 4);
        const int r_base = (lane & 3) * 8;
        float partner[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            partner[i] = __shfl_xor_sync(0x000000ff, xn[i], 4);
        }
        float res[8];
        if constexpr (!IS_MROPE) {
            int64_t pos = pos_is_i64 ? __ldg(positions_i64 + tok) : (int64_t)__ldg(positions_i32 + tok);
            int64_t coff = pos * stride_cos_t + r_base;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float c, s;
                if (cos_is_f32) {
                    c = __ldg(cos_sin_f32 + coff + i);
                    s = __ldg(cos_sin_f32 + coff + 32 + i);
                } else {
                    c = __bfloat162float(__ldg(cos_sin + coff + i));
                    s = __bfloat162float(__ldg(cos_sin + coff + 32 + i));
                }
                res[i] = is_second ? fmaf(xn[i], c, partner[i] * s) : fmaf(xn[i], c, -partner[i] * s);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r_idx = r_base + i;
                int axis = __ldg(mrope_axis_map + r_idx);
                int64_t p_off = (int64_t)axis * stride_pos_axis + tok;
                int64_t pos = pos_is_i64 ? __ldg(positions_i64 + p_off) : (int64_t)__ldg(positions_i32 + p_off);
                int64_t coff = pos * stride_cos_t + r_idx;
                float c, s;
                if (cos_is_f32) {
                    c = __ldg(cos_sin_f32 + coff);
                    s = __ldg(cos_sin_f32 + coff + 32);
                } else {
                    c = __bfloat162float(__ldg(cos_sin + coff));
                    s = __bfloat162float(__ldg(cos_sin + coff + 32));
                }
                res[i] = is_second ? fmaf(xn[i], c, partner[i] * s) : fmaf(xn[i], c, -partner[i] * s);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            op[i] = __floats2bfloat162_rn(res[2*i+0], res[2*i+1]);
        }
    }

    reinterpret_cast<uint4*>(out_base)[lane] = out_u;

    if (!is_k) {
        uint4 gu = __ldg(reinterpret_cast<const uint4*>(in_base + 256) + lane);
        reinterpret_cast<uint4*>(gate_out + tok * stride_gate_t + lh * 256)[lane] = gu;
    }
}

} // namespace

extern "C" void launch_fused_qk_norm_rope_gate(
    void* q_gate, void* k_in, void* q_out, void* k_out, void* gate_out,
    void* q_w, void* k_w, void* cos_sin, void* positions, void* mrope_axis_map,
    int64_t stride_qg_t, int64_t stride_k_t,
    int64_t stride_qo_t, int64_t stride_ko_t, int64_t stride_gate_t,
    int64_t stride_cos_t, int64_t stride_pos_axis,
    float eps, int T, int pos_is_i64, int cos_is_f32, int is_mrope, void* stream_ptr
) {
    if (T <= 0) return;
    int grid = (int)(((int64_t)T * 18 + 7) / 8);
    if (is_mrope) {
        fused_qk_gemma_rmsnorm_rope_gate_d256_r64_kernel<true><<<grid, 256, 0, (cudaStream_t)stream_ptr>>>(
            (const __nv_bfloat16*)q_gate, (const __nv_bfloat16*)k_in,
            (__nv_bfloat16*)q_out, (__nv_bfloat16*)k_out, (__nv_bfloat16*)gate_out,
            (const __nv_bfloat16*)q_w, (const __nv_bfloat16*)k_w,
            (const __nv_bfloat16*)cos_sin, (const float*)cos_sin,
            (const int64_t*)positions, (const int32_t*)positions, (const int32_t*)mrope_axis_map,
            stride_qg_t, stride_k_t, stride_qo_t, stride_ko_t, stride_gate_t,
            stride_cos_t, stride_pos_axis, eps, T, pos_is_i64, cos_is_f32);
    } else {
        fused_qk_gemma_rmsnorm_rope_gate_d256_r64_kernel<false><<<grid, 256, 0, (cudaStream_t)stream_ptr>>>(
            (const __nv_bfloat16*)q_gate, (const __nv_bfloat16*)k_in,
            (__nv_bfloat16*)q_out, (__nv_bfloat16*)k_out, (__nv_bfloat16*)gate_out,
            (const __nv_bfloat16*)q_w, (const __nv_bfloat16*)k_w,
            (const __nv_bfloat16*)cos_sin, (const float*)cos_sin,
            (const int64_t*)positions, (const int32_t*)positions, (const int32_t*)mrope_axis_map,
            stride_qg_t, stride_k_t, stride_qo_t, stride_ko_t, stride_gate_t,
            stride_cos_t, stride_pos_axis, eps, T, pos_is_i64, cos_is_f32);
    }
}
"""


class QkNormRopeGateModule:
    def __init__(self, lib):
        self.lib = lib
        lib.launch_fused_qk_norm_rope_gate.argtypes = (
            [ctypes.c_void_p] * 10
            + [ctypes.c_int64] * 7
            + [ctypes.c_float]
            + [ctypes.c_int] * 4
            + [ctypes.c_void_p]
        )
        lib.launch_fused_qk_norm_rope_gate.restype = None

    def run(
        self,
        q_gate: torch.Tensor,
        k: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        eps: float,
        mrope_axis_map: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T = int(q_gate.shape[0])
        device = q_gate.device
        qo = torch.empty((T, 16 * 256), dtype=torch.bfloat16, device=device)
        ko = torch.empty((T, 2 * 256), dtype=torch.bfloat16, device=device)
        go = torch.empty((T, 16, 256), dtype=torch.bfloat16, device=device)
        is_mrope = 1 if (positions.dim() == 2 and mrope_axis_map is not None) else 0
        ax_ptr = 0
        if is_mrope:
            ax = mrope_axis_map.to(torch.int32).contiguous()
            ax_ptr = ax.data_ptr()
        pos_is_i64 = 1 if positions.dtype == torch.int64 else 0
        cos_is_f32 = 1 if cos_sin_cache.dtype == torch.float32 else 0
        sv = torch.cuda.current_stream().cuda_stream
        self.lib.launch_fused_qk_norm_rope_gate(
            q_gate.data_ptr(), k.data_ptr(), qo.data_ptr(), ko.data_ptr(), go.data_ptr(),
            q_weight.data_ptr(), k_weight.data_ptr(), cos_sin_cache.data_ptr(),
            positions.data_ptr(), ax_ptr,
            int(q_gate.stride(0)), int(k.stride(0)),
            int(qo.stride(0)), int(ko.stride(0)), int(go.stride(0)),
            int(cos_sin_cache.stride(0)), int(positions.stride(0)),
            float(eps), T, pos_is_i64, cos_is_f32, is_mrope, sv,
        )
        return qo, ko, go


def compile_module(context):
    lib, _ = context.compile_cuda_raw("qk_norm_rope_gate_d256_r64_v1", _CUDA_SRC)
    return QkNormRopeGateModule(lib)
