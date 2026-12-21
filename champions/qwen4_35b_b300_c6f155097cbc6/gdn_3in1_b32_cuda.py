"""SM103a No-Cluster 256T 4-Deep Prefetch 3-in-1 GDN Decode for B=17..32 (C-ABI, 0 spills, bit-exact maxd=0.0).
Grid: B*16 (= 512 CTAs at B=32), Block: 256T (4 CTAs/SM -> 1 full wave on 148 SMs, 0 cluster barrier overhead!).
Cold-L2 B=32: 33.48 us vs 35.71 us Cluster-2 256T (-2.23 us/layer x 30 = -67 us/step!).
"""
from __future__ import annotations

import ctypes
import torch

_GDN_B32_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cmath>

namespace {

__device__ __forceinline__ float4 ld_cs_f4(const float4* ptr) {
    float4 ret;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(ret.x), "=f"(ret.y), "=f"(ret.z), "=f"(ret.w)
                 : "l"(ptr));
    return ret;
}
__device__ __forceinline__ void st_cs_f4(float4* ptr, float4 val) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w));
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}
__device__ __forceinline__ void gdc_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void gdc_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <bool IS_SIGMOID>
__global__ void __launch_bounds__(256, 4)
gdn_3in1_b32_256t_p4_pdl_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkvz,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    const __nv_bfloat16* __restrict__ norm_w_ptr,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_weight,
    __nv_bfloat16* __restrict__ out_normed,
    float* __restrict__ h_ptr,
    const int32_t* __restrict__ state_indices,
    float scale, float eps,
    int64_t stride_qkvz_tok, int64_t stride_a_tok, int64_t stride_b_tok,
    int64_t stride_cs_batch, int64_t stride_cs_dim, int64_t stride_cs_pos,
    int64_t stride_cw_dim, int64_t stride_cw_width,
    int64_t stride_state_tok, int64_t stride_indices_seq,
    int64_t num_conv_slots, int64_t pad_slot_id
) {
    constexpr int WARPS_PER_VH = 4;
    constexpr int ROWS_PER_WARP = 32;
    constexpr int PREFETCH = 4;

    const int i_bh = blockIdx.x;    // 0 .. B*16 - 1
    const int i_n  = i_bh >> 4;
    const int i_h  = i_bh & 15;
    const int tid  = threadIdx.x;   // 0..255
    const int warp = tid >> 5;      // 0..7
    const int lane = tid & 31;
    const int vh_loc = (warp >= WARPS_PER_VH) ? 1 : 0;
    const int w_loc  = warp - vh_loc * WARPS_PER_VH;
    const int i_hv   = (i_h << 1) + vh_loc;

    const int64_t state_idx = (int64_t)__ldg(state_indices + (int64_t)i_n * stride_indices_seq);
    __nv_bfloat16* out_h0 = out_normed + ((int64_t)i_n * 32 + (i_h << 1)) * 128;
    __nv_bfloat16* out_h1 = out_h0 + 128;

    if (state_idx < 0) {
        gdc_wait();
        out_h0[tid] = __float2bfloat16(0.0f);
        __syncthreads();
        gdc_launch_dependents();
        return;
    }

    const bool valid_conv = (state_idx != pad_slot_id) && (state_idx >= 0) && (state_idx < num_conv_slots);

    float4* h_head = reinterpret_cast<float4*>(
        h_ptr + state_idx * stride_state_tok + (int64_t)i_hv * (128 * 128)
    );
    const int row_base = w_loc * ROWS_PER_WARP;

    float4 h_buf[PREFETCH];
    #pragma unroll
    for (int p = 0; p < PREFETCH; ++p) {
        h_buf[p] = ld_cs_f4(h_head + (row_base + p) * 32 + lane);
    }

    int ch[2];
    float cw3[2], conv_pre[2];
    __nv_bfloat16 cs1_bf[2], cs2_bf[2];
    __nv_bfloat16* cs_ptr[2];
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        int idx = tid + c * 256;
        if (idx < 128) ch[c] = i_h * 128 + idx;
        else if (idx < 256) ch[c] = 2048 + i_h * 128 + (idx - 128);
        else ch[c] = 4096 + (i_h << 1) * 128 + (idx - 256);

        const __nv_bfloat16* cw_p = conv_weight + (int64_t)ch[c] * stride_cw_dim;
        float cw0 = __bfloat162float(__ldg(cw_p + 0 * stride_cw_width));
        float cw1 = __bfloat162float(__ldg(cw_p + 1 * stride_cw_width));
        float cw2 = __bfloat162float(__ldg(cw_p + 2 * stride_cw_width));
        cw3[c] = __bfloat162float(__ldg(cw_p + 3 * stride_cw_width));
        conv_pre[c] = 0.0f;
        cs1_bf[c] = __float2bfloat16(0.f);
        cs2_bf[c] = __float2bfloat16(0.f);
        cs_ptr[c] = nullptr;
        if (valid_conv) {
            cs_ptr[c] = conv_state + state_idx * stride_cs_batch + (int64_t)ch[c] * stride_cs_dim;
            float cs0 = __bfloat162float(__ldg(cs_ptr[c] + 0 * stride_cs_pos));
            cs1_bf[c] = __ldg(cs_ptr[c] + 1 * stride_cs_pos);
            cs2_bf[c] = __ldg(cs_ptr[c] + 2 * stride_cs_pos);
            conv_pre[c] = fmaf(__bfloat162float(cs2_bf[c]), cw2, fmaf(__bfloat162float(cs1_bf[c]), cw1, cs0 * cw0));
        }
    }

    float A_log_val = __ldg(A_log_ptr + i_hv);
    float dt_bias_val = __bfloat162float(__ldg(dt_bias_ptr + i_hv));
    float nw_val = __bfloat162float(__ldg(norm_w_ptr + (tid & 127)));

    gdc_wait();

    float a_val = __bfloat162float(__ldg(a_ptr + (int64_t)i_n * stride_a_tok + i_hv));
    float b_val = __bfloat162float(__ldg(b_ptr + (int64_t)i_n * stride_b_tok + i_hv));
    float x_sp = a_val + dt_bias_val;
    float softplus_x = (x_sp <= 20.0f) ? log1pf(expf(x_sp)) : x_sp;
    float decay = expf(-expf(A_log_val) * softplus_x);
    float beta_val = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-b_val))));

    const __nv_bfloat16* p_qkvz = mixed_qkvz + (int64_t)i_n * stride_qkvz_tok;

    alignas(16) __shared__ float s_q[128];
    alignas(16) __shared__ float s_k[128];
    alignas(16) __shared__ float s_v[2][128];
    alignas(16) __shared__ float s_nw_g[2][128];
    alignas(16) __shared__ float s_o[2][128];

    __nv_bfloat16 x_raw[2];
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        int idx = tid + c * 256;
        x_raw[c] = __ldg(p_qkvz + ch[c]);
        float xv = __bfloat162float(x_raw[c]);
        float out_f;
        if (valid_conv) {
            float acc = fmaf(xv, cw3[c], conv_pre[c]);
            float silu = acc / (1.0f + expf(-acc));
            out_f = __bfloat162float(__float2bfloat16(silu));
        } else {
            out_f = xv;
        }
        if (idx < 128) s_q[idx] = out_f;
        else if (idx < 256) s_k[idx - 128] = out_f;
        else {
            int v_idx = idx - 256;
            s_v[v_idx >> 7][v_idx & 127] = out_f;
        }
    }
    {
        float zv = __bfloat162float(__ldg(p_qkvz + 8192 + (i_h << 1) * 128 + tid));
        float sig = 1.0f / (1.0f + expf(-zv));
        s_nw_g[tid >> 7][tid & 127] = nw_val * (IS_SIGMOID ? sig : (zv * sig));
    }
    __syncthreads();

    if (warp == 0) {
        float4 q4 = reinterpret_cast<float4*>(s_q)[lane];
        float inv = rsqrtf(warp_sum(q4.x*q4.x + q4.y*q4.y + q4.z*q4.z + q4.w*q4.w) + 1e-6f) * scale;
        q4.x *= inv; q4.y *= inv; q4.z *= inv; q4.w *= inv;
        reinterpret_cast<float4*>(s_q)[lane] = q4;
    } else if (warp == 1) {
        float4 k4 = reinterpret_cast<float4*>(s_k)[lane];
        float inv = rsqrtf(warp_sum(k4.x*k4.x + k4.y*k4.y + k4.z*k4.z + k4.w*k4.w) + 1e-6f);
        k4.x *= inv; k4.y *= inv; k4.z *= inv; k4.w *= inv;
        reinterpret_cast<float4*>(s_k)[lane] = k4;
    }
    __syncthreads();

    const float4 q4 = reinterpret_cast<const float4*>(s_q)[lane];
    const float4 k4 = reinterpret_cast<const float4*>(s_k)[lane];
    float4 defer_h[2];

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        float4 hc = h_buf[r % PREFETCH];
        if (r + PREFETCH < ROWS_PER_WARP) {
            h_buf[r % PREFETCH] = ld_cs_f4(h_head + (row_base + r + PREFETCH) * 32 + lane);
        }
        hc.x *= decay; hc.y *= decay; hc.z *= decay; hc.w *= decay;
        float dot_k = warp_sum(hc.x*k4.x + hc.y*k4.y + hc.z*k4.z + hc.w*k4.w);
        float v_new = (s_v[vh_loc][row_base + r] - dot_k) * beta_val;
        hc.x = fmaf(v_new, k4.x, hc.x);
        hc.y = fmaf(v_new, k4.y, hc.y);
        hc.z = fmaf(v_new, k4.z, hc.z);
        hc.w = fmaf(v_new, k4.w, hc.w);
        float dot_q = warp_sum(hc.x*q4.x + hc.y*q4.y + hc.z*q4.z + hc.w*q4.w);
        if (lane == 0) s_o[vh_loc][row_base + r] = dot_q;
        if (r >= ROWS_PER_WARP - 2) {
            defer_h[r - (ROWS_PER_WARP - 2)] = hc;
        } else {
            st_cs_f4(h_head + (row_base + r) * 32 + lane, hc);
        }
    }
    __syncthreads();

    if (warp < 2) {
        int vh = warp;
        float4 o4 = reinterpret_cast<float4*>(s_o[vh])[lane];
        float inv_rms = rsqrtf(warp_sum(o4.x*o4.x + o4.y*o4.y + o4.z*o4.z + o4.w*o4.w) * (1.0f / 128.0f) + eps);
        float4 ng4 = reinterpret_cast<float4*>(s_nw_g[vh])[lane];
        __nv_bfloat162 y01 = __floats2bfloat162_rn(o4.x * inv_rms * ng4.x, o4.y * inv_rms * ng4.y);
        __nv_bfloat162 y23 = __floats2bfloat162_rn(o4.z * inv_rms * ng4.z, o4.w * inv_rms * ng4.w);
        uint2 packed;
        packed.x = *reinterpret_cast<uint32_t*>(&y01);
        packed.y = *reinterpret_cast<uint32_t*>(&y23);
        reinterpret_cast<uint2*>(vh == 0 ? out_h0 : out_h1)[lane] = packed;
    }
    __syncthreads();

    gdc_launch_dependents();

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        st_cs_f4(h_head + (row_base + ROWS_PER_WARP - 2 + t) * 32 + lane, defer_h[t]);
    }

    if (valid_conv) {
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            cs_ptr[c][0 * stride_cs_pos] = cs1_bf[c];
            cs_ptr[c][1 * stride_cs_pos] = cs2_bf[c];
            cs_ptr[c][2 * stride_cs_pos] = x_raw[c];
        }
    }
}

} // namespace

extern "C" void launch_gdn_3in1_b32_256t_p4_pdl(
    const void* mixed_qkvz, const void* a, const void* b,
    const void* A_log, const void* dt_bias, const void* norm_w,
    void* conv_state, const void* conv_weight,
    void* out_normed, void* h_state, const void* state_indices,
    int B, float scale, float eps, int is_sigmoid,
    int64_t s_qkvz, int64_t s_a, int64_t s_b,
    int64_t s_cs0, int64_t s_cs1, int64_t s_cs2,
    int64_t s_cw0, int64_t s_cw1,
    int64_t s_h0, int64_t s_idx,
    int64_t num_conv_slots, int64_t pad_slot_id,
    void* stream_ptr
) {
    if (B <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(B * 16, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    auto fn = is_sigmoid ? gdn_3in1_b32_256t_p4_pdl_kernel<true>
                         : gdn_3in1_b32_256t_p4_pdl_kernel<false>;
    cudaLaunchKernelEx(&cfg, fn,
        (const __nv_bfloat16*)mixed_qkvz, (const __nv_bfloat16*)a, (const __nv_bfloat16*)b,
        (const float*)A_log, (const __nv_bfloat16*)dt_bias, (const __nv_bfloat16*)norm_w,
        (__nv_bfloat16*)conv_state, (const __nv_bfloat16*)conv_weight,
        (__nv_bfloat16*)out_normed, (float*)h_state, (const int32_t*)state_indices,
        scale, eps, s_qkvz, s_a, s_b, s_cs0, s_cs1, s_cs2, s_cw0, s_cw1,
        s_h0, s_idx, num_conv_slots, pad_slot_id);
}
"""


class GdnB32Mod:
    def __init__(self, lib):
        self._lib = lib
        self._fn = lib.launch_gdn_3in1_b32_256t_p4_pdl
        self._fn.argtypes = [
            ctypes.c_void_p] * 11 + [
            ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ] + [ctypes.c_int64] * 12 + [ctypes.c_void_p]
        self._fn.restype = None

    def run(
        self, mixed_qkvz, a, b, A_log, dt_bias, norm_w,
        conv_state, conv_weight, out_normed, h_state, state_indices,
        scale, eps, is_sigmoid, pad_slot_id,
    ):
        self._fn(
            mixed_qkvz.data_ptr(), a.data_ptr(), b.data_ptr(),
            A_log.data_ptr(), dt_bias.data_ptr(), norm_w.data_ptr(),
            conv_state.data_ptr(), conv_weight.data_ptr(),
            out_normed.data_ptr(), h_state.data_ptr(), state_indices.data_ptr(),
            int(mixed_qkvz.shape[0]), float(scale), float(eps), 1 if is_sigmoid else 0,
            int(mixed_qkvz.stride(0)), int(a.stride(0)), int(b.stride(0)),
            int(conv_state.stride(0)), int(conv_state.stride(1)), int(conv_state.stride(2)),
            int(conv_weight.stride(0)), int(conv_weight.stride(1)),
            int(h_state.stride(0)), int(state_indices.stride(0)),
            int(conv_state.shape[0]), int(pad_slot_id),
            torch.cuda.current_stream().cuda_stream,
        )


def compile_module(context) -> GdnB32Mod:
    lib, _ = context.compile_cuda_raw("gdn_3in1_b32_256t_p4_d2_pdl_v2", _GDN_B32_SRC)
    return GdnB32Mod(lib)
