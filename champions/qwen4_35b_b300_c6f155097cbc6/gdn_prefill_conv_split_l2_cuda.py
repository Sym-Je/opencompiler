"""SM103a 3-in-1 Fused GDN Prefill CausalConv1D (K=4, SiLU) + QKV Split + Q/K L2Norm (C-ABI, 0 spills).

Replaces THREE separate memory-bound kernels per GDN prefill layer:
  1. _causal_conv1d_fwd_kernel (18.3 ms on Fast / ~61 ms on Slow)
  2. fused_qkv_split_gdn_prefill_kernel (6.7 ms on Fast / ~22 ms on Slow)
  3. gdn_prefill_qkv_prepare_fwd / l2norm_fwd(q) + l2norm_fwd(k) (~5 ms on Fast / ~17 ms on Slow)

Reads mixed_qkv [T, 8192] (arbitrary row stride, e.g. 12288) ONCE with 128-bit uint4 loads,
performs causal conv1d + SiLU in registers/SMEM, applies 16-lane warp-shuffle L2-norm to Q/K
heads (h < 32), writes contiguous q_out [T, 16, 128], k_out [T, 16, 128], v_out [T, 32, 128],
and updates conv_states in a race-free ~2us follow-up kernel!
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

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

// Kernel 1: Fused CausalConv1D (K=4, SiLU) + Split(Q,K,V) + L2Norm(Q,K).
// Grid: dim3(max_t_tiles, 64, B) where T_TILE = 64 tokens, 64 heads of 128 dims (16Q+16K+32V).
// Block: 256 threads = 16 half-warps (lane16 = 0..15 -> 8 bf16 = 16B uint4 = 128 elems per head!).
// SMEM: 67 rows x 128 bf16 = 17,152 bytes (16.75 KB) -> 100% occupancy!
__global__ void __launch_bounds__(256)
gdn_prefill_conv_split_l2_kernel(
    const __nv_bfloat16* __restrict__ X,          // [T, 8192] with row stride stride_xm
    const float* __restrict__ W_t,                // [4, 8192] fp32 transposed conv weight
    const float* __restrict__ bias,               // [8192] fp32 or nullptr
    const __nv_bfloat16* __restrict__ conv_state, // [pool, 8192, 3] (strided cs_s0, cs_s1, cs_s2)
    const int32_t* __restrict__ query_start_loc,  // [B + 1]
    const int32_t* __restrict__ cache_indices,    // [B]
    const uint8_t* __restrict__ has_init_state,   // [B]
    __nv_bfloat16* __restrict__ Q_out,            // [T, 16, 128] contiguous
    __nv_bfloat16* __restrict__ K_out,            // [T, 16, 128] contiguous
    __nv_bfloat16* __restrict__ V_out,            // [T, 32, 128] contiguous
    int64_t stride_xm,
    int64_t cs_s0, int64_t cs_s1, int64_t cs_s2,
    float eps
) {
    const int t_blk = blockIdx.x;     // tile index within sequence (each tile = 64 tokens)
    const int h     = blockIdx.y;     // 0..63 (0..15=Q, 16..31=K, 32..63=V)
    const int b     = blockIdx.z;     // batch index

    const int bos = __ldg(query_start_loc + b);
    const int eos = __ldg(query_start_loc + b + 1);
    const int seq_len = eos - bos;
    const int t0 = t_blk * 64;
    if (t0 >= seq_len) return;

    const int tid = threadIdx.x;      // 0..255
    const int hw  = tid >> 4;         // 0..15 (half-warp)
    const int lane16 = tid & 15;      // 0..15 -> 8 bf16 elems = 16B
    const int c_base = h * 128 + lane16 * 8;

    const int c_idx = __ldg(cache_indices + b);
    if (c_idx < 0) return;  // PAD_SLOT_ID

    // Shared memory tile: 67 rows x 16 uint4 (= 67 x 128 bf16 = 17,152 B)
    __shared__ uint4 s_x[67][16];

    // Load 67 rows into SMEM (rows 0..2 = halo t0-3..t0-1; rows 3..66 = t0..t0+63)
    const bool use_init = (t0 == 0) && (has_init_state != nullptr) && (__ldg(has_init_state + b) != 0);
    const int n_valid = min(64, seq_len - t0);

    // 1. Halo rows 0..2 (3 rows -> hw 0, 1, 2)
    if (hw < 3) {
        int rel_t = t0 - 3 + hw;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (rel_t >= 0) {
            const __nv_bfloat16* src = X + (int64_t)(bos + rel_t) * stride_xm + c_base;
            val = __ldg(reinterpret_cast<const uint4*>(src));
        } else if (use_init) {
            // Read from conv_state[c_idx, c_base..c_base+7, hw]
            const __nv_bfloat16* cs_base = conv_state + (int64_t)c_idx * cs_s0 + (int64_t)hw * cs_s2;
            __nv_bfloat16 tmp[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                tmp[i] = __ldg(cs_base + (int64_t)(c_base + i) * cs_s1);
            }
            val = *reinterpret_cast<const uint4*>(tmp);
        }
        s_x[hw][lane16] = val;
    }

    // 2. Main 64 rows -> 4 iterations of 16 half-warps (100% coalesced 128-bit loads!)
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int r = step * 16 + hw;
        if (r < n_valid) {
            const __nv_bfloat16* src = X + (int64_t)(bos + t0 + r) * stride_xm + c_base;
            s_x[3 + r][lane16] = __ldg(reinterpret_cast<const uint4*>(src));
        }
    }

    // Load conv weights w[0..3] and bias into registers while SMEM fills
    float w0[8], w1[8], w2[8], w3[8], bv[8];
    {
        const float4* wp0 = reinterpret_cast<const float4*>(W_t + 0 * 8192 + c_base);
        const float4* wp1 = reinterpret_cast<const float4*>(W_t + 1 * 8192 + c_base);
        const float4* wp2 = reinterpret_cast<const float4*>(W_t + 2 * 8192 + c_base);
        const float4* wp3 = reinterpret_cast<const float4*>(W_t + 3 * 8192 + c_base);
        float4 a0 = __ldg(wp0 + 0), b0 = __ldg(wp0 + 1);
        float4 a1 = __ldg(wp1 + 0), b1 = __ldg(wp1 + 1);
        float4 a2 = __ldg(wp2 + 0), b2 = __ldg(wp2 + 1);
        float4 a3 = __ldg(wp3 + 0), b3 = __ldg(wp3 + 1);
        w0[0]=a0.x; w0[1]=a0.y; w0[2]=a0.z; w0[3]=a0.w; w0[4]=b0.x; w0[5]=b0.y; w0[6]=b0.z; w0[7]=b0.w;
        w1[0]=a1.x; w1[1]=a1.y; w1[2]=a1.z; w1[3]=a1.w; w1[4]=b1.x; w1[5]=b1.y; w1[6]=b1.z; w1[7]=b1.w;
        w2[0]=a2.x; w2[1]=a2.y; w2[2]=a2.z; w2[3]=a2.w; w2[4]=b2.x; w2[5]=b2.y; w2[6]=b2.z; w2[7]=b2.w;
        w3[0]=a3.x; w3[1]=a3.y; w3[2]=a3.z; w3[3]=a3.w; w3[4]=b3.x; w3[5]=b3.y; w3[6]=b3.z; w3[7]=b3.w;
        if (bias != nullptr) {
            const float4* bp = reinterpret_cast<const float4*>(bias + c_base);
            float4 ba = __ldg(bp + 0), bb = __ldg(bp + 1);
            bv[0]=ba.x; bv[1]=ba.y; bv[2]=ba.z; bv[3]=ba.w; bv[4]=bb.x; bv[5]=bb.y; bv[6]=bb.z; bv[7]=bb.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) bv[i] = 0.0f;
        }
    }
    __syncthreads();

    // Destination base pointer + row stride
    const bool do_l2 = (h < 32);
    __nv_bfloat16* dst_base;
    int64_t dst_row_stride;
    int dst_head_off;
    if (h < 16) {
        dst_base = Q_out;
        dst_row_stride = 16 * 128;
        dst_head_off = h * 128 + lane16 * 8;
    } else if (h < 32) {
        dst_base = K_out;
        dst_row_stride = 16 * 128;
        dst_head_off = (h - 16) * 128 + lane16 * 8;
    } else {
        dst_base = V_out;
        dst_row_stride = 32 * 128;
        dst_head_off = (h - 32) * 128 + lane16 * 8;
    }

    // Compute 4 x 16 rows from SMEM!
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int r = step * 16 + hw;
        if (r < n_valid) {
            uint4 u0 = s_x[r + 0][lane16];
            uint4 u1 = s_x[r + 1][lane16];
            uint4 u2 = s_x[r + 2][lane16];
            uint4 u3 = s_x[r + 3][lane16];
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
            const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&u3);

            float out_f[8];
            float sum_sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(p0[i]);
                float2 f1 = __bfloat1622float2(p1[i]);
                float2 f2 = __bfloat1622float2(p2[i]);
                float2 f3 = __bfloat1622float2(p3[i]);
                float y0 = bv[2*i+0] + f0.x*w0[2*i+0] + f1.x*w1[2*i+0] + f2.x*w2[2*i+0] + f3.x*w3[2*i+0];
                float y1 = bv[2*i+1] + f0.y*w0[2*i+1] + f1.y*w1[2*i+1] + f2.y*w2[2*i+1] + f3.y*w3[2*i+1];
                // Round conv+silu to bf16 before L2-norm to match Triton/FLA precision!
                __nv_bfloat162 sb = __floats2bfloat162_rn(fast_silu(y0), fast_silu(y1));
                float2 sf = __bfloat1622float2(sb);
                out_f[2*i+0] = sf.x;
                out_f[2*i+1] = sf.y;
                if (do_l2) {
                    sum_sq = fmaf(sf.x, sf.x, fmaf(sf.y, sf.y, sum_sq));
                }
            }

            uint4 out_u4;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);
            if (do_l2) {
                sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, 8);
                sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, 4);
                sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, 2);
                sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, 1);
                float inv_norm = 1.0f / sqrtf(sum_sq + eps);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    op[i] = __floats2bfloat162_rn(out_f[2*i+0] * inv_norm, out_f[2*i+1] * inv_norm);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    op[i] = __floats2bfloat162_rn(out_f[2*i+0], out_f[2*i+1]);
                }
            }
            *reinterpret_cast<uint4*>(dst_base + (int64_t)(bos + t0 + r) * dst_row_stride + dst_head_off) = out_u4;
        }
    }
}

// Kernel 2: Race-free Conv State Update (touches ONLY 3 tokens per sequence -> ~2 us!).
// Grid: dim3(32, B, 1), Block: 256 threads (32 * 256 = 8192 channels, 1 thread per channel!)
__global__ void __launch_bounds__(256)
gdn_prefill_conv_state_update_kernel(
    const __nv_bfloat16* __restrict__ X,          // [T, 8192] with row stride stride_xm
    __nv_bfloat16* __restrict__ conv_state,       // [pool, 8192, 3]
    const int32_t* __restrict__ query_start_loc,  // [B + 1]
    const int32_t* __restrict__ cache_indices,    // [B]
    const uint8_t* __restrict__ has_init_state,   // [B]
    int64_t stride_xm,
    int64_t cs_s0, int64_t cs_s1, int64_t cs_s2
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    const int c_idx = __ldg(cache_indices + b);
    if (c_idx < 0) return;

    const int bos = __ldg(query_start_loc + b);
    const int eos = __ldg(query_start_loc + b + 1);
    const int seq_len = eos - bos;
    if (seq_len <= 0) return;

    __nv_bfloat16* cs_c = conv_state + (int64_t)c_idx * cs_s0 + (int64_t)c * cs_s1;
    const bool use_init = (has_init_state != nullptr) && (__ldg(has_init_state + b) != 0);

    // Read old state BEFORE writing (handles seq_len < 3 cleanly!)
    __nv_bfloat16 old0 = use_init ? cs_c[0 * cs_s2] : __float2bfloat16(0.0f);
    __nv_bfloat16 old1 = use_init ? cs_c[1 * cs_s2] : __float2bfloat16(0.0f);
    __nv_bfloat16 old2 = use_init ? cs_c[2 * cs_s2] : __float2bfloat16(0.0f);

    __nv_bfloat16 new_s[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int pos = seq_len - 3 + k;
        if (pos >= 0) {
            new_s[k] = __ldg(X + (int64_t)(bos + pos) * stride_xm + c);
        } else {
            int old_k = 3 + pos; // 0, 1, or 2
            new_s[k] = (old_k == 0) ? old0 : ((old_k == 1) ? old1 : old2);
        }
    }
    cs_c[0 * cs_s2] = new_s[0];
    cs_c[1 * cs_s2] = new_s[1];
    cs_c[2 * cs_s2] = new_s[2];
}

} // namespace

extern "C" void launch_gdn_prefill_conv_split_l2(
    void* X, void* W_t, void* bias, void* conv_state,
    void* query_start_loc, void* cache_indices, void* has_init_state,
    void* Q_out, void* K_out, void* V_out,
    int B, int max_seqlen,
    int64_t stride_xm,
    int64_t cs_s0, int64_t cs_s1, int64_t cs_s2,
    float eps, void* stream_ptr
) {
    if (B <= 0 || max_seqlen <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int max_t_tiles = (max_seqlen + 63) / 64;
    dim3 grid1(max_t_tiles, 64, B);
    gdn_prefill_conv_split_l2_kernel<<<grid1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X),
        reinterpret_cast<const float*>(W_t),
        reinterpret_cast<const float*>(bias),
        reinterpret_cast<const __nv_bfloat16*>(conv_state),
        reinterpret_cast<const int32_t*>(query_start_loc),
        reinterpret_cast<const int32_t*>(cache_indices),
        reinterpret_cast<const uint8_t*>(has_init_state),
        reinterpret_cast<__nv_bfloat16*>(Q_out),
        reinterpret_cast<__nv_bfloat16*>(K_out),
        reinterpret_cast<__nv_bfloat16*>(V_out),
        stride_xm, cs_s0, cs_s1, cs_s2, eps
    );
    dim3 grid2(32, B, 1);
    gdn_prefill_conv_state_update_kernel<<<grid2, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X),
        reinterpret_cast<__nv_bfloat16*>(conv_state),
        reinterpret_cast<const int32_t*>(query_start_loc),
        reinterpret_cast<const int32_t*>(cache_indices),
        reinterpret_cast<const uint8_t*>(has_init_state),
        stride_xm, cs_s0, cs_s1, cs_s2
    );
}
"""


def compile_module(context):
    lib, _ = context.compile_cuda_raw("gdn_prefill_conv_split_l2_ieee_v2", _CUDA_SRC)
    fn = lib.launch_gdn_prefill_conv_split_l2
    fn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_float, ctypes.c_void_p,
    ]
    fn.restype = None
    return fn
