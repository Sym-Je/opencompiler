"""GDN Linear Attention kernels: CAS-cached SM103a CUDA C++ Fused GDN Decode + RMSNormGated + PDL Triton fallbacks."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# EXACT CAS-cached source from bench_gdn_fused.py (0-spill verified, cos=0.999996, 1.154x isolated + early PDL + ld/st.cs)
_GDN_FUSED_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__device__ __forceinline__ float4 ld_global_cs_f4(const float4* ptr) {
    float4 ret;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(ret.x), "=f"(ret.y), "=f"(ret.z), "=f"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ void st_global_cs_f4(float4* ptr, float4 val) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

// 1 CTA per (b, hv), 512 threads = 16 warps.
// Each warp owns 8 rows of V (16 * 8 = 128 = V).
// Each lane owns 1 float4 along K (32 * 4 = 128 = K).
// Total state per thread = 8 float4 = 32 FP32 registers (0 spill!).
template <bool IS_SIGMOID>
__global__ void __launch_bounds__(512, 2) gdn_decode_fused_rmsnorm_pdl_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    const __nv_bfloat16* __restrict__ z_ptr,
    const __nv_bfloat16* __restrict__ norm_w_ptr,
    __nv_bfloat16* __restrict__ out_normed,
    float* __restrict__ h_ptr,
    const int32_t* __restrict__ ssm_state_indices,
    float scale,
    float eps,
    int64_t stride_qkv_tok,
    int64_t stride_a_tok,
    int64_t stride_b_tok,
    int64_t stride_z_tok,
    int64_t stride_state_tok,
    int64_t stride_indices_seq
) {
    constexpr int H = 16;
    constexpr int HV = 32;
    constexpr int K = 128;
    constexpr int V = 128;

    const int i_nh = blockIdx.x;
    const int i_n = i_nh / HV;
    const int i_hv = i_nh % HV;
    const int i_h = i_hv / (HV / H);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..15
    const int lane_id = tid & 31;   // 0..31

    const int64_t state_idx = (int64_t)ssm_state_indices[i_n * stride_indices_seq];
    __nv_bfloat16* out_head = out_normed + (int64_t)i_nh * V;

    if (state_idx < 0) {
#if __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.wait;");
        asm volatile("griddepcontrol.launch_dependents;");
#endif
        if (tid < V) {
            out_head[tid] = __float2bfloat16(0.0f);
        }
        return;
    }

    // PROLOGUE BEFORE gdc_wait: preload h (64 KB), a, b, A_log, dt_bias, z, norm_w!
    float4* h_head = reinterpret_cast<float4*>(
        h_ptr + state_idx * stride_state_tok + (int64_t)i_hv * V * K
    );
    const int row_base = warp_id * 8;
    float4 h_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        h_reg[r] = ld_global_cs_f4(h_head + (row_base + r) * 32 + lane_id);
    }

    float a_val = __bfloat162float(a_ptr[i_n * stride_a_tok + i_hv]);
    float b_val = __bfloat162float(b_ptr[i_n * stride_b_tok + i_hv]);
    float A_log_val = A_log_ptr[i_hv];
    float dt_bias_val = __bfloat162float(dt_bias_ptr[i_hv]);
    float x_sp = a_val + dt_bias_val;
    float softplus_x = (x_sp <= 20.0f) ? log1pf(expf(x_sp)) : x_sp;
    float decay = expf(-expf(A_log_val) * softplus_x);
    float beta_val = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-b_val))));

    // Preload norm_w and z into SMEM (or registers for tid < 128)
    __shared__ float s_nw_g[128];
    if (tid < 128) {
        float nw = __bfloat162float(norm_w_ptr[tid]);
        float zv = __bfloat162float(z_ptr[i_n * stride_z_tok + i_hv * V + tid]);
        float sig = 1.0f / (1.0f + expf(-zv));
        float g = IS_SIGMOID ? sig : (zv * sig);
        s_nw_g[tid] = nw * g;
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        h_reg[r].x *= decay;
        h_reg[r].y *= decay;
        h_reg[r].z *= decay;
        h_reg[r].w *= decay;
    }

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;");
#endif

    // Load q, k, v from Conv1D output into SMEM and L2-normalize q & k!
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_o[128];

    const __nv_bfloat16* p_mixed = mixed_qkv + i_n * stride_qkv_tok;
    if (tid < 128) {
        s_q[tid] = __bfloat162float(p_mixed[i_h * K + tid]);
    } else if (tid < 256) {
        int idx = tid - 128;
        s_k[idx] = __bfloat162float(p_mixed[H * K + i_h * K + idx]);
    } else if (tid < 384) {
        int idx = tid - 256;
        s_v[idx] = __bfloat162float(p_mixed[2 * H * K + i_hv * V + idx]);
    }
    __syncthreads();

    // Normalize q in warp 0 and k in warp 1 simultaneously!
    if (warp_id == 0) {
        float4 q4 = reinterpret_cast<float4*>(s_q)[lane_id];
        float sq = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
        float inv = rsqrtf(warp_reduce_sum(sq) + 1e-6f) * scale;
        q4.x *= inv; q4.y *= inv; q4.z *= inv; q4.w *= inv;
        reinterpret_cast<float4*>(s_q)[lane_id] = q4;
    } else if (warp_id == 1) {
        float4 k4 = reinterpret_cast<float4*>(s_k)[lane_id];
        float sq = k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w;
        float inv = rsqrtf(warp_reduce_sum(sq) + 1e-6f);
        k4.x *= inv; k4.y *= inv; k4.z *= inv; k4.w *= inv;
        reinterpret_cast<float4*>(s_k)[lane_id] = k4;
    }
    __syncthreads();

    const float4 q4 = reinterpret_cast<const float4*>(s_q)[lane_id];
    const float4 k4 = reinterpret_cast<const float4*>(s_k)[lane_id];

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float dot_k = h_reg[r].x * k4.x + h_reg[r].y * k4.y + h_reg[r].z * k4.z + h_reg[r].w * k4.w;
        dot_k = warp_reduce_sum(dot_k);
        float v_new = (s_v[row_base + r] - dot_k) * beta_val;
        h_reg[r].x = fmaf(v_new, k4.x, h_reg[r].x);
        h_reg[r].y = fmaf(v_new, k4.y, h_reg[r].y);
        h_reg[r].z = fmaf(v_new, k4.z, h_reg[r].z);
        h_reg[r].w = fmaf(v_new, k4.w, h_reg[r].w);
        float dot_q = h_reg[r].x * q4.x + h_reg[r].y * q4.y + h_reg[r].z * q4.z + h_reg[r].w * q4.w;
        dot_q = warp_reduce_sum(dot_q);
        if (lane_id == 0) {
            s_o[row_base + r] = dot_q;
        }
    }
    __syncthreads();

    // Fused RMSNormGated in warp 0 (128 floats -> 1 float4 per lane)!
    if (warp_id == 0) {
        float4 o4 = reinterpret_cast<const float4*>(s_o)[lane_id];
        float sq = o4.x * o4.x + o4.y * o4.y + o4.z * o4.z + o4.w * o4.w;
        float inv_rms = rsqrtf(warp_reduce_sum(sq) * (1.0f / 128.0f) + eps);
        float4 ng4 = reinterpret_cast<const float4*>(s_nw_g)[lane_id];
        __nv_bfloat162 y01 = __floats2bfloat162_rn(o4.x * inv_rms * ng4.x, o4.y * inv_rms * ng4.y);
        __nv_bfloat162 y23 = __floats2bfloat162_rn(o4.z * inv_rms * ng4.z, o4.w * inv_rms * ng4.w);
        uint2 packed;
        packed.x = *reinterpret_cast<uint32_t*>(&y01);
        packed.y = *reinterpret_cast<uint32_t*>(&y23);
        reinterpret_cast<uint2*>(out_head)[lane_id] = packed;
    }

    // Trigger out_proj immediately BEFORE writing back 64 KB h state!
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif

    // Streaming writeback of h (no L2 cache pollution!)
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        st_global_cs_f4(h_head + (row_base + r) * 32 + lane_id, h_reg[r]);
    }
}

void gdn_decode_fused_rmsnorm_cuda(
    torch::Tensor mixed_qkv,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor z_2d,
    torch::Tensor norm_w,
    torch::Tensor out_normed,
    torch::Tensor h_state,
    torch::Tensor ssm_state_indices,
    double scale,
    double eps,
    bool is_sigmoid
) {
    const int B = mixed_qkv.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(B * 32, 1, 1);
    cfg.blockDim = dim3(512, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    auto fn = is_sigmoid
        ? gdn_decode_fused_rmsnorm_pdl_kernel<true>
        : gdn_decode_fused_rmsnorm_pdl_kernel<false>;

    cudaLaunchKernelEx(
        &cfg,
        fn,
        reinterpret_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
        A_log.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(dt_bias.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(z_2d.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out_normed.data_ptr()),
        h_state.data_ptr<float>(),
        ssm_state_indices.data_ptr<int32_t>(),
        static_cast<float>(scale),
        static_cast<float>(eps),
        mixed_qkv.stride(0),
        a.stride(0),
        b.stride(0),
        z_2d.stride(0),
        h_state.stride(0),
        ssm_state_indices.stride(0)
    );
}
"""

_GDN_FUSED_CPP_DECL = """
void gdn_decode_fused_rmsnorm_cuda(
    torch::Tensor mixed_qkv, torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor z_2d,
    torch::Tensor norm_w, torch::Tensor out_normed, torch::Tensor h_state,
    torch::Tensor ssm_state_indices, double scale, double eps, bool is_sigmoid
);
"""


def compile_gdn_fused_module(context):
    mod, _meta = context.compile_cuda(
        "gdn_decode_fused_rmsnorm_sm103_v1",
        _GDN_FUSED_CUDA_SRC,
        cpp_decl=_GDN_FUSED_CPP_DECL,
        functions=["gdn_decode_fused_rmsnorm_cuda"],
    )
    return mod


@triton.jit
def fast_qkv_conv1d_pdl_kernel(
    mixed_qkv_out,
    mixed_qkvz_in,
    conv_state,
    conv_weight,
    conv_state_indices,
    stride_qkvz_batch,
    stride_state_batch,
    stride_state_dim,
    stride_state_pos,
    stride_weight_dim,
    stride_weight_width,
    stride_state_indices,
    QKV_DIM: tl.constexpr,
    NUM_STATE_SLOTS: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    batch_idx = tl.program_id(0).to(tl.int64)
    dim_idx = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    qkv_mask = dim_idx < QKV_DIM

    state_slot = tl.load(conv_state_indices + batch_idx * stride_state_indices).to(tl.int64)
    valid_slot = (
        (state_slot != PAD_SLOT_ID) & (state_slot >= 0) & (state_slot < NUM_STATE_SLOTS)
    )
    state_base = conv_state + state_slot * stride_state_batch + dim_idx * stride_state_dim
    w_base = conv_weight + dim_idx * stride_weight_dim

    s0 = tl.load(state_base + 0 * stride_state_pos, mask=qkv_mask & valid_slot, other=0.0)
    s1 = tl.load(state_base + 1 * stride_state_pos, mask=qkv_mask & valid_slot, other=0.0)
    s2 = tl.load(state_base + 2 * stride_state_pos, mask=qkv_mask & valid_slot, other=0.0)

    w0 = tl.load(w_base + 0 * stride_weight_width, mask=qkv_mask, other=0.0)
    w1 = tl.load(w_base + 1 * stride_weight_width, mask=qkv_mask, other=0.0)
    w2 = tl.load(w_base + 2 * stride_weight_width, mask=qkv_mask, other=0.0)
    w3 = tl.load(w_base + 3 * stride_weight_width, mask=qkv_mask, other=0.0)

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc += s0 * w0
    acc += s1 * w1
    acc += s2 * w2

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    x = tl.load(
        mixed_qkvz_in + batch_idx * stride_qkvz_batch + dim_idx,
        mask=qkv_mask,
        other=0.0,
    )
    acc += x * w3
    conv_out = acc / (1.0 + tl.exp(-acc))
    conv_out = tl.where(valid_slot, conv_out, x)

    tl.store(mixed_qkv_out + batch_idx * QKV_DIM + dim_idx, conv_out, mask=qkv_mask)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    tl.store(state_base + 0 * stride_state_pos, s1, mask=qkv_mask & valid_slot)
    tl.store(state_base + 1 * stride_state_pos, s2, mask=qkv_mask & valid_slot)
    tl.store(state_base + 2 * stride_state_pos, x, mask=qkv_mask & valid_slot)


@triton.jit
def gdn_decode_high_occ_pdl_kernel(
    mixed_qkv,
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    out_ptr,
    h_ptr,
    ssm_state_indices,
    scale,
    stride_qkv_tok,
    stride_a_tok,
    stride_b_tok,
    stride_state_tok,
    stride_indices_seq,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    i_v = tl.program_id(0).to(tl.int64)
    i_nh = tl.program_id(1).to(tl.int64)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)

    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
    p_o = out_ptr + (i_n * HV + i_hv) * V + o_v

    if state_idx < 0:
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(p_o, tl.zeros([BV], dtype=tl.bfloat16))
        return

    p_h = h_ptr + state_idx * stride_state_tok + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(p_h).to(tl.float32)

    a_val = tl.load(a_ptr + i_n * stride_a_tok + i_hv).to(tl.float32)
    b_val = tl.load(b_ptr + i_n * stride_b_tok + i_hv).to(tl.float32)
    A_log_val = tl.load(A_log_ptr + i_hv).to(tl.float32)
    dt_bias_val = tl.load(dt_bias_ptr + i_hv).to(tl.float32)
    x_sp = a_val + dt_bias_val
    softplus_x = tl.where(x_sp <= 20.0, tl.log(1.0 + tl.exp(x_sp)), x_sp)
    decay = tl.exp(-tl.exp(A_log_val) * softplus_x)
    beta_val = tl.sigmoid(b_val).to(b_ptr.dtype.element_ty).to(tl.float32)

    b_h *= decay

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    p_mixed = mixed_qkv + i_n * stride_qkv_tok
    b_q = tl.load(p_mixed + i_h * K + o_k).to(tl.float32)
    b_k = tl.load(p_mixed + (H * K) + i_h * K + o_k).to(tl.float32)
    b_v = tl.load(p_mixed + (2 * H * K) + i_hv * V + o_v).to(tl.float32)

    b_q = (b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)) * scale
    b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)

    b_v -= tl.sum(b_h * b_k[None, :], axis=1)
    b_v *= beta_val
    b_h += b_v[:, None] * b_k[None, :]
    b_o = tl.sum(b_h * b_q[None, :], axis=1)
    tl.store(p_o, b_o.to(tl.bfloat16))

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    tl.store(p_h, b_h.to(h_ptr.dtype.element_ty))


@triton.jit
def gdn_rmsnorm_gated_pdl_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    y_ptr,
    eps,
    stride_z_tok,
    HV: tl.constexpr,
    V: tl.constexpr,
    IS_SIGMOID: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    i_nh = tl.program_id(0).to(tl.int64)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    offs = tl.arange(0, V)

    w = tl.load(w_ptr + offs).to(tl.float32)
    z = tl.load(z_ptr + i_n * stride_z_tok + i_hv * V + offs).to(tl.float32)
    g = tl.sigmoid(z) if IS_SIGMOID else (z * tl.sigmoid(z))

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    x_off = i_nh * V + offs
    x = tl.load(x_ptr + x_off).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / V) + eps)
    y = (x * inv_rms * w * g).to(tl.bfloat16)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + x_off, y)


@triton.jit
def fast_silu_and_mul_pdl_kernel(
    in_ptr,
    out_ptr,
    stride_im,
    stride_om,
    D: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, D)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    base = in_ptr + m * stride_im
    g = tl.load(base + offs).to(tl.float32)
    u = tl.load(base + D + offs).to(tl.float32)
    y = (g * tl.sigmoid(g) * u).to(tl.bfloat16)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_ptr + m * stride_om + offs, y)


@triton.jit
def fast_sigmoid_mul_pdl_kernel(
    output_ptr,
    attn_output_ptr,
    gate_ptr,
    gate_stride_row,
    gate_stride_head,
    hidden_dim: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid_row = tl.program_id(0).to(tl.int64)
    pid_block = tl.program_id(1)
    offsets = pid_block * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offsets < hidden_dim
    head = offsets // HEAD_DIM
    d = offsets - head * HEAD_DIM

    gate_off = pid_row * gate_stride_row + head * gate_stride_head + d
    g = tl.load(gate_ptr + gate_off, mask=mask, other=0.0).to(tl.float32)
    sg = tl.sigmoid(g)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    attn_off = pid_row * hidden_dim + offsets
    attn = tl.load(attn_output_ptr + attn_off, mask=mask, other=0.0).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(output_ptr + attn_off, (attn * sg).to(output_ptr.dtype.element_ty), mask=mask)
