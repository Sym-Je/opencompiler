"""Candidate 06: High-Occupancy PDL GDN Pipeline + PDL Shared-Expert SiluMul & Attn SigmoidMul + GB300 hc_mix w_down split_k=4!

Building on c03 (1.1870x slow) + cand05 profile insights:
1. GDN Zero-Copy PDL Conv1D (_fast_qkv_conv1d_pdl_kernel): proven 0.346ms (-22% vs 0.442ms).
2. GDN High-Occupancy Zero-Spill PDL Recurrence (_gdn_decode_high_occ_pdl_kernel):
   - Fixes cand05's 1-CTA/head latency bottleneck (1.975ms) by using grid=(8, B*HV) = 2048 CTAs
     with BV=16, num_warps=2 (32 floats/thread, zero reg spill, full 6.3TB/s HBM saturation)
     + Blackwell PDL (preloads state & a/b/A_log/dt_bias before gdc_wait, signals gdc_launch_dependents).
3. GDN PDL RMSNormGated (_gdn_rmsnorm_gated_pdl_kernel):
   - Consumes zero-copy z_2d directly from fused in_proj output + PDL chains from GDN decode
     into out_proj WarpSplitK (eliminating all sync bubbles across 30 linear attention layers!).
4. PDL Shared-Expert SiluAndMul (_fast_silu_and_mul_pdl_kernel):
   - Chains shared_expert.gate_up_proj -> silu_and_mul -> shared_expert.down_proj on alt_stream.
5. PDL Full-Attention Output Gate (_fast_sigmoid_mul_pdl_kernel):
   - Chains fmhaSm100fKernel -> fused_sigmoid_mul -> o_proj WarpSplitK -> hc_combine_apply_norm
     across all 10 full attention layers!
6. hc_mix_splitk w_down GB300 tactic: split_k=4, ab_stages=11 (from unquant.py GB300 table)
   + w_up mma_m=64, split_k=1, ab_stages=2 (128 CTAs).
7. trtllm_bf16_moe enable_pdl=True + 4-in-1 PDL FFN tail fusion.
"""

from __future__ import annotations

import inspect
import types
from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.elementwise import elementwise as elementwise_mod
from sglang.kernels.ops.gemm import hc_mix_splitk as hc_mix_splitk_mod
from sglang.srt.layers.attention.linear import gdn_backend as gdn_backend_mod
from sglang.srt.layers.attention.linear.kernels import gdn_triton as gdn_triton_mod
from sglang.srt.layers.hyperconnection import GatedResidual, GroupedGemmaRMSNorm
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers.quantization import unquant as unquant_mod
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.models.qwen2_moe import Qwen2MoeMLP, Qwen2MoeSparseMoeBlock
from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
from sglang.srt.models.qwen4_exp import Qwen4ExpLayerExtensionMixin

_USE_PDL = is_arch_support_pdl()
_GATE_SPLIT_K = 8
_GATE_OVERLAP_MAX_M = 64
_MEGA_FFN_MAX_M = 64


# ---------------------------------------------------------------------------
# 1. HC Gate + Shared Gate + PDL HC Combine/Norm + 4-in-1 FFN Tail Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _hc_gate_splitk_kernel(
    normed_ptr,
    weight_ptr,
    partials_ptr,
    stride_nm,
    K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    sk = tl.program_id(1).to(tl.int64)
    k_offs = sk * BLOCK_K + tl.arange(0, BLOCK_K)
    x = tl.load(normed_ptr + m * stride_nm + k_offs).to(tl.float32)

    w0 = tl.load(weight_ptr + 0 * K + k_offs).to(tl.float32)
    w1 = tl.load(weight_ptr + 1 * K + k_offs).to(tl.float32)
    w2 = tl.load(weight_ptr + 2 * K + k_offs).to(tl.float32)
    w3 = tl.load(weight_ptr + 3 * K + k_offs).to(tl.float32)

    p0 = tl.sum(x * w0, axis=0)
    p1 = tl.sum(x * w1, axis=0)
    p2 = tl.sum(x * w2, axis=0)
    p3 = tl.sum(x * w3, axis=0)

    base = (m * SPLIT_K + sk) * 4
    tl.store(partials_ptr + base + 0, p0)
    tl.store(partials_ptr + base + 1, p1)
    tl.store(partials_ptr + base + 2, p2)
    tl.store(partials_ptr + base + 3, p3)


@triton.jit
def _shared_gate_only_kernel(
    hidden_ptr,
    weight_ptr,
    out_ptr,
    stride_hm,
    H: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, H)
    h = tl.load(hidden_ptr + m * stride_hm + offs).to(tl.float32)
    w = tl.load(weight_ptr + offs).to(tl.float32)
    g = tl.sigmoid(tl.sum(h * w, axis=0))
    tl.store(out_ptr + m, g)


@triton.jit
def _hc_combine_apply_norm_kernel(
    block_ptr,
    residual_ptr,
    gate_ptr,
    norm_weight_ptr,
    combined_ptr,
    normed_ptr,
    eps,
    stride_bm,
    stride_rm,
    stride_cm,
    stride_om,
    HC: tl.constexpr,
    H: tl.constexpr,
    FROM_PARTIALS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_NORM: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, H)

    r_off = m * stride_rm + c * H + offs
    r = tl.load(residual_ptr + r_off).to(tl.float32)
    if HAS_NORM:
        w = tl.load(norm_weight_ptr + c * H + offs).to(tl.float32)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    if FROM_PARTIALS:
        sk_offs = tl.arange(0, SPLIT_K)
        p = tl.load(gate_ptr + (m * SPLIT_K + sk_offs) * HC + c)
        dot = tl.sum(p, axis=0)
        a = 2.0 * tl.sigmoid(dot * (1.0 / HC))
    else:
        dot = tl.load(gate_ptr + m * HC + c).to(tl.float32)
        a = 2.0 * tl.sigmoid(dot * (1.0 / HC))

    b = tl.load(block_ptr + m * stride_bm + offs).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    comb_bf16 = (r + a * b).to(tl.bfloat16)
    tl.store(combined_ptr + m * stride_cm + c * H + offs, comb_bf16)

    if HAS_NORM:
        comb_f32 = comb_bf16.to(tl.float32)
        var = tl.sum(comb_f32 * comb_f32, axis=0) * (1.0 / H)
        inv_rms = tl.rsqrt(var + eps)
        norm_bf16 = (comb_f32 * inv_rms * (1.0 + w)).to(tl.bfloat16)
        tl.store(normed_ptr + m * stride_om + c * H + offs, norm_bf16)


@triton.jit
def _moe_finalize_shared_hc_combine_norm_kernel(
    gemm2_out_ptr,
    perm_idx_ptr,
    expert_w_ptr,
    shared_out_ptr,
    shared_gate_ptr,
    residual_ptr,
    hc_gate_ptr,
    norm_weight_ptr,
    combined_ptr,
    normed_ptr,
    eps,
    stride_g2,
    stride_pm,
    stride_ewm,
    stride_sm,
    stride_rm,
    stride_cm,
    stride_om,
    TOP_K: tl.constexpr,
    HC: tl.constexpr,
    H: tl.constexpr,
    FROM_PARTIALS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_NORM: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, H)

    r = tl.load(residual_ptr + m * stride_rm + c * H + offs).to(tl.float32)
    if HAS_NORM:
        nw = tl.load(norm_weight_ptr + c * H + offs).to(tl.float32)
    s = tl.load(shared_out_ptr + m * stride_sm + offs).to(tl.float32)
    sg = tl.load(shared_gate_ptr + m).to(tl.float32)

    if FROM_PARTIALS:
        sk_offs = tl.arange(0, SPLIT_K)
        p = tl.load(hc_gate_ptr + (m * SPLIT_K + sk_offs) * HC + c)
        a = 2.0 * tl.sigmoid(tl.sum(p, axis=0) * (1.0 / HC))
    else:
        dot = tl.load(hc_gate_ptr + m * HC + c).to(tl.float32)
        a = 2.0 * tl.sigmoid(dot * (1.0 / HC))

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    routed = tl.zeros((H,), dtype=tl.float32)
    pm_base = m * stride_pm
    ew_base = m * stride_ewm
    for k in tl.static_range(TOP_K):
        pidx = tl.load(perm_idx_ptr + pm_base + k)
        ew = tl.load(expert_w_ptr + ew_base + k).to(tl.float32)
        valid = pidx >= 0
        safe_idx = tl.where(valid, pidx, 0).to(tl.int64)
        g2 = tl.load(
            gemm2_out_ptr + safe_idx * stride_g2 + offs,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        routed += ew * g2

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    routed_bf16 = routed.to(tl.bfloat16).to(tl.float32)
    blk_bf16 = (routed_bf16 + sg * s).to(tl.bfloat16)
    comb_bf16 = (r + a * blk_bf16.to(tl.float32)).to(tl.bfloat16)
    tl.store(combined_ptr + m * stride_cm + c * H + offs, comb_bf16)

    if HAS_NORM:
        comb_f32 = comb_bf16.to(tl.float32)
        var = tl.sum(comb_f32 * comb_f32, axis=0) * (1.0 / H)
        inv_rms = tl.rsqrt(var + eps)
        norm_bf16 = (comb_f32 * inv_rms * (1.0 + nw)).to(tl.bfloat16)
        tl.store(normed_ptr + m * stride_om + c * H + offs, norm_bf16)


# ---------------------------------------------------------------------------
# 2. GDN Zero-Copy PDL Conv1D + High-Occupancy PDL Recurrence + PDL RMSNormGated
# ---------------------------------------------------------------------------


@triton.jit
def _fast_qkv_conv1d_pdl_kernel(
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
def _gdn_decode_high_occ_pdl_kernel(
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
    """High-occupancy PDL GDN decode: grid=(V//BV, B*HV), BV=16, num_warps=2 (32 floats/thread)."""
    i_v = tl.program_id(0).to(tl.int64)
    i_nh = tl.program_id(1).to(tl.int64)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)

    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)

    # Prologue BEFORE gdc_wait: load h0 (64KB/head!), a, b, A_log, dt_bias during Conv1D epilogue!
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

    # Signal RMSNormGated immediately after writing o, while state writeback overlaps!
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    tl.store(p_h, b_h.to(h_ptr.dtype.element_ty))


@triton.jit
def _gdn_rmsnorm_gated_pdl_kernel(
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
    """PDL RMSNormGated consuming zero-copy z_2d: 1 CTA per (batch, v_head)."""
    i_nh = tl.program_id(0).to(tl.int64)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    offs = tl.arange(0, V)

    # Preload w and z BEFORE gdc_wait (both already ready!)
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


# ---------------------------------------------------------------------------
# 3. PDL Shared-Expert SiluAndMul + PDL Full-Attention SigmoidMul
# ---------------------------------------------------------------------------


@triton.jit
def _fast_silu_and_mul_pdl_kernel(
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
def _fast_sigmoid_mul_pdl_kernel(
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

    # Gate comes from qkv_proj (already ready before FMHA finishes!) -> preload before gdc_wait!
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


# ---------------------------------------------------------------------------
# 4. Launch Helpers
# ---------------------------------------------------------------------------


def _compute_gate_partials(normed: torch.Tensor, inject_weight: torch.Tensor) -> torch.Tensor:
    m = normed.shape[0]
    partials = torch.empty((m, _GATE_SPLIT_K, 4), dtype=torch.float32, device=normed.device)
    _hc_gate_splitk_kernel[(m, _GATE_SPLIT_K)](
        normed,
        inject_weight,
        partials,
        normed.stride(0),
        K=8192,
        SPLIT_K=_GATE_SPLIT_K,
        BLOCK_K=8192 // _GATE_SPLIT_K,
        num_warps=8,
    )
    return partials


def _compute_shared_gate_only(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    m = hidden.shape[0]
    out = torch.empty((m,), dtype=torch.float32, device=hidden.device)
    _shared_gate_only_kernel[(m,)](
        hidden,
        weight.reshape(-1),
        out,
        hidden.stride(0),
        H=2048,
        num_warps=8,
    )
    return out


def _launch_combine_apply(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    gate_or_partials: torch.Tensor,
    from_partials: bool,
    next_norm: Optional[GroupedGemmaRMSNorm],
):
    m = residual.shape[0]
    combined = torch.empty_like(residual)
    has_norm = next_norm is not None
    if has_norm:
        normed = torch.empty_like(residual)
        norm_w = next_norm.weight
        eps = float(next_norm.variance_epsilon)
    else:
        normed = combined
        norm_w = residual
        eps = 1e-6

    pdl_kwargs = {"launch_pdl": True} if _USE_PDL else {}
    _hc_combine_apply_norm_kernel[(m, 4)](
        block_output,
        residual,
        gate_or_partials,
        norm_w,
        combined,
        normed,
        eps,
        block_output.stride(0),
        residual.stride(0),
        combined.stride(0),
        normed.stride(0),
        HC=4,
        H=2048,
        FROM_PARTIALS=from_partials,
        SPLIT_K=_GATE_SPLIT_K,
        HAS_NORM=has_norm,
        USE_PDL=_USE_PDL,
        num_warps=8,
        **pdl_kwargs,
    )
    return combined, (normed if has_norm else None)


def _launch_moe_finalize_shared_hc_combine_norm(
    gemm2_out: torch.Tensor,
    perm_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    shared_output: torch.Tensor,
    shared_gate: torch.Tensor,
    residual: torch.Tensor,
    hc_gate_or_partials: torch.Tensor,
    from_partials: bool,
    next_norm: Optional[GroupedGemmaRMSNorm],
):
    m = residual.shape[0]
    g2 = gemm2_out.view(-1, gemm2_out.shape[-1])
    pi = perm_idx.view(-1, 8)[:m]
    ew = expert_weights.view(-1, 8)[:m]
    combined = torch.empty_like(residual)
    has_norm = next_norm is not None
    if has_norm:
        normed = torch.empty_like(residual)
        norm_w = next_norm.weight
        eps = float(next_norm.variance_epsilon)
    else:
        normed = combined
        norm_w = residual
        eps = 1e-6

    pdl_kwargs = {"launch_pdl": True} if _USE_PDL else {}
    _moe_finalize_shared_hc_combine_norm_kernel[(m, 4)](
        g2,
        pi,
        ew,
        shared_output,
        shared_gate,
        residual,
        hc_gate_or_partials,
        norm_w,
        combined,
        normed,
        eps,
        g2.stride(0),
        pi.stride(0),
        ew.stride(0),
        shared_output.stride(0),
        residual.stride(0),
        combined.stride(0),
        normed.stride(0),
        TOP_K=8,
        HC=4,
        H=2048,
        FROM_PARTIALS=from_partials,
        SPLIT_K=_GATE_SPLIT_K,
        HAS_NORM=has_norm,
        USE_PDL=_USE_PDL,
        num_warps=8,
        **pdl_kwargs,
    )
    return combined, (normed if has_norm else None)


# ---------------------------------------------------------------------------
# 5. Dense BF16 GEMM Tactics + trtllm_bf16_moe PDL + Warmup
# ---------------------------------------------------------------------------


def _build_new_gemm_tactics():
    warp_tactics = {}
    splitk_tactics = {}

    for m in (1, 2, 4, 8, 12, 16, 24, 32):
        tok = 8 if m <= 8 else (16 if m <= 16 else 32)
        stages_w32 = 5 if tok == 8 else (4 if tok == 16 else 3)
        stages_w16 = 8 if tok == 8 else (8 if tok == 16 else 5)
        mma_n = 8 if m <= 8 else (16 if m <= 16 else 32)

        warp_tactics[(m, 12352, 2048)] = (32, tok, 256, stages_w32, 2)
        warp_tactics[(m, 9216, 2048)] = (32, tok, 256, stages_w32, 2)
        warp_tactics[(m, 1024, 2048)] = (16, tok, 256, stages_w16, 2)
        warp_tactics[(m, 2048, 512)] = (16, tok, 128, 4, 1 if tok == 8 else 2)
        warp_tactics[(m, 2048, 2048)] = (16, tok, 256, stages_w16, 2)

        splitk_tactics[(m, 256, 2048)] = (64, mma_n, 4, 10 if m <= 16 else 8)
        splitk_tactics[(m, 640, 2048)] = (64, mma_n, 4, 10 if m <= 16 else 8)

    return warp_tactics, splitk_tactics


def _precompile_and_filter_tactics(warp_cand, splitk_cand, device: torch.device):
    valid_warp = {}
    valid_splitk = {}
    if not unquant_mod._enable_bf16_splitk_gemm:
        return valid_warp, valid_splitk

    for (m, n, k), cfg in warp_cand.items():
        try:
            x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
            w = torch.zeros((n, k), dtype=torch.bfloat16, device=device)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            unquant_mod._run_warp_splitk_dense(
                x, w.T, out, True, unquant_mod._warp_splitk_tactic(*cfg), None
            )
            valid_warp[(m, n, k)] = cfg
        except Exception:
            pass

    for (m, n, k), cfg in splitk_cand.items():
        try:
            x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
            w = torch.zeros((n, k), dtype=torch.bfloat16, device=device)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            unquant_mod._run_splitk_dense(
                x, w.T, None, out, True, unquant_mod._splitk_tactic(*cfg)
            )
            valid_splitk[(m, n, k)] = cfg
        except Exception:
            pass

    torch.cuda.synchronize(device)
    return valid_warp, valid_splitk


def _patch_trtllm_bf16_pdl(context) -> None:
    try:
        import flashinfer.fused_moe as fi_moe
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            trtllm_moe_enable_pdl,
        )
    except Exception:
        return
    orig_fn = getattr(fi_moe, "trtllm_bf16_moe", None)
    if orig_fn is None:
        return
    sig = inspect.signature(orig_fn)
    if "enable_pdl" not in sig.parameters:
        return

    def wrapped_trtllm_bf16_moe(*args, **kwargs):
        if "enable_pdl" not in kwargs or kwargs["enable_pdl"] is None:
            hs = kwargs.get("hidden_states")
            if hs is not None:
                kwargs["enable_pdl"] = trtllm_moe_enable_pdl(hs.shape[0])
        return orig_fn(*args, **kwargs)

    context.replace_at_commit(fi_moe, "trtllm_bf16_moe", wrapped_trtllm_bf16_moe)


def _warmup_kernels(device: torch.device) -> None:
    pdl_kwargs = {"launch_pdl": True} if _USE_PDL else {}
    x = torch.zeros((2, 8192), dtype=torch.bfloat16, device=device)
    b = torch.zeros((2, 2048), dtype=torch.bfloat16, device=device)
    w = torch.zeros((4, 8192), dtype=torch.bfloat16, device=device)
    nw = torch.zeros((8192,), dtype=torch.bfloat16, device=device)
    sgw = torch.zeros((1, 2048), dtype=torch.bfloat16, device=device)
    partials = _compute_gate_partials(x, w)
    sg = _compute_shared_gate_only(b, sgw)
    logits = torch.zeros((2, 4), dtype=torch.bfloat16, device=device)
    dummy_norm = types.SimpleNamespace(weight=nw, variance_epsilon=1e-6)
    _launch_combine_apply(b, x, partials, True, dummy_norm)
    _launch_combine_apply(b, x, partials, True, None)
    _launch_combine_apply(b, x, logits, False, dummy_norm)
    _launch_combine_apply(b, x, logits, False, None)

    g2 = torch.zeros((16, 2048), dtype=torch.bfloat16, device=device)
    pi = torch.zeros((2, 8), dtype=torch.int32, device=device)
    for ew_dtype in (torch.bfloat16, torch.float32):
        ew = torch.zeros((2, 8), dtype=ew_dtype, device=device)
        _launch_moe_finalize_shared_hc_combine_norm(
            g2, pi, ew, b, sg, x, partials, True, dummy_norm
        )
        _launch_moe_finalize_shared_hc_combine_norm(
            g2, pi, ew, b, sg, x, partials, True, None
        )

    # Warmup GDN kernels
    qkvz = torch.zeros((2, 12288), dtype=torch.bfloat16, device=device)
    qkv_out = torch.empty((2, 8192), dtype=torch.bfloat16, device=device)
    cstate = torch.zeros((4, 8192, 3), dtype=torch.bfloat16, device=device)
    cw = torch.zeros((8192, 4), dtype=torch.bfloat16, device=device)
    cidx = torch.zeros((2,), dtype=torch.int32, device=device)
    _fast_qkv_conv1d_pdl_kernel[(2, triton.cdiv(8192, 256))](
        qkv_out,
        qkvz,
        cstate,
        cw,
        cidx,
        qkvz.stride(0),
        cstate.stride(0),
        cstate.stride(1),
        cstate.stride(2),
        cw.stride(0),
        cw.stride(1),
        cidx.stride(0),
        QKV_DIM=8192,
        NUM_STATE_SLOTS=4,
        PAD_SLOT_ID=-1,
        BLOCK_SIZE=256,
        USE_PDL=_USE_PDL,
        num_warps=4,
        **pdl_kwargs,
    )

    ba = torch.zeros((2, 64), dtype=torch.bfloat16, device=device)
    alog = torch.zeros((32,), dtype=torch.float32, device=device)
    dt_b = torch.zeros((32,), dtype=torch.bfloat16, device=device)
    gnw = torch.ones((128,), dtype=torch.bfloat16, device=device)
    gout = torch.empty((2, 1, 32, 128), dtype=torch.bfloat16, device=device)
    gout2 = torch.empty((2, 32, 128), dtype=torch.bfloat16, device=device)
    hstate = torch.zeros((4, 32, 128, 128), dtype=torch.float32, device=device)
    z_slice = qkvz[:, 8192:]
    b_slice = ba[:, :32]
    a_slice = ba[:, 32:]
    _gdn_decode_high_occ_pdl_kernel[(8, 2 * 32)](
        qkv_out,
        a_slice,
        b_slice,
        alog,
        dt_b,
        gout,
        hstate,
        cidx,
        128.0**-0.5,
        qkv_out.stride(0),
        a_slice.stride(0),
        b_slice.stride(0),
        hstate.stride(0),
        cidx.stride(0),
        H=16,
        HV=32,
        K=128,
        V=128,
        BV=16,
        USE_PDL=_USE_PDL,
        num_warps=2,
        **pdl_kwargs,
    )
    for is_sig in (True, False):
        _gdn_rmsnorm_gated_pdl_kernel[(2 * 32,)](
            gout,
            z_slice,
            gnw,
            gout2,
            1e-6,
            z_slice.stride(0),
            HV=32,
            V=128,
            IS_SIGMOID=is_sig,
            USE_PDL=_USE_PDL,
            num_warps=4,
            **pdl_kwargs,
        )

    # Warmup PDL silu_and_mul and sigmoid_mul
    gu = torch.zeros((2, 1024), dtype=torch.bfloat16, device=device)
    sm_out = torch.empty((2, 512), dtype=torch.bfloat16, device=device)
    _fast_silu_and_mul_pdl_kernel[(2,)](
        gu, sm_out, gu.stride(0), sm_out.stride(0), D=512, USE_PDL=_USE_PDL, num_warps=4, **pdl_kwargs
    )
    ao = torch.zeros((2, 4096), dtype=torch.bfloat16, device=device)
    ag = torch.zeros((2, 16, 256), dtype=torch.bfloat16, device=device)
    for bh in (1024, 2048):
        _fast_sigmoid_mul_pdl_kernel[(2, triton.cdiv(4096, bh))](
            ao, ao, ag, ag.stride(0), ag.stride(1),
            hidden_dim=4096, HEAD_DIM=256, BLOCK_H=bh, USE_PDL=_USE_PDL, num_warps=4, **pdl_kwargs,
        )
    torch.cuda.synchronize(device)


# ---------------------------------------------------------------------------
# 6. CandidateRunner
# ---------------------------------------------------------------------------


class CandidateRunner:
    def __init__(self, context):
        self.context = context
        self.baseline_forward = context.baseline_forward
        device = torch.device("cuda", torch.cuda.current_device())
        self.gate_stream = torch.cuda.Stream(device=device)

        _warmup_kernels(device)

        # 1. Patch BF16 dense GEMM tactics
        warp_cand, splitk_cand = _build_new_gemm_tactics()
        valid_warp, valid_splitk = _precompile_and_filter_tactics(
            warp_cand, splitk_cand, device
        )
        if valid_warp:
            merged_warp = dict(unquant_mod._BF16_WARP_SPLITK_TUNED_TACTICS)
            merged_warp.update(valid_warp)
            context.replace_at_commit(
                unquant_mod, "_BF16_WARP_SPLITK_TUNED_TACTICS", merged_warp
            )
        if valid_splitk:
            merged_splitk = dict(unquant_mod._BF16_SPLITK_TUNED_TACTICS)
            merged_splitk.update(valid_splitk)
            context.replace_at_commit(
                unquant_mod, "_BF16_SPLITK_TUNED_TACTICS", merged_splitk
            )

        # 2. Tune hc_mix_splitk tactics (w_down: GB300 split_k=4/ab_stages=11; w_up: mma_m=64)
        from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
            SplitKTactic,
            default_tactic,
            run_splitk_dense_gate,
            run_splitk_dense_silu,
            validate_tactic,
        )

        local_hc_tactic_cache = {}

        def tuned_hc_get_tactic(m: int, n: int, k: int):
            key = (m, n, k)
            tactic = local_hc_tactic_cache.get(key)
            if tactic is None:
                if n == 8192 and k == 256 and m <= 16:
                    cand = SplitKTactic(
                        mma_m=64, mma_n=8 if m <= 8 else 16, split_k=1, ab_stages=2
                    )
                    try:
                        validate_tactic(cand, m, n, k)
                        tactic = cand
                    except ValueError:
                        tactic = default_tactic(m, n, k)
                elif n == 256 and k == 8192 and m <= 16:
                    cand = SplitKTactic(
                        mma_m=64,
                        mma_n=8 if m <= 8 else 16,
                        split_k=4,
                        ab_stages=11 if m <= 8 else 10,
                    )
                    try:
                        validate_tactic(cand, m, n, k)
                        tactic = cand
                    except ValueError:
                        tactic = default_tactic(m, n, k)
                else:
                    tactic = default_tactic(m, n, k)
                local_hc_tactic_cache[key] = tactic
            return tactic

        for m in (1, 2, 4, 8, 16):
            try:
                t1 = tuned_hc_get_tactic(m, 256, 8192)
                t2 = tuned_hc_get_tactic(m, 8192, 256)
                x = torch.zeros((m, 8192), dtype=torch.bfloat16, device=device)
                wd = torch.zeros((256, 8192), dtype=torch.bfloat16, device=device)
                wu = torch.zeros((8192, 256), dtype=torch.bfloat16, device=device)
                tbuf = torch.zeros((m, 256), dtype=torch.bfloat16, device=device)
                out = torch.empty((m, 2048), dtype=torch.bfloat16, device=device)
                run_splitk_dense_silu(x, wd.T, tbuf, True, t1, 0.25)
                run_splitk_dense_gate(tbuf, wu.T, x, out, True, t2, 0.25, 4)
            except Exception:
                pass
        torch.cuda.synchronize(device)
        context.replace_at_commit(hc_mix_splitk_mod, "_get_tactic", tuned_hc_get_tactic)

        # 3. Enable PDL on trtllm_bf16_moe
        _patch_trtllm_bf16_pdl(context)

        # 4. Patch GDN Linear Attention (Zero-Copy PDL Conv1D + High-Occ PDL Recurrence + PDL RMSNormGated)
        gdn_z_slot = [None]  # holds z_2d view for zero-copy PDL RMSNormGated

        orig_conv1d_fn = gdn_backend_mod.fused_qkvzba_causal_conv1d_update_contiguous

        def fast_conv1d_fn(
            mixed_qkvz: torch.Tensor,
            mixed_ba: torch.Tensor,
            conv_state: torch.Tensor,
            conv_weight: torch.Tensor,
            conv_bias: torch.Tensor | None,
            conv_state_indices: torch.Tensor,
            *,
            qkv_dim: int,
            v_dim: int,
            num_v_heads: int,
            head_v_dim: int,
            activation: str | None,
            pad_slot_id: int = -1,
        ):
            if (
                conv_bias is None
                and qkv_dim == 8192
                and v_dim == 4096
                and num_v_heads == 32
                and head_v_dim == 128
                and conv_weight.shape[-1] == 4
                and activation in ("silu", "swish")
                and mixed_qkvz.dtype == torch.bfloat16
                and conv_state.dtype == torch.bfloat16
                and conv_weight.dtype == torch.bfloat16
                and mixed_qkvz.stride(-1) == 1
                and mixed_ba.stride(-1) == 1
                and conv_weight.stride(-1) == 1
            ):
                batch = mixed_qkvz.shape[0]
                mixed_qkv = torch.empty(
                    (batch, qkv_dim), dtype=mixed_qkvz.dtype, device=mixed_qkvz.device
                )
                pdl_kwargs = {"launch_pdl": True} if _USE_PDL else {}
                _fast_qkv_conv1d_pdl_kernel[(batch, triton.cdiv(qkv_dim, 256))](
                    mixed_qkv,
                    mixed_qkvz,
                    conv_state,
                    conv_weight,
                    conv_state_indices,
                    mixed_qkvz.stride(0),
                    conv_state.stride(0),
                    conv_state.stride(1),
                    conv_state.stride(2),
                    conv_weight.stride(0),
                    conv_weight.stride(1),
                    conv_state_indices.stride(0),
                    QKV_DIM=8192,
                    NUM_STATE_SLOTS=conv_state.shape[0],
                    PAD_SLOT_ID=pad_slot_id,
                    BLOCK_SIZE=256,
                    USE_PDL=_USE_PDL,
                    num_warps=4,
                    **pdl_kwargs,
                )
                z_2d = mixed_qkvz[:, qkv_dim : qkv_dim + v_dim]
                b_view = mixed_ba[:, :num_v_heads]
                a_view = mixed_ba[:, num_v_heads : 2 * num_v_heads]
                gdn_z_slot[0] = z_2d
                return mixed_qkv, z_2d.view(batch, num_v_heads, head_v_dim), b_view, a_view

            return orig_conv1d_fn(
                mixed_qkvz,
                mixed_ba,
                conv_state,
                conv_weight,
                conv_bias,
                conv_state_indices,
                qkv_dim=qkv_dim,
                v_dim=v_dim,
                num_v_heads=num_v_heads,
                head_v_dim=head_v_dim,
                activation=activation,
                pad_slot_id=pad_slot_id,
            )

        context.replace_at_commit(
            gdn_backend_mod,
            "fused_qkvzba_causal_conv1d_update_contiguous",
            fast_conv1d_fn,
        )

        orig_packed_decode = gdn_triton_mod.fused_recurrent_gated_delta_rule_packed_decode

        def fast_packed_decode(
            mixed_qkv: torch.Tensor,
            a: torch.Tensor,
            b: torch.Tensor,
            A_log: torch.Tensor,
            dt_bias: torch.Tensor,
            scale: float,
            initial_state: torch.Tensor,
            out: torch.Tensor,
            ssm_state_indices: torch.Tensor,
            use_qk_l2norm_in_kernel: bool = False,
        ):
            if (
                use_qk_l2norm_in_kernel
                and mixed_qkv.dtype == torch.bfloat16
                and initial_state.dtype == torch.float32
                and out.dtype == torch.bfloat16
                and initial_state.shape[-3:] == (32, 128, 128)
                and mixed_qkv.shape[1] == 8192
                and initial_state.stride(-1) == 1
                and out.is_contiguous()
            ):
                B = mixed_qkv.shape[0]
                pdl_kwargs = {"launch_pdl": True} if _USE_PDL else {}
                _gdn_decode_high_occ_pdl_kernel[(8, B * 32)](
                    mixed_qkv,
                    a,
                    b,
                    A_log,
                    dt_bias,
                    out,
                    initial_state,
                    ssm_state_indices,
                    scale,
                    mixed_qkv.stride(0),
                    a.stride(0),
                    b.stride(0),
                    initial_state.stride(0),
                    ssm_state_indices.stride(0),
                    H=16,
                    HV=32,
                    K=128,
                    V=128,
                    BV=16,
                    USE_PDL=_USE_PDL,
                    num_warps=2,
                    **pdl_kwargs,
                )
                return out, initial_state

            return orig_packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                initial_state=initial_state,
                out=out,
                ssm_state_indices=ssm_state_indices,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )

        context.replace_at_commit(
            gdn_triton_mod,
            "fused_recurrent_gated_delta_rule_packed_decode",
            fast_packed_decode,
        )

        orig_gdn_forward = Qwen3_5GatedDeltaNet.forward

        def patched_gdn_forward(self_gdn, hidden_states: torch.Tensor, forward_batch):
            if (
                forward_batch.forward_mode.is_decode()
                and self_gdn.attn_tp_size == 1
                and self_gdn.num_k_heads == 16
                and self_gdn.num_v_heads == 32
                and self_gdn.head_k_dim == 128
                and self_gdn.head_v_dim == 128
                and self_gdn.norm.norm_before_gate
                and self_gdn.norm.group_size is None
                and self_gdn.norm.bias is None
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and not torch.compiler.is_compiling()
            ):
                projected_states_qkvz, projected_states_ba = (
                    self_gdn._forward_input_proj(hidden_states)
                )
                gdn_z_slot[0] = None
                try:
                    attn_result = self_gdn.attn(
                        forward_batch,
                        mixed_qkv=(projected_states_qkvz, projected_states_ba),
                        a=projected_states_ba,
                        b=projected_states_ba,
                    )
                    z_2d = gdn_z_slot[0]
                finally:
                    gdn_z_slot[0] = None

                core_attn_out, z = attn_result
                b_sz = hidden_states.shape[0]
                if z_2d is not None and core_attn_out.dtype == torch.bfloat16:
                    # core_attn_out is [1, B, 32, 128] (contiguous after squeeze(0))
                    core_flat = core_attn_out.squeeze(0).contiguous()
                    out_normed = torch.empty((b_sz, 4096), dtype=torch.bfloat16, device=core_flat.device)
                    is_sig = getattr(self_gdn.norm, "activation", "silu") == "sigmoid"
                    pdl_kwargs = {"launch_pdl": True} if _USE_PDL else {}
                    _gdn_rmsnorm_gated_pdl_kernel[(b_sz * 32,)](
                        core_flat,
                        z_2d,
                        self_gdn.norm.weight,
                        out_normed,
                        float(self_gdn.norm.eps),
                        z_2d.stride(0),
                        HV=32,
                        V=128,
                        IS_SIGMOID=is_sig,
                        USE_PDL=_USE_PDL,
                        num_warps=4,
                        **pdl_kwargs,
                    )
                    output, _ = self_gdn.out_proj(out_normed)
                    return output

                # Fallback
                z_shape_og = z.shape
                core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
                z_flat = z.reshape(-1, z.shape[-1])
                if core_attn_out.shape != z_flat.shape:
                    pad = z_flat.new_zeros(z_flat.shape)
                    pad[: core_attn_out.shape[0], :] = core_attn_out
                    core_attn_out = pad
                core_attn_out = self_gdn.norm(core_attn_out, z_flat)
                core_attn_out = core_attn_out.reshape(z_shape_og)
                core_attn_out = core_attn_out.reshape(
                    *core_attn_out.shape[:-2],
                    core_attn_out.shape[-2] * core_attn_out.shape[-1],
                )
                output, _ = self_gdn.out_proj(core_attn_out)
                return output

            return orig_gdn_forward(self_gdn, hidden_states, forward_batch)

        context.replace_at_commit(Qwen3_5GatedDeltaNet, "forward", patched_gdn_forward)

        # 5. Patch Shared-Expert SiluAndMul (PDL) & Full-Attn fused_sigmoid_mul (PDL)
        orig_mlp_fwd = Qwen2MoeMLP.forward

        def patched_mlp_fwd(self_mlp, x: torch.Tensor):
            if (
                x.is_cuda
                and x.dtype == torch.bfloat16
                and x.ndim == 2
                and 0 < x.shape[0] <= 64
                and not self_mlp._enable_silu_fp4_quant_fusion
                and not torch.compiler.is_compiling()
            ):
                gate_up, _ = self_mlp.gate_up_proj(x)
                if gate_up.ndim == 2 and gate_up.shape[1] == 1024 and gate_up.is_contiguous():
                    act = torch.empty((gate_up.shape[0], 512), dtype=torch.bfloat16, device=gate_up.device)
                    pdl_kwargs = {"launch_pdl": True} if _USE_PDL else {}
                    _fast_silu_and_mul_pdl_kernel[(gate_up.shape[0],)](
                        gate_up,
                        act,
                        gate_up.stride(0),
                        act.stride(0),
                        D=512,
                        USE_PDL=_USE_PDL,
                        num_warps=4,
                        **pdl_kwargs,
                    )
                    out, _ = self_mlp.down_proj(act)
                    return out
                out, _ = self_mlp.down_proj(self_mlp.act_fn(gate_up))
                return out
            return orig_mlp_fwd(self_mlp, x)

        context.replace_at_commit(Qwen2MoeMLP, "forward", patched_mlp_fwd)

        orig_fused_sigmoid_mul = elementwise_mod.fused_sigmoid_mul

        def patched_fused_sigmoid_mul(
            attn_output: torch.Tensor,
            gate: torch.Tensor,
            inplace: bool = False,
            quant: bool = False,
        ) -> torch.Tensor:
            if (
                not quant
                and attn_output.is_cuda
                and attn_output.dtype == torch.bfloat16
                and gate.dtype == torch.bfloat16
                and gate.ndim == 3
                and attn_output.ndim == 2
                and attn_output.is_contiguous()
                and gate.shape[1] * gate.shape[2] == attn_output.shape[1]
                and attn_output.shape[1] == 4096
                and gate.shape[2] == 256
                and attn_output.shape[0] > 0
            ):
                out = attn_output if inplace else torch.empty_like(attn_output)
                num_tokens = attn_output.shape[0]
                bh = 1024 if num_tokens < 1024 else 2048
                pdl_kwargs = {"launch_pdl": True} if _USE_PDL else {}
                _fast_sigmoid_mul_pdl_kernel[(num_tokens, triton.cdiv(4096, bh))](
                    out,
                    attn_output,
                    gate,
                    gate.stride(0),
                    gate.stride(1),
                    hidden_dim=4096,
                    HEAD_DIM=256,
                    BLOCK_H=bh,
                    USE_PDL=_USE_PDL,
                    num_warps=4,
                    **pdl_kwargs,
                )
                return out
            return orig_fused_sigmoid_mul(attn_output, gate, inplace=inplace, quant=quant)

        context.replace_at_commit(
            elementwise_mod, "fused_sigmoid_mul", patched_fused_sigmoid_mul
        )
        import sglang.srt.models.qwen4_exp as qwen4_exp_mod
        context.replace_at_commit(
            qwen4_exp_mod, "fused_sigmoid_mul", patched_fused_sigmoid_mul
        )

        # 6. Sideband slot for FFN deferred-finalize -> HC combine+norm handoff (from c03)
        pending_deferred = [None]
        gate_stream = self.gate_stream

        orig_mix = GatedResidual.mix
        orig_combine = GatedResidual.combine
        orig_combine_and_normalize = GatedResidual.combine_and_normalize

        def _can_use_fast_hc(mod: GatedResidual, t: torch.Tensor) -> bool:
            return (
                mod.hc_count == 4
                and mod.hidden_size == 2048
                and mod.config.hc_per_branch_norm
                and t.is_cuda
                and t.dtype == torch.bfloat16
                and t.ndim == 2
                and t.shape[0] > 0
                and t.is_contiguous()
            )

        def patched_mix(self_hc, hyper_input, normalized_input=None):
            mixed_input, residuals = orig_mix(
                self_hc, hyper_input, normalized_input=normalized_input
            )
            hyper_in, hyper_normed, partials = residuals
            if (
                partials is None
                and hasattr(self_hc, "block_inject_weight")
                and _can_use_fast_hc(self_hc, hyper_normed)
                and hyper_normed.shape[0] <= _GATE_OVERLAP_MAX_M
                and not torch.compiler.is_compiling()
                and not is_in_breakable_cuda_graph()
            ):
                current = torch.cuda.current_stream()
                gate_stream.wait_stream(current)
                with torch.cuda.stream(gate_stream):
                    partials = _compute_gate_partials(
                        hyper_normed, self_hc.block_inject_weight.weight
                    )
                hyper_normed.record_stream(gate_stream)
                return mixed_input, (hyper_in, hyper_normed, partials)
            return mixed_input, residuals

        def _run_fast_combine(self_hc, block_output, residuals, next_norm):
            hyper_input, hyper_input_normed, partials = residuals
            use_norm = (
                next_norm is not None
                and next_norm.group_size == 2048
                and next_norm.weight.dtype == torch.bfloat16
                and next_norm.weight.is_contiguous()
            )
            norm_arg = next_norm if use_norm else None

            deferred_bundle = pending_deferred[0]
            if deferred_bundle is not None:
                pending_deferred[0] = None
                deferred, shared_gate = deferred_bundle
                if partials is not None:
                    current = torch.cuda.current_stream()
                    current.wait_stream(gate_stream)
                    partials.record_stream(current)
                    hc_gate = partials
                    from_partials = True
                else:
                    hc_gate = _compute_gate_partials(
                        hyper_input_normed, self_hc.block_inject_weight.weight
                    )
                    from_partials = True
                return _launch_moe_finalize_shared_hc_combine_norm(
                    deferred.gemm2_out,
                    deferred.expanded_idx_to_permuted_idx,
                    deferred.expert_weights,
                    block_output.contiguous(),
                    shared_gate,
                    hyper_input,
                    hc_gate,
                    from_partials,
                    norm_arg,
                )

            if partials is not None:
                current = torch.cuda.current_stream()
                current.wait_stream(gate_stream)
                partials.record_stream(current)
                return _launch_combine_apply(
                    block_output.contiguous(),
                    hyper_input,
                    partials,
                    True,
                    norm_arg,
                )

            m = hyper_input.shape[0]
            if m <= _GATE_OVERLAP_MAX_M:
                p = _compute_gate_partials(
                    hyper_input_normed, self_hc.block_inject_weight.weight
                )
                return _launch_combine_apply(
                    block_output.contiguous(),
                    hyper_input,
                    p,
                    True,
                    norm_arg,
                )
            else:
                logits = F.linear(
                    hyper_input_normed, self_hc.block_inject_weight.weight
                )
                return _launch_combine_apply(
                    block_output.contiguous(),
                    hyper_input,
                    logits,
                    False,
                    norm_arg,
                )

        def patched_combine_and_normalize(self_hc, block_output, residuals, next_norm):
            hyper_input, hyper_input_normed, partials = residuals
            if (
                _can_use_fast_hc(self_hc, hyper_input)
                and block_output.is_cuda
                and block_output.dtype == torch.bfloat16
                and block_output.ndim == 2
                and self_hc.block_inject_weight.weight.dtype == torch.bfloat16
                and not torch.compiler.is_compiling()
            ):
                return _run_fast_combine(self_hc, block_output, residuals, next_norm)
            pending_deferred[0] = None
            return orig_combine_and_normalize(
                self_hc, block_output, residuals, next_norm
            )

        def patched_combine(self_hc, block_output, residuals):
            hyper_input, hyper_input_normed, partials = residuals
            if (
                _can_use_fast_hc(self_hc, hyper_input)
                and block_output.is_cuda
                and block_output.dtype == torch.bfloat16
                and block_output.ndim == 2
                and self_hc.block_inject_weight.weight.dtype == torch.bfloat16
                and not torch.compiler.is_compiling()
            ):
                combined, _ = _run_fast_combine(self_hc, block_output, residuals, None)
                return combined
            pending_deferred[0] = None
            return orig_combine(self_hc, block_output, residuals)

        context.replace_at_commit(GatedResidual, "mix", patched_mix)
        context.replace_at_commit(GatedResidual, "combine", patched_combine)
        context.replace_at_commit(
            GatedResidual, "combine_and_normalize", patched_combine_and_normalize
        )

        # 7. Patch _run_ffn_stage for deferred finalize + overlapped shared expert
        orig_run_ffn_stage = Qwen4ExpLayerExtensionMixin._run_ffn_stage

        def patched_run_ffn_stage(self_layer, hidden_states, forward_batch):
            mlp = self_layer.mlp
            if (
                isinstance(mlp, Qwen2MoeSparseMoeBlock)
                and mlp.tp_size == 1
                and mlp.shared_expert is not None
                and mlp.shared_expert_gate is not None
                and not mlp.enable_shared_expert_fusion
                and mlp.experts.top_k == 8
                and mlp.experts.runner_backend is not None
                and mlp.experts.runner_backend.is_flashinfer_trtllm()
                and not torch.compiler.is_compiling()
                and not is_in_breakable_cuda_graph()
                and not get_attn_tp_context().input_scattered
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and 0 < hidden_states.shape[0] <= _MEGA_FFN_MAX_M
            ):
                hs = self_layer.ffn_boundary.prepare(hidden_states, forward_batch)
                if (
                    hs.is_cuda
                    and hs.dtype == torch.bfloat16
                    and hs.ndim == 2
                    and 0 < hs.shape[0] <= _MEGA_FFN_MAX_M
                    and hs.shape[1] == 2048
                ):
                    router_logits, _ = mlp.gate(hs)
                    topk_output = mlp.topk(hs, router_logits)
                    if mlp.alt_stream is not None and get_is_capture_mode():
                        current = torch.cuda.current_stream()
                        mlp.alt_stream.wait_stream(current)
                        with torch.cuda.stream(mlp.alt_stream):
                            shared_gate = _compute_shared_gate_only(
                                hs, mlp.shared_expert_gate.weight
                            )
                            shared_output = mlp._forward_shared_experts(
                                hs, apply_gate=False
                            )
                        hs.record_stream(mlp.alt_stream)
                        deferred = mlp.experts.forward_deferred_finalize(hs, topk_output)
                        current.wait_stream(mlp.alt_stream)
                        shared_gate.record_stream(current)
                        shared_output.record_stream(current)
                    else:
                        shared_gate = _compute_shared_gate_only(
                            hs, mlp.shared_expert_gate.weight
                        )
                        shared_output = mlp._forward_shared_experts(hs, apply_gate=False)
                        deferred = mlp.experts.forward_deferred_finalize(hs, topk_output)

                    pending_deferred[0] = (deferred, shared_gate)
                    try:
                        return self_layer.ffn_boundary.complete_now(
                            shared_output, forward_batch, already_reduced=True
                        )
                    finally:
                        pending_deferred[0] = None

                with self_layer.ffn_boundary.exit(forward_batch) as ffn_exit:
                    out = mlp(
                        hs, forward_batch, defer_finalize=ffn_exit.defer_moe_finalize
                    )
                return ffn_exit.finish(out)

            return orig_run_ffn_stage(self_layer, hidden_states, forward_batch)

        context.replace_at_commit(
            Qwen4ExpLayerExtensionMixin, "_run_ffn_stage", patched_run_ffn_stage
        )

        orig_dual = Qwen2MoeSparseMoeBlock.forward_normal_dual_stream

        def patched_dual(
            self_moe,
            hidden_states: torch.Tensor,
            use_fused_gate: bool = False,
            defer_finalize: bool = False,
        ):
            if defer_finalize:
                return orig_dual(
                    self_moe,
                    hidden_states,
                    use_fused_gate=use_fused_gate,
                    defer_finalize=True,
                )
            current = torch.cuda.current_stream()
            self_moe.alt_stream.wait_stream(current)
            need_clone = getattr(self_moe.experts, "inplace", True)
            shared_in = hidden_states.clone() if need_clone else hidden_states
            shared_output = (
                self_moe._forward_shared_experts(shared_in, apply_gate=not use_fused_gate)
                if self_moe.shared_expert is not None
                else None
            )
            with torch.cuda.stream(self_moe.alt_stream):
                router_output = self_moe._forward_router_experts(hidden_states)
            current.wait_stream(self_moe.alt_stream)
            return router_output, shared_output

        context.replace_at_commit(
            Qwen2MoeSparseMoeBlock, "forward_normal_dual_stream", patched_dual
        )

    def forward(self, *args, **kwargs):
        return self.baseline_forward(*args, **kwargs)


def build(context):
    return CandidateRunner(context)
