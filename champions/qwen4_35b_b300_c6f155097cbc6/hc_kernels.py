"""HC gate/combine/norm + 4-in-1 FFN tail Triton PDL kernels."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.srt.layers.hyperconnection import GroupedGemmaRMSNorm

_USE_PDL = is_arch_support_pdl()
_GATE_SPLIT_K = 8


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
    PRE_ACTIVATED: tl.constexpr,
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

    if PRE_ACTIVATED:
        a = tl.load(gate_ptr + m * HC + c).to(tl.float32)
    elif FROM_PARTIALS:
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
    PRE_ACTIVATED: tl.constexpr,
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

    if PRE_ACTIVATED:
        a = tl.load(hc_gate_ptr + m * HC + c).to(tl.float32)
    elif FROM_PARTIALS:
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


def compute_gate_partials(normed: torch.Tensor, inject_weight: torch.Tensor) -> torch.Tensor:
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


def compute_shared_gate_only(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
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


def launch_combine_apply(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    gate_or_partials: torch.Tensor,
    from_partials: bool,
    next_norm: Optional[GroupedGemmaRMSNorm],
    pre_activated: bool = False,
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
        PRE_ACTIVATED=pre_activated,
        SPLIT_K=_GATE_SPLIT_K,
        HAS_NORM=has_norm,
        USE_PDL=_USE_PDL,
        num_warps=8,
        **pdl_kwargs,
    )
    return combined, (normed if has_norm else None)


def launch_moe_finalize_shared_hc_combine_norm(
    gemm2_out: torch.Tensor,
    perm_idx: torch.Tensor,
    expert_weights: torch.Tensor,
    shared_output: torch.Tensor,
    shared_gate: torch.Tensor,
    residual: torch.Tensor,
    hc_gate_or_partials: torch.Tensor,
    from_partials: bool,
    next_norm: Optional[GroupedGemmaRMSNorm],
    pre_activated: bool = False,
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
        PRE_ACTIVATED=pre_activated,
        SPLIT_K=_GATE_SPLIT_K,
        HAS_NORM=has_norm,
        USE_PDL=_USE_PDL,
        num_warps=8,
        **pdl_kwargs,
    )
    return combined, (normed if has_norm else None)
