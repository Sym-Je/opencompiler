"""Parallelism Cost Model (TKCC §4.3 & Appendix D) with pre-registered blind validation.

Models per-layer forward time T_pass = sum_L [max(T_c^L, D^L / BW_HBM) + T_comm^L]
with:
- Separate KV cache capacity (C_memory) vs decode read bytes (D^L)
- MoE expert imbalance straggler modeling via Zipf/empirical routing probabilities pi_e:
  E[max_j A_j] (compute straggler) and E[max_j Z_j] (active-expert weight read straggler)
- 4-level spec customizability (theoretical / own_micro / vendor_tool / vendor_library)
- Pre-registered SHA-256 frozen prediction manifest + blind held-out compare() scorer
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from ..engine.artifacts import atomic_json


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    source_level: str  # theoretical | own_micro | vendor_tool | vendor_library
    hbm_capacity_gb: float
    hbm_bw_gb_s: float
    bf16_tflops: float
    fp8_tflops: float
    nvlink_bw_gb_s: float
    collective_alpha_us: float  # per-call fixed latency (critical: Fig 4b!)
    graph_floor_us: float = 100.0
    domain_chips: int = 8


# B300 SXM6 AC (SM103) — HBM capacity verified by Stage 0 probe (267.69 GiB)
B300_THEORETICAL_SPEC = HardwareSpec(
    name="NVIDIA-B300-SXM6-AC",
    source_level="theoretical",
    hbm_capacity_gb=267.69,
    hbm_bw_gb_s=8000.0,
    bf16_tflops=2250.0,
    fp8_tflops=4500.0,
    nvlink_bw_gb_s=900.0,
    collective_alpha_us=18.0,
    graph_floor_us=90.0,
    domain_chips=8,
)

# B300 SXM6 AC calibrated directly from Stage 2a real SM103 microbenchmarks (2026-12-20)
B300_MEASURED_SPEC = HardwareSpec(
    name="NVIDIA-B300-SXM6-AC",
    source_level="own_micro",
    hbm_capacity_gb=267.69,
    hbm_bw_gb_s=6318.2,
    bf16_tflops=1451.0,
    fp8_tflops=2902.0,
    nvlink_bw_gb_s=900.0,
    collective_alpha_us=18.0,
    graph_floor_us=47.42,
    domain_chips=8,
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    num_layers: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    num_experts: int
    topk: int
    moe_intermediate_size: int
    weight_bytes_per_param: float = 2.0  # BF16=2.0, FP8=1.0, FP4=0.5
    kv_bytes_per_elem: float = 2.0
    non_moe_weight_gb: float = 8.0
    routed_moe_weight_gb: float = 105.0


QWEN4_35B_A3B_SPEC = ModelSpec(
    name="Qwen4-35B-A3B",
    num_layers=40,
    hidden_size=2048,
    num_heads=16,
    num_kv_heads=2,
    head_dim=128,
    num_experts=256,
    topk=8,
    moe_intermediate_size=512,
    weight_bytes_per_param=2.0,
    kv_bytes_per_elem=2.0,
    non_moe_weight_gb=6.6,
    routed_moe_weight_gb=107.0,
)


@dataclass(frozen=True)
class ParallelismConfig:
    chips: int
    tp_attn: int
    tp_moe: int
    ep_moe: int
    dp: int = 1

    @property
    def label(self) -> str:
        return f"N{self.chips}_TPa{self.tp_attn}_TPm{self.tp_moe}_EP{self.ep_moe}_DP{self.dp}"


def zipf_expert_probs(num_experts: int, topk: int, zipf_alpha: float = 0.0) -> list[float]:
    """Compute per-expert selection probability pi_e such that sum_e pi_e = topk."""
    if zipf_alpha <= 0.0:
        p = min(1.0, topk / num_experts)
        return [p] * num_experts
    raw = [1.0 / ((i + 1) ** zipf_alpha) for i in range(num_experts)]
    # Binary search scale c so sum(min(1, c * raw_i)) = topk
    lo, hi = 0.0, float(topk) * num_experts
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s = sum(min(1.0, mid * r) for r in raw)
        if s < topk:
            lo = mid
        else:
            hi = mid
    c = 0.5 * (lo + hi)
    return [min(1.0, c * r) for r in raw]


def expected_max_straggler_ep(
    batch_tokens: int,
    num_experts: int,
    topk: int,
    ep_size: int,
    *,
    zipf_alpha: float = 0.6,
) -> tuple[float, float]:
    """Approximate E[max_j A_j] (token-expert pairs on slowest rank) and E[max_j Z_j] (touched experts).

    Follows TKCC Appendix D.2:
    - Under EP=1 (or MoE-TP), no imbalance exists.
    - Under EP>1, ranks carry contiguous/strided shards; slowest rank governs layer wall time.
    """
    if ep_size <= 1:
        probs = zipf_expert_probs(num_experts, topk, zipf_alpha)
        exp_touched = sum(1.0 - (1.0 - p) ** batch_tokens for p in probs)
        return float(batch_tokens * topk), exp_touched

    probs = zipf_expert_probs(num_experts, topk, zipf_alpha)
    e_per_rank = num_experts // ep_size
    rank_means_a: list[float] = []
    rank_vars_a: list[float] = []
    rank_means_z: list[float] = []
    rank_vars_z: list[float] = []
    total_pairs = batch_tokens * topk

    # Round-robin shard assignment (standard balanced placement)
    for r in range(ep_size):
        shard = probs[r::ep_size][:e_per_rank]
        fj = sum(shard) / max(1e-9, topk)
        mean_a = total_pairs * fj
        var_a = total_pairs * fj * max(0.0, 1.0 - fj)
        rank_means_a.append(mean_a)
        rank_vars_a.append(var_a)

        r_probs = [1.0 - (1.0 - p) ** batch_tokens for p in shard]
        rank_means_z.append(sum(r_probs))
        rank_vars_z.append(sum(rp * (1.0 - rp) for rp in r_probs))

    # Gumbel/normal order-statistic approximation for max over `ep_size` independent ranks
    z_factor = math.sqrt(2.0 * math.log(max(2, ep_size))) if ep_size > 1 else 0.0
    max_a = max(m + z_factor * math.sqrt(v) for m, v in zip(rank_means_a, rank_vars_a))
    max_z = min(float(e_per_rank), max(m + z_factor * math.sqrt(v) for m, v in zip(rank_means_z, rank_vars_z)))
    return max_a, max_z


def admissible_configs(model: ModelSpec, max_chips: int = 4) -> list[ParallelismConfig]:
    """Enumerate admissible parallelism configurations up to `max_chips` (e.g. 2 or 4 B300s)."""
    configs: list[ParallelismConfig] = []
    chip_counts = [c for c in (1, 2, 4, 8) if c <= max_chips]
    for n in chip_counts:
        for tp_attn in [t for t in (1, 2, 4, 8) if t <= n and model.num_heads % t == 0 and n % t == 0]:
            dp = n // tp_attn
            # Option 1: Pure MoE-TP (EP=1, TP_moe=n)
            if model.moe_intermediate_size % n == 0:
                configs.append(ParallelismConfig(chips=n, tp_attn=tp_attn, tp_moe=n, ep_moe=1, dp=dp))
            # Option 2: Hybrid/Pure EP (EP * TP_moe = n)
            for ep in [e for e in (2, 4, 8) if e <= n and n % e == 0 and model.num_experts % e == 0]:
                tp_moe = n // ep
                if model.moe_intermediate_size % tp_moe == 0:
                    configs.append(ParallelismConfig(chips=n, tp_attn=tp_attn, tp_moe=tp_moe, ep_moe=ep, dp=dp))
    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[ParallelismConfig] = []
    for c in configs:
        if c.label not in seen:
            seen.add(c.label)
            uniq.append(c)
    return uniq


def estimate_decode_step_ms(
    hw: HardwareSpec,
    model: ModelSpec,
    cfg: ParallelismConfig,
    batch_size: int,
    context_len: int,
    *,
    zipf_alpha: float = 0.6,
    util_compute: float = 0.55,
    util_hbm: float = 0.75,
) -> dict[str, Any]:
    """Estimate single decode forward-pass latency (ms) and HBM concurrency limit."""
    eff_flops = (hw.bf16_tflops if model.weight_bytes_per_param >= 2.0 else hw.fp8_tflops) * 1e12 * util_compute
    eff_bw = hw.hbm_bw_gb_s * 1e9 * util_hbm
    eff_nvlink = hw.nvlink_bw_gb_s * 1e9

    local_bs = max(1, math.ceil(batch_size / cfg.dp))
    # Per-layer weights
    dense_bytes_per_layer = (model.non_moe_weight_gb * 1e9) / model.num_layers / cfg.tp_attn
    expert_bytes_each = (model.routed_moe_weight_gb * 1e9) / model.num_layers / model.num_experts / cfg.tp_moe

    # Attention KV cache read per decode step (GQA)
    kv_heads_per_chip = max(1, model.num_kv_heads // cfg.tp_attn)
    kv_read_bytes_per_layer = local_bs * context_len * 2 * kv_heads_per_chip * model.head_dim * model.kv_bytes_per_elem
    attn_flops_per_layer = (
        4.0 * local_bs * context_len * (model.num_heads / cfg.tp_attn) * model.head_dim
        + 2.0 * local_bs * (4.0 * model.hidden_size * model.hidden_size / cfg.tp_attn)
    )

    # MoE compute & memory with straggler modeling
    max_a, max_z = expected_max_straggler_ep(
        batch_size, model.num_experts, model.topk, cfg.ep_moe, zipf_alpha=zipf_alpha
    )
    # 3 matmuls per SwiGLU expert (gate, up, down)
    flops_per_pair = 6.0 * model.hidden_size * (model.moe_intermediate_size / cfg.tp_moe)
    moe_flops_per_layer = max_a * flops_per_pair
    moe_read_bytes_per_layer = max_z * expert_bytes_each

    t_compute_layer = (attn_flops_per_layer + moe_flops_per_layer) / eff_flops
    t_mem_layer = (dense_bytes_per_layer + kv_read_bytes_per_layer + moe_read_bytes_per_layer) / eff_bw

    # Collectives per layer (Attention AllReduce + MoE AllReduce or AllToAll dispatch+combine)
    act_bytes = local_bs * model.hidden_size * 2.0
    t_comm_layer = 0.0
    if cfg.tp_attn > 1:
        phi = 2.0 * (cfg.tp_attn - 1) / cfg.tp_attn
        t_comm_layer += hw.collective_alpha_us * 1e-6 + (act_bytes * phi) / eff_nvlink
    if cfg.ep_moe > 1:
        # AllToAll dispatch + combine
        a2a_bytes = (batch_size / cfg.chips) * model.topk * model.hidden_size * 2.0 * (cfg.ep_moe - 1) / cfg.ep_moe
        t_comm_layer += 2.0 * (hw.collective_alpha_us * 1e-6 + a2a_bytes / eff_nvlink)
    elif cfg.tp_moe > 1:
        phi = 2.0 * (cfg.tp_moe - 1) / cfg.tp_moe
        t_comm_layer += hw.collective_alpha_us * 1e-6 + (act_bytes * phi) / eff_nvlink

    t_pass_s = hw.graph_floor_us * 1e-6 + model.num_layers * (max(t_compute_layer, t_mem_layer) + t_comm_layer)

    # HBM capacity check
    weights_gb_per_chip = (
        model.non_moe_weight_gb / cfg.tp_attn + model.routed_moe_weight_gb / (cfg.ep_moe * cfg.tp_moe)
    )
    free_kv_gb = max(0.0, hw.hbm_capacity_gb * 0.85 - weights_gb_per_chip)
    kv_gb_per_req = (
        model.num_layers * context_len * 2 * kv_heads_per_chip * model.head_dim * model.kv_bytes_per_elem / 1e9
    )
    c_memory = int(free_kv_gb / max(1e-9, kv_gb_per_req)) * cfg.dp

    return {
        "config": cfg.label,
        "chips": cfg.chips,
        "batch_size": batch_size,
        "context_len": context_len,
        "predicted_step_ms": round(t_pass_s * 1000.0, 4),
        "predicted_user_tps": round(1.0 / t_pass_s, 2),
        "predicted_total_tps_per_chip": round((batch_size / t_pass_s) / cfg.chips, 2),
        "weights_gb_per_chip": round(weights_gb_per_chip, 2),
        "c_memory": c_memory,
        "fits_hbm": weights_gb_per_chip < hw.hbm_capacity_gb * 0.85,
    }


def freeze_blind_predictions(
    hw: HardwareSpec,
    model: ModelSpec,
    configs: Sequence[tuple[ParallelismConfig, int, int]],
    out_path: Path,
    *,
    zipf_alpha: float = 0.6,
) -> dict[str, Any]:
    """Pre-register and cryptographically freeze predictions BEFORE held-out GPU measurement."""
    rows = []
    for cfg, bs, ctx_len in configs:
        pred = estimate_decode_step_ms(hw, model, cfg, bs, ctx_len, zipf_alpha=zipf_alpha)
        pred["id"] = f"{cfg.label}_B{bs}_L{ctx_len}"
        rows.append(pred)
    manifest = {
        "schema": 1,
        "hardware": asdict(hw),
        "model": asdict(model),
        "zipf_alpha": zipf_alpha,
        "predictions": rows,
    }
    sha = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()
    manifest["manifest_sha256"] = sha
    atomic_json(out_path, manifest)
    return manifest


def score_blind_predictions(
    frozen_manifest: dict[str, Any],
    measured_ms_by_id: dict[str, float],
) -> dict[str, Any]:
    """Score pre-registered predictions against real GPU measurements (RelErr + Pairwise Accuracy)."""
    preds = {row["id"]: float(row["predicted_step_ms"]) for row in frozen_manifest["predictions"]}
    common = sorted(set(preds) & set(measured_ms_by_id))
    if not common:
        raise ValueError("No overlapping IDs between frozen predictions and measured results")

    rel_errors = []
    rows = []
    for cid in common:
        p = preds[cid]
        m = float(measured_ms_by_id[cid])
        rel = (p - m) / m * 100.0
        rel_errors.append(abs(rel))
        rows.append({"id": cid, "predicted_ms": p, "measured_ms": m, "rel_error_pct": round(rel, 3)})

    # Pairwise ranking accuracy
    correct_pairs = 0
    total_pairs = 0
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            a, b = common[i], common[j]
            if abs(measured_ms_by_id[a] - measured_ms_by_id[b]) < 1e-6:
                continue
            total_pairs += 1
            if (preds[a] < preds[b]) == (measured_ms_by_id[a] < measured_ms_by_id[b]):
                correct_pairs += 1

    med_abs_err = statistics.median(rel_errors)
    mean_abs_err = statistics.mean(rel_errors)
    max_abs_err = max(rel_errors)
    pair_acc = (correct_pairs / total_pairs * 100.0) if total_pairs else 100.0
    return {
        "manifest_sha256": frozen_manifest.get("manifest_sha256"),
        "scored_count": len(common),
        "median_abs_rel_error_pct": round(med_abs_err, 3),
        "mean_abs_rel_error_pct": round(mean_abs_err, 3),
        "max_abs_rel_error_pct": round(max_abs_err, 3),
        "pairwise_correct": correct_pairs,
        "pairwise_total": total_pairs,
        "pairwise_accuracy_pct": round(pair_acc, 2),
        "passed_gate": med_abs_err <= 5.0 and pair_acc >= 90.0,
        "rows": rows,
    }
