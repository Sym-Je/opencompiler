"""Model-agnostic single-node parallelism Cost Model (TKCC §4.3).

Automatically parses any HuggingFace `config.json` (Dense, GQA, MLA, Sparse Attention,
MoE, Engram/PLE, BF16/FP8) and enumerates admissible single-node SGLang parallelism
configurations (`TP`, `EP`, `DP-Attention`) up to `max_gpus` (e.g. 8xB300), ranking
the Top-k configurations under the configured `joint` / `decode` / `prefill` objective.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    hbm_gb: float
    hbm_bw_gbps: float
    bf16_tflops: float
    fp8_tflops: float
    nvlink_bw_gbps: float  # per-GPU unidirectional NVLink bandwidth
    allreduce_lat_us: float
    alltoall_lat_us: float
    launch_overhead_us_per_layer: float = 18.0


def b300_measured_spec() -> HardwareSpec:
    """Calibrated NVIDIA B300 SXM6 AC (SM103) spec from real hardware measurements."""
    return HardwareSpec(
        name="NVIDIA-B300-SXM6-AC",
        hbm_gb=267.69,
        hbm_bw_gbps=6318.0,
        bf16_tflops=1451.0,
        fp8_tflops=2902.0,
        nvlink_bw_gbps=900.0,
        allreduce_lat_us=4.5,
        alltoall_lat_us=9.5,
        launch_overhead_us_per_layer=18.0,
    )


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_type: str
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    n_routed_experts: int
    top_k: int
    n_shared_experts: int
    moe_intermediate_size: int
    weight_bytes_per_param: float
    kv_bytes_per_token_per_layer: float
    total_weights_gb: float
    attn_weights_gb: float
    moe_weights_gb: float
    replicated_non_moe_gb: float
    supports_dp_attention: bool = False


def model_spec_from_hf_config(model_path: str | Path) -> ModelSpec:
    """Auto-parse any HuggingFace checkpoint `config.json` (+ actual safetensors size if present)."""
    mpath = Path(model_path).expanduser().resolve()
    cfg = json.loads((mpath / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    qcfg = cfg.get("quantization_config") or tc.get("quantization_config") or {}
    qmethod = str(qcfg.get("quant_method") or "").lower()
    w_bytes = 1.0 if "fp8" in qmethod else (0.5 if "fp4" in qmethod or "int4" in qmethod else 2.0)

    n_layers = int(tc.get("num_hidden_layers") or tc.get("num_layers") or tc.get("n_layer"))
    h = int(tc["hidden_size"])
    n_heads = int(tc["num_attention_heads"])
    n_kv = int(tc.get("num_key_value_heads") or n_heads)
    head_dim = int(tc.get("head_dim") or (h // max(1, n_heads)))
    inter = int(tc.get("intermediate_size") or (4 * h))
    n_exp = int(tc.get("n_routed_experts") or tc.get("num_experts") or tc.get("num_local_experts") or 0)
    top_k = int(tc.get("num_experts_per_tok") or tc.get("top_k") or (1 if n_exp else 0))
    n_shared = int(tc.get("n_shared_experts") or 0)
    moe_inter = int(tc.get("moe_intermediate_size") or inter)

    # Attention & MoE weight footprints (analytical, calibrated to actual disk shards when present)
    q_lora = int(tc.get("q_lora_rank") or 0)
    kv_lora = int(tc.get("kv_lora_rank") or 0)
    if q_lora > 0:
        # MLA-style projection weights per layer
        attn_params_layer = h * q_lora + q_lora * n_heads * head_dim + h * max(kv_lora, head_dim) + n_heads * head_dim * h
        kv_source_layers = tc.get("kv_source_layer_ids")
        kv_share_factor = (len(kv_source_layers) / max(1, n_layers)) if isinstance(kv_source_layers, list) and kv_source_layers else 1.0
        kv_dim = max(kv_lora, head_dim) + int(tc.get("qk_rope_head_dim") or 64)
        kv_bytes_tok_layer = kv_dim * 2.0 * kv_share_factor
    else:
        attn_params_layer = h * (n_heads + 2 * n_kv) * head_dim + n_heads * head_dim * h
        kv_bytes_tok_layer = 2 * n_kv * head_dim * 2.0  # K + V in BF16

    attn_gb = (n_layers * attn_params_layer * w_bytes) / 1e9
    if n_exp > 0:
        moe_params = n_layers * n_exp * (3 * h * moe_inter)
        shared_params = n_layers * n_shared * (3 * h * moe_inter)
        moe_gb = (moe_params * w_bytes) / 1e9
        shared_gb = (shared_params * w_bytes) / 1e9
    else:
        moe_gb = 0.0
        shared_gb = (n_layers * 3 * h * inter * w_bytes) / 1e9

    vocab = int(tc.get("vocab_size") or 128000)
    embed_gb = (2 * vocab * h * 2.0) / 1e9  # embed + lm_head in BF16
    analytical_gb = attn_gb + moe_gb + shared_gb + embed_gb

    # Reconcile with actual safetensors footprint on disk (captures Engram/PLE/vision tables automatically!)
    shards = list(mpath.glob("*.safetensors"))
    disk_gb = sum(s.stat().st_size for s in shards) / 1e9 if shards else analytical_gb
    extra_gb = max(0.0, disk_gb - (attn_gb + moe_gb + shared_gb))
    # Engram / embedding / vision tables are typically sharded or CPU/GPU-replicated conservatively
    total_gb = max(disk_gb, analytical_gb)

    mtype = str(cfg.get("model_type") or tc.get("model_type") or "unknown")
    # SGLang DP-Attention is specifically well-supported for MLA / DeepSeek family
    supports_dp_attn = ("deepseek" in mtype.lower()) or (q_lora > 0)

    return ModelSpec(
        name=mpath.name,
        model_type=mtype,
        num_layers=n_layers,
        hidden_size=h,
        num_attention_heads=n_heads,
        num_kv_heads=n_kv,
        head_dim=head_dim,
        intermediate_size=inter,
        n_routed_experts=n_exp,
        top_k=top_k,
        n_shared_experts=n_shared,
        moe_intermediate_size=moe_inter,
        weight_bytes_per_param=w_bytes,
        kv_bytes_per_token_per_layer=kv_bytes_tok_layer,
        total_weights_gb=round(total_gb, 2),
        attn_weights_gb=round(attn_gb, 2),
        moe_weights_gb=round(moe_gb, 2),
        replicated_non_moe_gb=round(shared_gb + extra_gb, 2),
        supports_dp_attention=supports_dp_attn,
    )


@dataclass(frozen=True)
class ParallelConfig:
    gpus: int
    tp_size: int
    ep_size: int
    enable_dp_attention: bool = False
    dp_size: int = 1

    @property
    def label(self) -> str:
        parts = [f"tp{self.tp_size}"]
        if self.ep_size > 1:
            parts.append(f"ep{self.ep_size}")
        if self.enable_dp_attention:
            parts.append(f"dp{self.dp_size}")
        return "_".join(parts)

    def sglang_cli_flags(self) -> list[str]:
        flags = ["--tp-size", str(self.tp_size)]
        if self.ep_size > 1:
            flags += ["--ep-size", str(self.ep_size)]
        if self.enable_dp_attention:
            flags += ["--enable-dp-attention", "--dp-size", str(self.dp_size)]
        return flags


def _expected_max_experts_per_rank(
    n_experts: int,
    top_k: int,
    ep_size: int,
    batch_size: int,
    *,
    zipf_alpha: float = 0.65,
) -> tuple[float, float]:
    """Expected straggler `(E[max_j A_j], E[max_j Z_j])` across EP ranks under skewed Zipf routing."""
    if ep_size <= 1 or n_experts <= 0:
        # TP-only MoE: every rank computes all active experts with 1/TP slice (0 straggler imbalance)
        p_active = 1.0 - (1.0 - min(1.0, top_k / max(1, n_experts))) ** max(1, batch_size)
        return float(batch_size * top_k), float(n_experts * p_active)

    # Zipf routing weights across experts, striped/grouped across EP ranks
    raw_w = [1.0 / ((i + 1) ** zipf_alpha) for i in range(n_experts)]
    s = sum(raw_w)
    probs = [w / s for w in raw_w]
    per_rank = n_experts // ep_size
    rank_mass = [sum(probs[r * per_rank : (r + 1) * per_rank]) for r in range(ep_size)]
    # Worst-loaded rank mean + 1.25 * sqrt(var) captures E[max_j] accurately without Monte Carlo noise
    n_assign = batch_size * top_k
    max_a = max(n_assign * m + 1.25 * math.sqrt(max(0.0, n_assign * m * (1.0 - m))) for m in rank_mass)
    # Expected active unique experts on worst rank
    rank_z = []
    for r in range(ep_size):
        exp_slice = probs[r * per_rank : (r + 1) * per_rank]
        ez = sum(1.0 - (1.0 - min(1.0, p * top_k)) ** max(1, batch_size) for p in exp_slice)
        rank_z.append(ez)
    max_z = max(rank_z) * (1.0 + 0.08 * math.log2(ep_size))
    return max_a, min(float(per_rank), max_z)


def estimate_config_performance(
    hw: HardwareSpec,
    model: ModelSpec,
    cfg: ParallelConfig,
    *,
    batch_sizes: tuple[int, ...] = (1, 8, 32),
    context_len: int = 4096,
    prefill_weight: float = 0.3,
    mem_fraction: float = 0.80,
) -> dict[str, Any]:
    """Predict per-GPU HBM fit, Prefill ms, Decode ms (per BS), joint score, and TPM."""
    # 1. Per-GPU HBM check
    sharded_moe = model.moe_weights_gb / max(1, cfg.ep_size if cfg.ep_size > 1 else cfg.tp_size)
    attn_shard_div = 1 if cfg.enable_dp_attention else cfg.tp_size
    sharded_attn = model.attn_weights_gb / max(1, attn_shard_div)
    # Shared MLP + embed/engram: conservatively assume 50% TP-sharded, 50% replicated (e.g. Engram/norms)
    other_w = model.replicated_non_moe_gb * (0.5 + 0.5 / max(1, cfg.tp_size))
    weight_per_gpu_gb = sharded_moe + sharded_attn + other_w

    max_bs = max(batch_sizes)
    kv_per_req_gb = (model.num_layers * model.kv_bytes_per_token_per_layer * context_len) / 1e9
    kv_shard_div = 1 if cfg.enable_dp_attention else min(cfg.tp_size, max(1, model.num_kv_heads))
    kv_headroom_gb = (max_bs * kv_per_req_gb) / max(1, kv_shard_div)
    # Reserve ~18 GB for CUDA graphs + activations + runtime buffers
    required_gb = weight_per_gpu_gb + kv_headroom_gb + 18.0
    usable_gb = hw.hbm_gb * mem_fraction
    fits_hbm = required_gb <= usable_gb
    kv_free_gb = max(0.0, usable_gb - weight_per_gpu_gb - 18.0)

    tflops = hw.fp8_tflops if model.weight_bytes_per_param <= 1.0 else hw.bf16_tflops
    expert_bytes_each = 3.0 * model.hidden_size * model.moe_intermediate_size * model.weight_bytes_per_param
    attn_bytes_layer = (model.attn_weights_gb * 1e9) / max(1, model.num_layers)
    shared_bytes_layer = (model.replicated_non_moe_gb * 0.4 * 1e9) / max(1, model.num_layers)

    # 2. Decode step ms per batch size
    decode_ms_by_bs: dict[str, float] = {}
    for bs in batch_sizes:
        local_bs = max(1.0, bs / cfg.dp_size) if cfg.enable_dp_attention else float(bs)
        # Attention + KV read
        attn_w_read = attn_bytes_layer / max(1, attn_shard_div)
        kv_read = local_bs * context_len * model.kv_bytes_per_token_per_layer / max(1, kv_shard_div)
        t_attn_mem_us = (attn_w_read + kv_read) / (hw.hbm_bw_gbps * 1e3)
        t_attn_cmp_us = (local_bs * context_len * model.num_attention_heads * model.head_dim * 2.0 / max(1, attn_shard_div)) / (hw.bf16_tflops * 1e6)
        t_attn_us = max(t_attn_mem_us, t_attn_cmp_us)

        # MoE / MLP
        if model.n_routed_experts > 0:
            max_a, max_z = _expected_max_experts_per_rank(model.n_routed_experts, model.top_k, cfg.ep_size, bs)
            moe_slice = 1.0 if cfg.ep_size > 1 else (1.0 / max(1, cfg.tp_size))
            moe_w_read = max_z * expert_bytes_each * moe_slice + shared_bytes_layer / max(1, cfg.tp_size)
            moe_flops = max_a * (6.0 * model.hidden_size * model.moe_intermediate_size) * moe_slice
            t_moe_us = max(moe_w_read / (hw.hbm_bw_gbps * 1e3), moe_flops / (tflops * 1e6))
        else:
            mlp_w = (3.0 * model.hidden_size * model.intermediate_size * model.weight_bytes_per_param) / max(1, cfg.tp_size)
            mlp_f = bs * (6.0 * model.hidden_size * model.intermediate_size) / max(1, cfg.tp_size)
            t_moe_us = max(mlp_w / (hw.hbm_bw_gbps * 1e3), mlp_f / (tflops * 1e6))

        # Collective communication per layer
        msg_bytes = bs * model.hidden_size * 2.0  # BF16 activations
        t_comm_us = 0.0
        if cfg.tp_size > 1 and not cfg.enable_dp_attention:
            # 2 AllReduces/layer (attn + mlp) if TP-only; 1 AllReduce (attn) if EP handles MoE
            n_ar = 1 if cfg.ep_size > 1 else 2
            ar_vol = 2.0 * (cfg.tp_size - 1) / cfg.tp_size * msg_bytes
            t_comm_us += n_ar * (hw.allreduce_lat_us + ar_vol / (hw.nvlink_bw_gbps * 1e3))
        if cfg.ep_size > 1:
            # Dispatch + Combine All-to-All for routed tokens
            a2a_vol = msg_bytes * model.top_k * (cfg.ep_size - 1) / cfg.ep_size
            t_comm_us += 2.0 * (hw.alltoall_lat_us + a2a_vol / (hw.nvlink_bw_gbps * 1e3))

        layer_us = t_attn_us + t_moe_us + t_comm_us + hw.launch_overhead_us_per_layer
        decode_ms_by_bs[f"B{bs}"] = round((layer_us * model.num_layers) / 1000.0, 3)

    # 3. Cold Prefill ms (B=8 x context_len tokens)
    pf_tokens = 8 * context_len
    pf_local_tokens = pf_tokens / max(1, cfg.dp_size) if cfg.enable_dp_attention else float(pf_tokens)
    pf_attn_flops = model.num_layers * (
        2.0 * pf_local_tokens * context_len * model.num_attention_heads * model.head_dim / max(1, attn_shard_div)
        + 2.0 * pf_local_tokens * model.hidden_size * model.hidden_size * 3.0 / max(1, attn_shard_div)
    )
    if model.n_routed_experts > 0:
        pf_moe_flops = model.num_layers * pf_tokens * (model.top_k + model.n_shared_experts) * (6.0 * model.hidden_size * model.moe_intermediate_size) / max(1, cfg.gpus)
    else:
        pf_moe_flops = model.num_layers * pf_tokens * (6.0 * model.hidden_size * model.intermediate_size) / max(1, cfg.gpus)
    pf_comm_ms = 0.0
    if cfg.tp_size > 1:
        pf_msg = pf_tokens * model.hidden_size * 2.0
        n_col = 2 if cfg.ep_size == 1 else 3
        pf_comm_ms = model.num_layers * n_col * (pf_msg / (hw.nvlink_bw_gbps * 1e6))
    prefill_ms = round((pf_attn_flops / (hw.bf16_tflops * 1e9)) + (pf_moe_flops / (tflops * 1e9)) + pf_comm_ms, 2)

    # 4. Composite ranking metric (lower weighted latency = higher throughput / joint efficiency)
    dec_geo_ms = math.exp(sum(math.log(v) for v in decode_ms_by_bs.values()) / len(decode_ms_by_bs))
    # Per-chip throughput normalization (TPM proxy): 1 / (gpus * weighted_latency)
    w = max(0.0, min(1.0, prefill_weight))
    # Joint latency index (normalize prefill by 200ms and decode by 10ms scale for clean dimensionless score)
    joint_latency_index = ((prefill_ms / 1000.0) ** w) * ((dec_geo_ms / 10.0) ** (1.0 - w))
    # Higher is better: inverse joint latency (per replica) and per-GPU efficiency
    joint_perf_score = round(1.0 / max(1e-9, joint_latency_index), 4)
    per_gpu_efficiency = round(joint_perf_score / max(1, cfg.gpus), 4)

    return {
        "config": asdict(cfg),
        "label": cfg.label,
        "cli_flags": cfg.sglang_cli_flags(),
        "fits_hbm": fits_hbm,
        "weight_per_gpu_gb": round(weight_per_gpu_gb, 2),
        "required_per_gpu_gb": round(required_gb, 2),
        "usable_per_gpu_gb": round(usable_gb, 2),
        "kv_free_gb": round(kv_free_gb, 2),
        "pred_prefill_ms": prefill_ms,
        "pred_decode_ms": decode_ms_by_bs,
        "pred_decode_geomean_ms": round(dec_geo_ms, 3),
        "joint_perf_score": joint_perf_score,
        "per_gpu_efficiency": per_gpu_efficiency,
    }


def admissible_configs(model: ModelSpec, *, max_gpus: int = 8) -> list[ParallelConfig]:
    """Enumerate valid single-node SGLang parallelism configs up to `max_gpus`."""
    candidates: list[ParallelConfig] = []
    for g in (1, 2, 4, 8):
        if g > max_gpus:
            continue
        if model.num_attention_heads % g != 0:
            continue
        # 1. Pure TP (TP=g, EP=1)
        candidates.append(ParallelConfig(gpus=g, tp_size=g, ep_size=1, enable_dp_attention=False, dp_size=1))
        # 2. Hybrid TP + EP (TP=g, EP=g) for MoE models
        if g > 1 and model.n_routed_experts >= g and model.n_routed_experts % g == 0:
            candidates.append(ParallelConfig(gpus=g, tp_size=g, ep_size=g, enable_dp_attention=False, dp_size=1))
            # 3. DP-Attention + EP (TP=g, EP=g, DP=g) for MLA/DeepSeek models
            if model.supports_dp_attention:
                candidates.append(ParallelConfig(gpus=g, tp_size=g, ep_size=g, enable_dp_attention=True, dp_size=g))
    return candidates


def select_topk_configs(
    model_path: str | Path,
    *,
    max_gpus: int = 8,
    top_k: int = 3,
    batch_sizes: tuple[int, ...] = (1, 8, 32),
    context_len: int = 4096,
    prefill_weight: float = 0.3,
    hw: HardwareSpec | None = None,
    rank_by: str = "joint_perf_score",
) -> dict[str, Any]:
    """Parse HF model, score all HBM-fitting configs, and return ranked Top-k candidates."""
    hw_spec = hw or b300_measured_spec()
    model = model_spec_from_hf_config(model_path)
    all_evals = [
        estimate_config_performance(
            hw_spec,
            model,
            cfg,
            batch_sizes=batch_sizes,
            context_len=context_len,
            prefill_weight=prefill_weight,
        )
        for cfg in admissible_configs(model, max_gpus=max_gpus)
    ]
    fitting = [e for e in all_evals if e["fits_hbm"]]
    fitting.sort(key=lambda e: float(e.get(rank_by, 0.0)), reverse=True)
    return {
        "hardware": asdict(hw_spec),
        "model": asdict(model),
        "max_gpus": max_gpus,
        "rank_by": rank_by,
        "total_admissible": len(all_evals),
        "total_fitting_hbm": len(fitting),
        "topk": fitting[:top_k],
        "all_evaluated": all_evals,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="OpenCompiler model-agnostic parallelism Cost Model")
    p.add_argument("--model-path", required=True)
    p.add_argument("--max-gpus", type=int, default=8)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--batch-sizes", default="1,8,32")
    p.add_argument("--context-len", type=int, default=4096)
    p.add_argument("--prefill-weight", type=float, default=0.3)
    p.add_argument("--rank-by", choices=("joint_perf_score", "per_gpu_efficiency"), default="joint_perf_score")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    bs = tuple(int(x.strip()) for x in a.batch_sizes.split(",") if x.strip())
    res = select_topk_configs(
        a.model_path,
        max_gpus=a.max_gpus,
        top_k=a.top_k,
        batch_sizes=bs,
        context_len=a.context_len,
        prefill_weight=a.prefill_weight,
        rank_by=a.rank_by,
    )
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({"model": res["model"]["name"], "weights_gb": res["model"]["total_weights_gb"], "topk": res["topk"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
