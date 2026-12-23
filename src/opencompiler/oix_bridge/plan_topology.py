"""0-GPU 4-Layer Physics Cost Model -> OpenInferX `VllmClusterManager` topology planner.

Prunes OOM / communication-dominated parallelisms in <1s on 0 GPUs and emits ranked
OpenInferX-compatible `launch_args` JSON dictionaries plus dedicated spare-GPU reservations
for isolated `oix-bench-kernel` micro-benchmarking.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..cost_model.planner import select_topk_configs


def _cfg_to_vllm_launch_args(
    row: dict[str, Any],
    *,
    model_path: str,
    role: str,
    total_gpus: int,
    offload_aux_cpu: bool,
    extra_launch_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Translate a Cost Model `ParallelConfig` row into neutral OpenInferX `VllmClusterManager` launch_args."""
    cfg = row.get("config") or row
    n_gpus = int(cfg.get("gpus") or cfg.get("num_gpus") or 1)
    tp = int(cfg.get("tp_size") or cfg.get("tp") or 1)
    attn_tp = int(cfg.get("attn_tp_size") or tp)
    ep = int(cfg.get("ep_size") or cfg.get("ep") or 1)
    dp = int(cfg.get("dp_size") or cfg.get("dp") or 1)
    # In vLLM, DP-Attention / DEP<N> maps to TP=attn_tp_size, DP=dp_size (with TP * DP == n_gpus).
    vllm_tp = attn_tp if (dp > 1 and attn_tp * dp == n_gpus) else tp
    vllm_dp = dp if (vllm_tp * dp == n_gpus) else max(1, n_gpus // max(1, vllm_tp))

    serving_gpus = list(range(n_gpus))
    bench_gpus = [g for g in range(total_gpus) if g not in serving_gpus]

    launch: dict[str, Any] = {
        "engine": "vllm",
        "mode": "colocated",
        "model_path": str(model_path),
        "gpu_ids": serving_gpus,
        "replicas": 1,
        "tensor_parallel_size": vllm_tp,
        "data_parallel_size": vllm_dp,
        "enable_expert_parallel": bool(ep > 1),
        # Live MaaS P0-1 guard: NEVER enable --enable-ep-weight-filter on DSpark models (skips 87.5% draft experts!)
        "enable_ep_weight_filter": False,
        "kv_cache_dtype": "fp8",
        "gpu_memory_utilization": 0.90,
        "max_num_seqs": 64,
        "numa_bind": True,
        "numa_bind_nodes": [0] * len(serving_gpus),
        "env_overrides": {
            "NCCL_CUMEM_ENABLE": "1",
        },
        # Metadata consumed by OpenCompiler->OpenInferX orchestrator (ignored neutrally by VllmClusterManager)
        "kernel_bench_gpu_ids": bench_gpus,
    }
    if ep > 1:
        launch["all2all_backend"] = "flashinfer_nvlink_one_sided"
    if offload_aux_cpu:
        launch["engram_config"] = {"cpu_offload": True, "dp_shared_memory": True}

    if extra_launch_overrides:
        for k, v in extra_launch_overrides.items():
            if isinstance(v, dict) and isinstance(launch.get(k), dict):
                launch[k] = {**launch[k], **v}
            else:
                launch[k] = v
    return launch


def plan_vllm_topologies(
    model_path: str | Path,
    *,
    total_gpus: int = 4,
    max_replica_gpus: int | None = 2,
    role: str = "prefill",
    top_k: int = 3,
    offload_aux_cpu: bool = True,
    context_len: int = 4096,
    batch_sizes: tuple[int, ...] = (2, 4, 8),
    extra_launch_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run OpenCompiler's 0-GPU 4-layer Cost Model and return ranked OpenInferX `launch_args`."""
    role_norm = role.strip().lower()
    prefill_weight = 1.0 if role_norm == "prefill" else (0.0 if role_norm == "decode" else 0.3)
    report = select_topk_configs(
        model_path=model_path,
        max_gpus=max_replica_gpus,
        total_gpus=total_gpus,
        two_tier=(max_replica_gpus is None and total_gpus >= 4),
        top_k=top_k,
        batch_sizes=batch_sizes,
        context_len=context_len,
        prefill_weight=prefill_weight,
        offload_aux_cpu=offload_aux_cpu,
        rank_by="per_gpu_efficiency",
    )
    topk_rows = list(report.get("topk") or report.get("top_k") or [])
    planned: list[dict[str, Any]] = []
    for idx, row in enumerate(topk_rows, start=1):
        launch_args = _cfg_to_vllm_launch_args(
            row,
            model_path=str(model_path),
            role=role_norm,
            total_gpus=total_gpus,
            offload_aux_cpu=offload_aux_cpu,
            extra_launch_overrides=extra_launch_overrides,
        )
        planned.append(
            {
                "rank": idx,
                "label": row.get("label") or (row.get("config") or {}).get("label") or f"rank-{idx}",
                "score": row.get("score") or row.get("per_gpu_efficiency"),
                "hbm_peak_gb": row.get("hbm_peak_gb") or row.get("peak_hbm_gb"),
                "launch_args": launch_args,
            }
        )
    return {
        "ok": bool(planned),
        "model_path": str(model_path),
        "role": role_norm,
        "total_gpus": total_gpus,
        "max_replica_gpus": max_replica_gpus,
        "offload_aux_cpu": offload_aux_cpu,
        "admissible_count": report.get("layer0_admissible_count") or report.get("admissible_count"),
        "feasible_count": report.get("layer1_feasible_count") or report.get("feasible_count"),
        "planned_topologies": planned,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="0-GPU Cost Model -> OpenInferX vLLM Topology Planner")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--total-gpus", type=int, default=4)
    ap.add_argument("--max-replica-gpus", type=int, default=2)
    ap.add_argument("--role", choices=("prefill", "decode", "joint"), default="prefill")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--offload-aux-cpu", action="store_true", default=True)
    ap.add_argument("--no-offload-aux-cpu", dest="offload_aux_cpu", action="store_false")
    ap.add_argument("--overrides-json", default=None, help="Optional JSON overrides merged into each launch_args")
    ap.add_argument("--out", default=None, help="Optional path to save JSON plan")
    a = ap.parse_args()

    overrides = json.loads(a.overrides_json) if a.overrides_json else None
    plan = plan_vllm_topologies(
        a.model_path,
        total_gpus=a.total_gpus,
        max_replica_gpus=a.max_replica_gpus,
        role=a.role,
        top_k=a.top_k,
        offload_aux_cpu=a.offload_aux_cpu,
        extra_launch_overrides=overrides,
    )
    txt = json.dumps(plan, indent=2, ensure_ascii=False)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if plan["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
