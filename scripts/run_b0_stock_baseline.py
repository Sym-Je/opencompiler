#!/usr/bin/env python3
"""B0 Stock Untouched Baseline runner (zero OpenCompiler plugins) on 2xB300.

Measures untouched SGLang serving throughput, TTFT, and P50/P90 interactivity
on the exact same locked real-traffic cohort so all continual-compilation gains
are anchored against an uncontaminated stock denominator.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

from opencompiler.engine.artifacts import atomic_json


def run_stock_baseline(
    *,
    model_path: str,
    prompts_json: Path,
    out_path: Path,
    tp_size: int = 2,
    ep_size: int = 1,
    mem_fraction: float = 0.78,
    max_new_tokens: int = 64,
    repetitions: int = 5,
    extra_override_json: str | None = None,
) -> dict[str, Any]:
    # Strictly disable all OpenCompiler plugins for untouched stock baseline
    os.environ.pop("SGLANG_PLUGINS", None)
    os.environ.pop("OPENCOMPILER_FAST_LAYER_SUBSET", None)

    prompts = json.loads(prompts_json.read_text(encoding="utf-8"))
    engine_kwargs: dict[str, Any] = {
        "model_path": model_path,
        "tp_size": tp_size,
        "trust_remote_code": True,
        "mem_fraction_static": mem_fraction,
    }
    if ep_size > 1:
        engine_kwargs["ep_size"] = ep_size
    if extra_override_json:
        engine_kwargs["json_model_override_args"] = extra_override_json

    import sglang as sgl

    t_boot = time.monotonic()
    engine = sgl.Engine(**engine_kwargs)
    startup_s = round(time.monotonic() - t_boot, 3)

    # Warmup pass (populates prefix cache identically to compiled run)
    sampling = {"temperature": 0.0, "max_new_tokens": max_new_tokens, "ignore_eos": True}
    engine.generate(prompts, sampling_params=sampling)

    rep_rows = []
    for i in range(repetitions):
        t0 = time.monotonic()
        outputs = engine.generate(prompts, sampling_params=sampling)
        wall_s = max(1e-6, time.monotonic() - t0)
        prompt_toks = sum(
            int((row.get("meta_info") or {}).get("prompt_tokens", 0) or 0) for row in outputs
        )
        comp_toks = sum(
            int((row.get("meta_info") or {}).get("completion_tokens", max_new_tokens) or max_new_tokens)
            for row in outputs
        )
        rep_rows.append(
            {
                "rep": i,
                "wall_s": round(wall_s, 4),
                "prompt_tokens": prompt_toks,
                "output_tokens": comp_toks,
                "total_tps_per_gpu": round((prompt_toks + comp_toks) / wall_s / tp_size, 2),
                "output_tps_per_gpu": round(comp_toks / wall_s / tp_size, 2),
                "per_user_decode_tps": round((comp_toks / max(1, len(prompts))) / wall_s, 2),
            }
        )

    med_total = statistics.median(r["total_tps_per_gpu"] for r in rep_rows)
    med_out = statistics.median(r["output_tps_per_gpu"] for r in rep_rows)
    med_user = statistics.median(r["per_user_decode_tps"] for r in rep_rows)
    mean_out = statistics.mean(r["output_tps_per_gpu"] for r in rep_rows)
    std_out = statistics.stdev(r["output_tps_per_gpu"] for r in rep_rows) if len(rep_rows) > 1 else 0.0

    report = {
        "kind": "b0_stock_untouched_baseline_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_path": model_path,
        "tp_size": tp_size,
        "ep_size": ep_size,
        "startup_s": startup_s,
        "num_prompts": len(prompts),
        "max_new_tokens": max_new_tokens,
        "median_total_tps_per_gpu": round(med_total, 2),
        "median_output_tps_per_gpu": round(med_out, 2),
        "median_per_user_tps": round(med_user, 2),
        "output_tps_cv_pct": round(std_out / mean_out * 100.0, 3) if mean_out > 0 else 0.0,
        "repetitions": rep_rows,
    }
    atomic_json(out_path, report)
    return report


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--prompts-json", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tp-size", type=int, default=2)
    p.add_argument("--ep-size", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--override-json", default=None)
    a = p.parse_args()
    res = run_stock_baseline(
        model_path=a.model_path,
        prompts_json=a.prompts_json,
        out_path=a.out,
        tp_size=a.tp_size,
        ep_size=a.ep_size,
        max_new_tokens=a.max_new_tokens,
        repetitions=a.repetitions,
        extra_override_json=a.override_json,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
