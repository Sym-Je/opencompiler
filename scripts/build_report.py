#!/usr/bin/env python3
"""Generate a clean, auditable Markdown + JSON campaign report from run receipts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from opencompiler.engine.artifacts import atomic_json


def summarize_run(run_dir: Path, b0_path: Path | None = None) -> dict[str, Any]:
    meas_root = run_dir / "measurements"
    tiers_summary: dict[str, Any] = {}
    for tier in ("fast", "slow"):
        tdir = meas_root / tier
        rows = []
        if tdir.is_dir():
            for p in sorted(tdir.glob("*.json")):
                rows.append(json.loads(p.read_text(encoding="utf-8")))
        eval_rows = [r for r in rows if (r.get("payload") or {}).get("action") == "evaluate_candidate"]
        valid_rows = [r for r in eval_rows if r.get("ok") and (r.get("result") or {}).get("valid")]
        best = max(valid_rows, key=lambda r: float((r.get("result") or {}).get("speedup", 1.0)), default=None)
        tiers_summary[tier] = {
            "total_jobs": len(rows),
            "eval_jobs": len(eval_rows),
            "valid_eval_jobs": len(valid_rows),
            "failed_eval_jobs": len(eval_rows) - len(valid_rows),
            "best_speedup": round(float((best["result"])["speedup"]), 4) if best else 1.0,
            "best_candidate_id": best["result"].get("candidate_id") if best else "baseline",
            "best_job_id": best.get("job_id") if best else None,
        }

    board_count = 0
    bpath = run_dir / "board.jsonl"
    if bpath.is_file():
        board_count = sum(1 for l in bpath.read_text(encoding="utf-8").splitlines() if l.strip())

    b0 = json.loads(b0_path.read_text(encoding="utf-8")) if (b0_path and b0_path.is_file()) else None
    return {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_dir": str(run_dir),
        "tiers": tiers_summary,
        "board_messages": board_count,
        "b0_stock_baseline": b0,
    }


def render_markdown(summary: dict[str, Any]) -> str:
    f = summary["tiers"]["fast"]
    s = summary["tiers"]["slow"]
    lines = [
        "# OpenCompiler Continual Compilation Campaign Report",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Shared Board Messages**: `{summary['board_messages']}`",
        "",
        "## Two-Tier Persistent Engine Summary",
        "",
        "| Tier | Total Jobs | Eval Jobs | Valid | Failed | Best Speedup | Champion Candidate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        f"| **Fast Tier** | {f['total_jobs']} | {f['eval_jobs']} | {f['valid_eval_jobs']} | {f['failed_eval_jobs']} | **{f['best_speedup']}×** | `{f['best_candidate_id']}` |",
        f"| **Slow Tier** | {s['total_jobs']} | {s['eval_jobs']} | {s['valid_eval_jobs']} | {s['failed_eval_jobs']} | **{s['best_speedup']}×** | `{s['best_candidate_id']}` |",
        "",
    ]
    if summary.get("b0_stock_baseline"):
        b0 = summary["b0_stock_baseline"]
        lines += [
            "## B0 Untouched Stock Baseline",
            "",
            f"- Model: `{b0.get('model_path')}` (TP={b0.get('tp_size')}, EP={b0.get('ep_size')})",
            f"- Cold Startup: `{b0.get('startup_s')} s`",
            f"- Median Total TPS / GPU: **`{b0.get('median_total_tps_per_gpu')}`**",
            f"- Median Output TPS / GPU: **`{b0.get('median_output_tps_per_gpu')}`** (CV `{b0.get('output_tps_cv_pct')}%`)",
            f"- Median Per-User Decode TPS: **`{b0.get('median_per_user_tps')}`**",
            "",
        ]
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--b0-json", type=Path, default=None)
    p.add_argument("--out-md", type=Path, required=True)
    a = p.parse_args()
    summary = summarize_run(a.run_dir, a.b0_json)
    atomic_json(a.out_md.with_suffix(".json"), summary)
    a.out_md.write_text(render_markdown(summary), encoding="utf-8")
    print(f"Wrote report to {a.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
