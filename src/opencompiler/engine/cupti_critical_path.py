"""Frontier-Sweep Critical-Path CUPTI Attribution (sum(adds_us) + sum(gap_us) == span_us).

Distinguishes kernels on the multi-stream critical path (`critical_adds_ms`) from
kernels hidden behind asynchronous overlap (`hidden_ms`, e.g. `alt_stream` shared_expert
hidden behind MoE) and exposes exact inter-kernel launch/sync gaps (`gap_before_ms`).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence


def compute_critical_path_attribution(
    intervals: Sequence[tuple[float, float, str]],
    *,
    top_k: int = 25,
) -> dict[str, Any]:
    """Run exact frontier sweep over CUDA kernel `(start_us, end_us, name)` intervals."""
    clean = [(float(s), float(e), str(n)) for s, e, n in intervals if e > s]
    if not clean:
        return {
            "kind": "cupti_critical_path_v2",
            "scored": False,
            "total_span_ms": 0.0,
            "total_cuda_ms": 0.0,
            "critical_kernel_ms": 0.0,
            "total_gap_ms": 0.0,
            "overlap_saved_ms": 0.0,
            "gap_pct": 0.0,
            "kernels": [],
        }

    clean.sort(key=lambda x: (x[0], -x[1]))
    t_min = clean[0][0]
    t_max = max(e for _, e, _ in clean)
    span_us = max(1e-9, t_max - t_min)

    frontier = t_min
    total_gap_us = 0.0
    total_adds_us = 0.0
    total_dur_us = 0.0

    by_name: dict[str, dict[str, float]] = defaultdict(
        lambda: {"calls": 0.0, "dur_us": 0.0, "adds_us": 0.0, "hidden_us": 0.0, "gap_before_us": 0.0}
    )

    for s, e, name in clean:
        dur = e - s
        gap = 0.0
        if s > frontier:
            gap = s - frontier
            total_gap_us += gap
            frontier = s
        adds = max(0.0, e - frontier)
        hidden = max(0.0, dur - adds)
        frontier = max(frontier, e)

        total_adds_us += adds
        total_dur_us += dur
        row = by_name[name]
        row["calls"] += 1.0
        row["dur_us"] += dur
        row["adds_us"] += adds
        row["hidden_us"] += hidden
        row["gap_before_us"] += gap

    # Sort primarily by critical-path contribution (`adds_us`), breaking ties by raw duration
    ranked = sorted(by_name.items(), key=lambda kv: (kv[1]["adds_us"], kv[1]["dur_us"]), reverse=True)
    kernels = []
    for name, m in ranked[:top_k]:
        dur = max(1e-9, m["dur_us"])
        kernels.append(
            {
                "name": name,
                "calls": int(m["calls"]),
                "critical_pct": round(m["adds_us"] / span_us * 100.0, 2),
                "critical_adds_ms": round(m["adds_us"] / 1000.0, 4),
                "total_ms": round(m["dur_us"] / 1000.0, 4),
                "hidden_ms": round(m["hidden_us"] / 1000.0, 4),
                "hidden_pct": round(m["hidden_us"] / dur * 100.0, 1),
                "gap_before_ms": round(m["gap_before_us"] / 1000.0, 4),
                "pct": round(m["dur_us"] / max(1e-9, total_dur_us) * 100.0, 2),
            }
        )

    overlap_saved_us = max(0.0, total_dur_us - total_adds_us)
    return {
        "kind": "cupti_critical_path_v2",
        "scored": False,
        "total_span_ms": round(span_us / 1000.0, 3),
        "total_cuda_ms": round(total_dur_us / 1000.0, 3),
        "critical_kernel_ms": round(total_adds_us / 1000.0, 3),
        "total_gap_ms": round(total_gap_us / 1000.0, 3),
        "overlap_saved_ms": round(overlap_saved_us / 1000.0, 3),
        "gap_pct": round(total_gap_us / span_us * 100.0, 2),
        "invariant_err_us": round(abs((total_adds_us + total_gap_us) - span_us), 4),
        "kernels": kernels,
    }


def diff_critical_path_profiles(
    ref_profile: dict[str, Any],
    cand_profile: dict[str, Any],
    *,
    top_wins: int = 8,
    top_regressions: int = 5,
) -> dict[str, Any]:
    """Compute operator-level contrastive critical-path delta (`cand - ref`).

    Negative `delta_critical_ms` = real critical-path speedup; positive = regression!
    Zero bookkeeping required, 100% model-agnostic.
    """
    ref_map = {str(k["name"]): k for k in (ref_profile.get("kernels") or []) if "name" in k}
    cand_map = {str(k["name"]): k for k in (cand_profile.get("kernels") or []) if "name" in k}
    all_names = sorted(set(ref_map.keys()) | set(cand_map.keys()))

    deltas: list[dict[str, Any]] = []
    for name in all_names:
        r = ref_map.get(name) or {}
        c = cand_map.get(name) or {}
        r_crit = float(r.get("critical_adds_ms", 0.0))
        c_crit = float(c.get("critical_adds_ms", 0.0))
        d_crit = c_crit - r_crit
        if abs(d_crit) < 1e-4:
            continue
        deltas.append(
            {
                "name": name,
                "ref_critical_ms": round(r_crit, 4),
                "cand_critical_ms": round(c_crit, 4),
                "delta_critical_ms": round(d_crit, 4),
                "ref_calls": int(r.get("calls", 0)),
                "cand_calls": int(c.get("calls", 0)),
            }
        )

    wins = sorted([d for d in deltas if d["delta_critical_ms"] < 0], key=lambda x: x["delta_critical_ms"])[:top_wins]
    regs = sorted(
        [d for d in deltas if d["delta_critical_ms"] > 0], key=lambda x: x["delta_critical_ms"], reverse=True
    )[:top_regressions]

    d_span = float(cand_profile.get("total_span_ms", 0.0)) - float(ref_profile.get("total_span_ms", 0.0))
    d_crit = float(cand_profile.get("critical_kernel_ms", 0.0)) - float(ref_profile.get("critical_kernel_ms", 0.0))
    d_gap = float(cand_profile.get("total_gap_ms", 0.0)) - float(ref_profile.get("total_gap_ms", 0.0))
    d_ovl = float(cand_profile.get("overlap_saved_ms", 0.0)) - float(ref_profile.get("overlap_saved_ms", 0.0))

    return {
        "delta_span_ms": round(d_span, 3),
        "delta_critical_kernel_ms": round(d_crit, 3),
        "delta_gap_ms": round(d_gap, 3),
        "delta_overlap_saved_ms": round(d_ovl, 3),
        "invariant_err_ms": round(abs((d_crit + d_gap) - d_span), 4),
        "top_wins": wins,
        "top_regressions": regs,
    }
