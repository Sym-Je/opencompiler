"""Pure-GPU phase-separated CUDA Event timing & paired A-B-A ratio statistics.

Eliminates CPU HTTP scheduling noise and continuous-batching Prefill/Decode
mixing variance (TKCC §4.2: separating prefill from decode drops variance from
6.6% to <2%, enabling detection of 1-2% real wins).
"""

from __future__ import annotations

from collections import defaultdict
import math
import statistics
from typing import Any


class PhaseTimingCollector:
    """Buffers per-forward GPU durations keyed by `(mode, batch_size, tokens)`."""

    def __init__(self, max_events: int = 16384) -> None:
        self.max_events = max_events
        self.events: list[dict[str, Any]] = []
        self.moments: dict[str, dict[str, float]] = defaultdict(
            lambda: {"n": 0, "seconds": 0.0, "seconds2": 0.0}
        )
        self.overflow = False
        self.errors: list[str] = []

    def record(self, mode: str, batch_size: int, tokens: int, seconds: float) -> None:
        if not math.isfinite(seconds) or seconds <= 0.0:
            self.errors.append(f"Invalid GPU event duration: {seconds}")
            return
        key = f"{mode.lower()}/{int(batch_size)}/{int(tokens)}"
        m = self.moments[key]
        m["n"] += 1
        m["seconds"] += seconds
        m["seconds2"] += seconds * seconds
        if len(self.events) >= self.max_events:
            self.overflow = True
        else:
            self.events.append(
                {"mode": mode.lower(), "batch_size": int(batch_size), "tokens": int(tokens), "seconds": seconds}
            )

    def reset(self) -> None:
        self.events.clear()
        self.moments.clear()
        self.overflow = False
        self.errors.clear()

    def summary(self) -> dict[str, Any]:
        per_key_ms: dict[str, list[float]] = defaultdict(list)
        for ev in self.events:
            k = f"{ev['mode']}/{ev['batch_size']}/{ev['tokens']}"
            per_key_ms[k].append(float(ev["seconds"]) * 1000.0)

        buckets = {}
        for key, m in sorted(self.moments.items()):
            n = int(m["n"])
            mean = m["seconds"] / n if n else 0.0
            var = max(0.0, (m["seconds2"] / n) - mean * mean) if n > 1 else 0.0
            std = math.sqrt(var)
            cv_pct = (std / mean * 100.0) if mean > 0 else 0.0
            vals = per_key_ms.get(key)
            if vals:
                med_ms = statistics.median(vals)
                if len(vals) >= 10:
                    trim_k = max(1, len(vals) // 10)
                    trimmed = sorted(vals)[trim_k:-trim_k]
                    trim_mean_ms = statistics.mean(trimmed)
                else:
                    trim_mean_ms = mean * 1000.0
            else:
                med_ms = mean * 1000.0
                trim_mean_ms = mean * 1000.0
            buckets[key] = {
                "n": n,
                "mean_ms": mean * 1000.0,
                "median_ms": med_ms,
                "trimmed_mean_ms": trim_mean_ms,
                "std_ms": std * 1000.0,
                "cv_pct": cv_pct,
                "total_s": m["seconds"],
            }
        return {
            "kind": "pure_gpu_phase_timing_v2",
            "total_events": sum(int(m["n"]) for m in self.moments.values()),
            "overflow": self.overflow,
            "errors": list(self.errors),
            "buckets": buckets,
        }


def compute_paired_aba_ratio(
    baseline_before_ms: list[float],
    candidate_ms: list[float],
    baseline_after_ms: list[float],
    *,
    max_cv_pct: float = 2.0,
    max_drift_pct: float = 2.0,
) -> dict[str, Any]:
    """Compute paired A -> B -> A speedup ratio with strict noise & drift gates.

    Returns speedup = mean(baseline_before, baseline_after) / candidate (>1.0 is faster).
    """
    for label, vals in (
        ("baseline_before", baseline_before_ms),
        ("candidate", candidate_ms),
        ("baseline_after", baseline_after_ms),
    ):
        if not vals or any(not math.isfinite(v) or v <= 0 for v in vals):
            raise ValueError(f"Invalid timing samples for {label}")

    def _stats(vals: list[float]) -> dict[str, float]:
        med = statistics.median(vals)
        mean = statistics.mean(vals)
        std = statistics.stdev(vals) if len(vals) > 1 else 0.0
        cv_pct = (std / mean * 100.0) if mean > 0 else 0.0
        return {"median_ms": med, "mean_ms": mean, "std_ms": std, "cv_pct": cv_pct, "n": len(vals)}

    b0 = _stats(baseline_before_ms)
    cand = _stats(candidate_ms)
    b1 = _stats(baseline_after_ms)

    baseline_med = 0.5 * (b0["median_ms"] + b1["median_ms"])
    drift_pct = abs(b1["median_ms"] - b0["median_ms"]) / baseline_med * 100.0
    max_observed_cv_pct = max(b0["cv_pct"], cand["cv_pct"], b1["cv_pct"])
    speedup = baseline_med / cand["median_ms"]

    valid = (max_observed_cv_pct <= max_cv_pct) and (drift_pct <= max_drift_pct)
    return {
        "valid": valid,
        "speedup": speedup,
        "baseline_median_ms": baseline_med,
        "candidate_median_ms": cand["median_ms"],
        "drift_pct": drift_pct,
        "max_cv_pct": max_observed_cv_pct,
        "arms": {"baseline_before": b0, "candidate": cand, "baseline_after": b1},
    }
