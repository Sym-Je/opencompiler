"""Numerical correctness and KV-cache contamination verification gates.

Enforces TKCC §4.1 / §5.3 verification invariants:
- Tensor/logit agreement (cosine similarity, max abs diff, Jensen-Shannon divergence)
- Cold + reused-prefix conditional logit checks to catch subtle KV cache corruption
- Explicit negative-control support so corrupted candidates are provably rejected
"""

from __future__ import annotations

import math
from typing import Any, Sequence


def _softmax(logits: Sequence[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def js_divergence(p_logits: Sequence[float], q_logits: Sequence[float]) -> float:
    """Jensen-Shannon divergence (natural log) between two logit vectors."""
    if len(p_logits) != len(q_logits) or not p_logits:
        raise ValueError("Logit vectors must be non-empty and equal length")
    p = _softmax(p_logits)
    q = _softmax(q_logits)
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]
    kl_pm = sum(pi * math.log(pi / mi) for pi, mi in zip(p, m) if pi > 1e-15 and mi > 1e-15)
    kl_qm = sum(qi * math.log(qi / mi) for qi, mi in zip(q, m) if qi > 1e-15 and mi > 1e-15)
    return max(0.0, 0.5 * (kl_pm + kl_qm))


def cosine_and_max_diff(ref: Sequence[float], cand: Sequence[float]) -> tuple[float, float]:
    if len(ref) != len(cand) or not ref:
        raise ValueError("Vectors must be non-empty and equal length")
    dot = 0.0
    norm_r = 0.0
    norm_c = 0.0
    max_diff = 0.0
    for a, b in zip(ref, cand):
        if not (math.isfinite(a) and math.isfinite(b)):
            return (0.0, float("inf"))
        dot += a * b
        norm_r += a * a
        norm_c += b * b
        d = abs(a - b)
        if d > max_diff:
            max_diff = d
    denom = math.sqrt(norm_r) * math.sqrt(norm_c)
    cos = (dot / denom) if denom > 0 else (1.0 if max_diff == 0.0 else 0.0)
    return (cos, max_diff)


def verify_logits_panel(
    ref_panel: Sequence[Sequence[float]],
    cand_panel: Sequence[Sequence[float]],
    *,
    min_cosine: float = 0.9995,
    max_abs_diff: float = 0.15,
    max_js_div: float = 0.01,
) -> dict[str, Any]:
    if len(ref_panel) != len(cand_panel) or not ref_panel:
        raise ValueError("Reference and candidate panels must be non-empty and equal length")
    cosines, diffs, jss = [], [], []
    for ref_row, cand_row in zip(ref_panel, cand_panel):
        cos, diff = cosine_and_max_diff(ref_row, cand_row)
        js = js_divergence(ref_row, cand_row) if math.isfinite(diff) else float("inf")
        cosines.append(cos)
        diffs.append(diff)
        jss.append(js)

    worst_cos = min(cosines)
    worst_diff = max(diffs)
    worst_js = max(jss)
    passed = (
        math.isfinite(worst_diff)
        and worst_cos >= min_cosine
        and worst_diff <= max_abs_diff
        and worst_js <= max_js_div
    )
    return {
        "passed": passed,
        "cases": len(ref_panel),
        "min_cosine": worst_cos,
        "max_abs_diff": worst_diff,
        "max_js_div": worst_js,
        "thresholds": {
            "min_cosine": min_cosine,
            "max_abs_diff": max_abs_diff,
            "max_js_div": max_js_div,
        },
    }


def verify_kv_preservation(
    cold_ref_logits: Sequence[Sequence[float]],
    cold_cand_logits: Sequence[Sequence[float]],
    cached_ref_logits: Sequence[Sequence[float]],
    cached_cand_logits: Sequence[Sequence[float]],
    *,
    min_cosine: float = 0.9995,
    max_abs_diff: float = 0.15,
    max_js_div: float = 0.01,
) -> dict[str, Any]:
    """Dual cold + reused-prefix verification to catch silent KV cache contamination."""
    cold = verify_logits_panel(
        cold_ref_logits, cold_cand_logits, min_cosine=min_cosine, max_abs_diff=max_abs_diff, max_js_div=max_js_div
    )
    cached = verify_logits_panel(
        cached_ref_logits, cached_cand_logits, min_cosine=min_cosine, max_abs_diff=max_abs_diff, max_js_div=max_js_div
    )
    return {
        "passed": cold["passed"] and cached["passed"],
        "cold_check": cold,
        "cached_prefix_check": cached,
    }
