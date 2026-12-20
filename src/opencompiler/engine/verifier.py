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


def _align_logprob_maps(ref_map: dict[Any, float], cand_map: dict[Any, float]) -> tuple[list[float], list[float], bool]:
    """Align two `{token_id: logprob}` step-0 maps over their union of keys."""
    if not ref_map or not cand_map:
        raise ValueError("Logprob maps must be non-empty")
    keys = sorted(set(ref_map.keys()) | set(cand_map.keys()), key=str)
    floor = min(min(ref_map.values()), min(cand_map.values())) - 1.0
    ref_vec = [float(ref_map.get(k, floor)) for k in keys]
    cand_vec = [float(cand_map.get(k, floor)) for k in keys]
    ref_top1 = max(ref_map.items(), key=lambda kv: kv[1])[0]
    cand_top1 = max(cand_map.items(), key=lambda kv: kv[1])[0]
    return ref_vec, cand_vec, (str(ref_top1) == str(cand_top1))


def _safe_float(val: float, *, fallback: float = 999.0) -> float:
    return float(val) if math.isfinite(val) else fallback


def verify_logits_panel(
    ref_panel: Sequence[Any],
    cand_panel: Sequence[Any],
    *,
    min_cosine: float = 0.9995,
    max_abs_diff: float = 0.15,
    max_js_div: float = 0.01,
    min_top1_agreement: float | None = None,
) -> dict[str, Any]:
    if len(ref_panel) != len(cand_panel) or not ref_panel:
        raise ValueError("Reference and candidate panels must be non-empty and equal length")
    cosines, diffs, jss = [], [], []
    top1_matches = 0
    all_finite = True
    is_map = isinstance(ref_panel[0], dict)
    for ref_row, cand_row in zip(ref_panel, cand_panel):
        if isinstance(ref_row, dict) and isinstance(cand_row, dict):
            r_vec, c_vec, t1 = _align_logprob_maps(ref_row, cand_row)
            top1_matches += int(t1)
            row_finite = all(math.isfinite(x) for x in r_vec) and all(math.isfinite(x) for x in c_vec)
            if not row_finite:
                all_finite = False
            shared_keys = set(ref_row.keys()) & set(cand_row.keys())
            if shared_keys:
                shared_diff = max(abs(float(ref_row[k]) - float(cand_row[k])) for k in shared_keys)
            else:
                shared_diff = max(abs(a - b) for a, b in zip(r_vec, c_vec))
            cos, _ = cosine_and_max_diff(r_vec, c_vec)
            diff = shared_diff
            js = js_divergence(r_vec, c_vec) if (row_finite and math.isfinite(cos)) else float("inf")
        else:
            cos, diff = cosine_and_max_diff(ref_row, cand_row)
            js = js_divergence(ref_row, cand_row) if math.isfinite(diff) else float("inf")
            if not (math.isfinite(cos) and math.isfinite(diff) and math.isfinite(js)):
                all_finite = False
        cosines.append(_safe_float(cos, fallback=0.0))
        diffs.append(_safe_float(diff, fallback=999.0))
        jss.append(_safe_float(js, fallback=1.0))

    worst_cos = min(cosines)
    worst_diff = max(diffs)
    worst_js = max(jss)
    top1_rate = round(top1_matches / len(ref_panel), 4) if is_map else None
    passed = (
        all_finite
        and worst_cos >= min_cosine
        and worst_diff <= max_abs_diff
        and worst_js <= max_js_div
        and (min_top1_agreement is None or (top1_rate is not None and top1_rate >= min_top1_agreement))
    )
    out: dict[str, Any] = {
        "passed": passed,
        "all_finite": all_finite,
        "cases": len(ref_panel),
        "min_cosine": round(worst_cos, 6),
        "max_abs_diff": round(worst_diff, 6),
        "max_js_div": round(worst_js, 6),
        "thresholds": {
            "min_cosine": min_cosine,
            "max_abs_diff": max_abs_diff,
            "max_js_div": max_js_div,
            **({"min_top1_agreement": min_top1_agreement} if min_top1_agreement is not None else {}),
        },
    }
    if top1_rate is not None:
        out["top1_agreement"] = top1_rate
    return out


def verify_kv_preservation(
    cold_ref_logits: Sequence[Any],
    cold_cand_logits: Sequence[Any],
    cached_ref_logits: Sequence[Any],
    cached_cand_logits: Sequence[Any],
    *,
    min_cosine: float = 0.9995,
    max_abs_diff: float = 0.15,
    max_js_div: float = 0.01,
    min_top1_agreement: float | None = None,
) -> dict[str, Any]:
    """Dual cold + reused-prefix verification to catch silent KV cache contamination."""
    cold = verify_logits_panel(
        cold_ref_logits,
        cold_cand_logits,
        min_cosine=min_cosine,
        max_abs_diff=max_abs_diff,
        max_js_div=max_js_div,
        min_top1_agreement=min_top1_agreement,
    )
    cached = verify_logits_panel(
        cached_ref_logits,
        cached_cand_logits,
        min_cosine=min_cosine,
        max_abs_diff=max_abs_diff,
        max_js_div=max_js_div,
        min_top1_agreement=min_top1_agreement,
    )
    return {
        "passed": cold["passed"] and cached["passed"],
        "cold_check": cold,
        "cached_prefix_check": cached,
    }


def verify_hidden_state_panel(
    ref_panel: Sequence[Sequence[float]],
    cand_panel: Sequence[Sequence[float]],
    *,
    min_cosine: float = 0.995,
    max_rel_l2: float = 0.08,
) -> dict[str, Any]:
    """Compare last-layer hidden-state probes directly (eliminates truncated-layer lm_head noise on Fast Tier)."""
    if len(ref_panel) != len(cand_panel) or not ref_panel:
        return {"passed": False, "error": "Empty or mismatched hidden-state panels", "cases": 0}
    cosines: list[float] = []
    rel_l2s: list[float] = []
    all_finite = True
    for ref_row, cand_row in zip(ref_panel, cand_panel):
        if len(ref_row) != len(cand_row) or not ref_row:
            return {"passed": False, "error": "Mismatched hidden-state vector width", "cases": len(ref_panel)}
        row_fin = all(math.isfinite(x) for x in ref_row) and all(math.isfinite(x) for x in cand_row)
        if not row_fin:
            all_finite = False
            cosines.append(0.0)
            rel_l2s.append(999.0)
            continue
        cos, _ = cosine_and_max_diff(ref_row, cand_row)
        diff_sq = sum((a - b) * (a - b) for a, b in zip(ref_row, cand_row))
        ref_sq = sum(a * a for a in ref_row)
        rel_l2 = math.sqrt(diff_sq) / max(1e-8, math.sqrt(ref_sq))
        cosines.append(_safe_float(cos, fallback=0.0))
        rel_l2s.append(_safe_float(rel_l2, fallback=999.0))

    worst_cos = min(cosines)
    worst_rel_l2 = max(rel_l2s)
    passed = all_finite and worst_cos >= min_cosine and worst_rel_l2 <= max_rel_l2
    return {
        "passed": passed,
        "all_finite": all_finite,
        "cases": len(ref_panel),
        "min_cosine": round(worst_cos, 6),
        "max_rel_l2": round(worst_rel_l2, 6),
        "thresholds": {"min_cosine": min_cosine, "max_rel_l2": max_rel_l2},
    }
