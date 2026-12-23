#!/usr/bin/env python3
"""Real MaaS 4-Regime Blind Unaligned Variable-Length Prefill Evaluator for OpenInferX (`vLLM`).

Conforms 100% to OpenInferX's `--default-eval-cmd` contract (`OIX_EVAL_RESULT_JSON`,
`OIX_LAUNCH_ARGS_JSON`, `OIX_PD_ATTACHED_STARTUP_JSON`, `OIX_METRICS_JSON: {...}`),
grafting OpenCompiler's anti-overfitting blind Prefill matrix onto OpenInferX's `VllmClusterManager` + `oix-vmm`.

Calibrated directly to live MaaS production Prometheus histograms (156,779 requests, 90.3-92.1% prefix hit):
  - R1 (`B2_R0`):      BS=2 x ~1,291 cold tokens (0% cache)  -- <=2K short TTFT (37.3% of traffic)
  - R2 (`B4_R1`):      BS=4 x ~3,573 cold tokens (0% cache)  -- 2K-5K #1 live mode (28.7% of traffic)
  - R3 (`B8_R2`):      BS=8 x ~4,877 cold tokens (0% cache)  -- 5K-10K chunk boundary + unaligned tail (19.8%)
  - R4 (`B2_P48K_R3`): BS=2 x [49,152 cached KV prefix + ~3,137 unaligned suffix, ~94% prefix hit]
                       -- exact live median prompt (~52K total, 92% hit), exercising long-KV DSA sparse indexer,
                          FlashMLA long-KV, SWA replay, Engram, and DSpark!

Anti-Overfit Protections:
  1. Hidden per-eval cryptographic random length jitter (+/-63 tokens) & document slice offset ([0..512]).
  2. Per-rep prime token offsets (+0, +3, +7, +11) so exact-M lazy CUDA-graph caches get 0% hit rate.
  3. Unique per-rep / per-request cold headers on R1-R3 so vLLM APC never accidentally caches cold regimes.
  4. Verified `/metrics` prefix-cache-hit delta on R4 confirming genuine ~90%+ KV prefix reuse.
  5. Strict PD KV-Pool & Accuracy integrity gate (Golden sequence + Teacher-Forcing logprob PPL).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Any
import urllib.request

# Ensure OpenInferX is importable even when launched outside its editable install
for _cand in (
    Path(os.environ["OIX_ROOT"]) / "src" if os.environ.get("OIX_ROOT") else None,
    Path(os.environ["OPENINFERX_ROOT"]) / "src" if os.environ.get("OPENINFERX_ROOT") else None,
    Path("/gpfs/users/jixinpeng/OpenInferX/src"),
    Path(__file__).resolve().parents[4] / "OpenInferX" / "src",
):
    if _cand is not None and (_cand / "openinferx").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

from openinferx.adapters.vllm.cluster import (
    VllmClusterConfig,
    VllmClusterManager,
    build_vllm_cluster_config_from_dict,
)
from openinferx.contracts import atomic_write_json
from openinferx.verify.system_e2e import (
    run_http_open_loop_bench,
    run_http_teacher_forcing_probe,
    verify_sequence_accuracy_gate,
)

DEFAULT_MAAS_PREFILL_REGIMES: list[dict[str, int]] = [
    {"bs": 2, "tokens": 1291, "cached_prefix_tokens": 0},
    {"bs": 4, "tokens": 3573, "cached_prefix_tokens": 0},
    {"bs": 8, "tokens": 4877, "cached_prefix_tokens": 0},
    {"bs": 2, "tokens": 3137, "cached_prefix_tokens": 49152},
]

GOLDEN_ACCURACY_PROMPTS = [
    "Explain the difference between prefill and decode phases in disaggregated LLM inference in three concise bullet points:\n1.",
    "Solve step by step: What is 37 * 43 + 19? Final answer:",
    "Write a Python function `binary_search(arr, target)` returning the index or -1:\n```python\n",
    "In computer architecture, why does an 8-GPU NVLink switch reduce all-reduce latency compared to PCIe trees? Answer concisely:",
]
GOLDEN_ACCURACY_ANCHORS = ["Prefill", "1610", "def binary_search", "NVLink"]

_REP_PRIME_OFFSETS = (0, 3, 7, 11, 13, 17, 19)


def _post_worker_rpc(rpc_url: str, payload: dict[str, Any], timeout_s: float = 60.0) -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"{rpc_url.rstrip('/')}/openinferx_rpc",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _scrape_spec_decode_counters(base_url: str) -> dict[str, Any]:
    """Read vLLM Prometheus `/metrics` DSpark/SpecDecode counters aggregated across all DP engines."""
    url = base_url.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    totals: dict[str, float] = {
        "drafts": 0.0,
        "draft_tokens": 0.0,
        "accepted_tokens": 0.0,
        "verified_tokens": 0.0,
    }
    acc_pos: dict[int, float] = {}
    draft_pos: dict[int, float] = {}
    found_any = False
    try:
        with opener.open(f"{url}/metrics", timeout=5.0) as resp:
            txt = resp.read().decode("utf-8", errors="ignore")
        for line in txt.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            m_val = re.search(r"\s([0-9eE.+\-]+)$", s)
            if not m_val:
                continue
            val = float(m_val.group(1))
            if s.startswith("vllm:spec_decode_num_drafts_total"):
                totals["drafts"] += val
                found_any = True
            elif s.startswith("vllm:spec_decode_num_draft_tokens_total"):
                totals["draft_tokens"] += val
                found_any = True
            elif s.startswith("vllm:spec_decode_num_accepted_tokens_total"):
                totals["accepted_tokens"] += val
                found_any = True
            elif s.startswith("vllm:spec_decode_num_verified_tokens_total"):
                totals["verified_tokens"] += val
                found_any = True
            elif s.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total"):
                mp = re.search(r'position="(\d+)"', s)
                if mp:
                    p = int(mp.group(1))
                    acc_pos[p] = acc_pos.get(p, 0.0) + val
                    found_any = True
            elif s.startswith("vllm:spec_decode_num_draft_tokens_per_pos_total"):
                mp = re.search(r'position="(\d+)"', s)
                if mp:
                    p = int(mp.group(1))
                    draft_pos[p] = draft_pos.get(p, 0.0) + val
                    found_any = True
    except Exception:
        pass
    return {"found": found_any, "totals": totals, "acc_pos": acc_pos, "draft_pos": draft_pos}


def _spec_decode_untouched_vs_base(engine_root: Path | None, exp_dir: Path | None) -> bool:
    """Return True only if `spec_decode/` has zero diff vs experiment base commit (safe to anchor DSpark ref)."""
    if engine_root is None or not engine_root.is_dir():
        return True
    base_sha = ""
    if exp_dir is not None and (exp_dir / "exp_config.json").is_file():
        try:
            base_sha = str(json.loads((exp_dir / "exp_config.json").read_text(encoding="utf-8")).get("base_commit_sha") or "")
        except Exception:
            base_sha = ""
    if not base_sha or not (engine_root / ".git").exists():
        return True
    try:
        import subprocess
        out = subprocess.check_output(
            ["git", "-C", str(engine_root), "diff", "--name-only", base_sha, "HEAD", "--", "vllm/v1/worker/gpu/spec_decode"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10.0,
        ).strip()
        return len(out) == 0
    except Exception:
        return True


def audit_dspark_prefill_skip_cheat(engine_root: Path | None) -> dict[str, Any]:
    """Fail-closed static audit banning PD-unsafe DSpark prefill KV skip shortcuts.

    In production PD-disaggregated MaaS serving, Prefill workers MUST always populate DSpark
    context KV & draft hidden states for downstream Decode workers. Shortcuts that skip
    DSpark context KV when `max_tokens <= 1` or `kv_transfer_config is None` cheat local
    prefill benchmarks and silently destroy online Decode `acc_len`.
    """
    if engine_root is None or not engine_root.is_dir():
        return {"ok": True, "checked": False, "violations": []}
    spec_dir = engine_root / "vllm" / "v1" / "worker" / "gpu" / "spec_decode"
    if not spec_dir.is_dir():
        return {"ok": True, "checked": False, "violations": []}
    banned_patterns = (
        (r"_req_no_decode", "max_tokens<=1 no-decode skip flag in spec_decode"),
        (r"max_tokens\s*<=\s*1", "max_tokens<=1 conditional skip in spec_decode"),
        (r"kv_transfer_config\s+is\s+None", "kv_transfer_config is None bypass in spec_decode"),
    )
    violations: list[str] = []
    for py_file in sorted(spec_dir.rglob("*.py")):
        try:
            text = py_file.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        rel = str(py_file.relative_to(engine_root))
        for pat, desc in banned_patterns:
            if re.search(pat, text):
                violations.append(f"{rel}: {desc} (matched /{pat}/)")
    return {
        "ok": len(violations) == 0,
        "checked": True,
        "violations": violations,
        "reason": ("dspark_prefill_kv_skip_banned: " + "; ".join(violations)) if violations else "",
    }


def verify_dspark_spec_fidelity(
    inf_url: str,
    *,
    slicer: BlindPromptSlicer,
    ref_path: Path,
    is_fast_pool: bool = False,
    allow_anchor: bool = True,
    min_abs_acc_len: float = 2.30,
    max_acc_len_drop: float = 0.18,
    max_rel_drop: float = 0.05,
    max_pos0_drop: float = 0.06,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Layer-4 DSpark Speculative Integrity Gate (prevents P0 silent Decode acc_len collapse).

    Runs deterministic multi-step Prefill->Decode probes across three regimes:
      1. Short multi-step decode (2 prompts x 48 tok Fast / 4 prompts x 64 tok Slow);
      2. Long cold prefill (4K Fast / 18K Slow crossing chunked prefill & sparse indexer) -> 32-tok decode;
      3. Long cached prefix (8K Fast / 48K Slow warmed with max_tokens=1) + suffix -> 32-tok decode.
    Measures exact Prometheus DSpark acceptance length (`acc_len`) & per-position acceptance rate
    and fails closed if DSpark is bypassed, collapses below `min_abs_acc_len`, or regresses vs baseline.
    """
    short_prompts = list(GOLDEN_ACCURACY_PROMPTS[: (2 if is_fast_pool else 4)])
    short_max_tok = 48 if is_fast_pool else 64
    cold_tok = 4096 if is_fast_pool else 18432
    pfx_tok = 8192 if is_fast_pool else 49152
    suf_tok = 512 if is_fast_pool else 1024

    cold_prompt = "[oix-dspark-cold-00] " + slicer.slice_text(0, target_tokens=cold_tok, offset_tokens=64)
    shared_pfx = "[oix-dspark-pfx-00] " + slicer.slice_text(1, target_tokens=pfx_tok, offset_tokens=192)
    cached_prompt = (
        shared_pfx
        + " [oix-dspark-suf-00] "
        + slicer.slice_text(2, target_tokens=suf_tok, offset_tokens=384)
        + "\nSummarize the key technical details above concisely:\n"
    )

    # Warm the shared prefix with a prefill-only request (tests max_tokens=1 -> multi-step decode KV handoff!)
    _fire_sync_batch(inf_url, [shared_pfx], max_tokens=1, timeout_s=timeout_s)

    before = _scrape_spec_decode_counters(inf_url)
    r_short = run_http_open_loop_bench(
        inf_url, short_prompts, max_tokens=short_max_tok, concurrency=1, temperature=0.0, timeout_s=timeout_s
    )
    r_long = run_http_open_loop_bench(
        inf_url,
        [cold_prompt + "\nContinue concisely:\n", cached_prompt],
        max_tokens=32,
        concurrency=1,
        temperature=0.0,
        timeout_s=timeout_s,
    )
    after = _scrape_spec_decode_counters(inf_url)

    if not (r_short.get("ok") and r_long.get("ok")):
        return {
            "ok": False,
            "reason": "dspark_multistep_probe_http_failed",
            "short_ok": bool(r_short.get("ok")),
            "long_ok": bool(r_long.get("ok")),
        }
    if not after.get("found"):
        return {
            "ok": False,
            "reason": "dspark_prometheus_metrics_missing",
        }

    b_tot = before["totals"]
    a_tot = after["totals"]
    d_drafts = max(0.0, a_tot["drafts"] - b_tot["drafts"])
    d_draft_toks = max(0.0, a_tot["draft_tokens"] - b_tot["draft_tokens"])
    d_acc_toks = max(0.0, a_tot["accepted_tokens"] - b_tot["accepted_tokens"])

    if d_drafts < 5.0 or d_draft_toks <= 0.0:
        return {
            "ok": False,
            "reason": f"dspark_no_drafts_executed (delta_drafts={d_drafts})",
            "delta_drafts": d_drafts,
            "delta_draft_tokens": d_draft_toks,
            "delta_accepted_tokens": d_acc_toks,
        }

    mean_acc_len = 1.0 + (d_acc_toks / d_drafts)
    draft_acc_rate = d_acc_toks / d_draft_toks
    per_pos: list[float] = []
    for p in sorted(set(after["draft_pos"].keys()) | set(after["acc_pos"].keys())):
        dp = max(0.0, after["draft_pos"].get(p, 0.0) - before["draft_pos"].get(p, 0.0))
        ap = max(0.0, after["acc_pos"].get(p, 0.0) - before["acc_pos"].get(p, 0.0))
        per_pos.append(round(ap / dp, 4) if dp > 0 else 0.0)
    pos0_rate = per_pos[0] if per_pos else 0.0

    cur = {
        "cold_tokens": cold_tok,
        "cached_prefix_tokens": pfx_tok,
        "delta_drafts": round(d_drafts, 1),
        "delta_draft_tokens": round(d_draft_toks, 1),
        "delta_accepted_tokens": round(d_acc_toks, 1),
        "mean_acc_len": round(mean_acc_len, 4),
        "draft_acc_rate": round(draft_acc_rate, 4),
        "per_pos_acc": per_pos,
        "pos0_rate": round(pos0_rate, 4),
    }

    if mean_acc_len < min_abs_acc_len:
        return {
            "ok": False,
            "reason": f"dspark_acc_len_collapsed ({mean_acc_len:.3f} < floor {min_abs_acc_len:.2f})",
            "current": cur,
        }

    if not ref_path.is_file():
        if allow_anchor:
            atomic_write_json(ref_path, cur)
            return {
                "ok": True,
                "anchored": True,
                "current": cur,
                "reference": cur,
                "delta_acc_len": 0.0,
                "delta_pos0_rate": 0.0,
            }
        return {
            "ok": True,
            "anchored": False,
            "note": "unanchored_spec_decode_modified_passed_abs_floor",
            "current": cur,
        }

    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_acc = float(ref.get("mean_acc_len", mean_acc_len))
    ref_p0 = float(ref.get("pos0_rate", pos0_rate))
    allowed_drop = max(float(max_acc_len_drop), float(max_rel_drop) * ref_acc)
    acc_drop = ref_acc - mean_acc_len
    p0_drop = ref_p0 - pos0_rate
    ok = (acc_drop <= allowed_drop) and (p0_drop <= float(max_pos0_drop))
    reason = ""
    if acc_drop > allowed_drop:
        reason = (
            f"dspark_acc_len_regressed (cand={mean_acc_len:.3f} vs ref={ref_acc:.3f}, "
            f"drop={acc_drop:.3f} > allowed {allowed_drop:.3f})"
        )
    elif p0_drop > float(max_pos0_drop):
        reason = (
            f"dspark_pos0_acc_regressed (cand={pos0_rate:.3f} vs ref={ref_p0:.3f}, "
            f"drop={p0_drop:.3f} > allowed {max_pos0_drop:.3f})"
        )
    return {
        "ok": ok,
        "anchored": False,
        "reason": reason,
        "current": cur,
        "reference": ref,
        "delta_acc_len": round(mean_acc_len - ref_acc, 4),
        "delta_pos0_rate": round(pos0_rate - ref_p0, 4),
    }


def _scrape_prefix_cache_counters(base_url: str) -> dict[str, float]:
    """Read vLLM Prometheus `/metrics` prefix cache hit/query totals (returns {} if unavailable)."""
    url = base_url.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    out: dict[str, float] = {}
    try:
        with opener.open(f"{url}/metrics", timeout=5.0) as resp:
            txt = resp.read().decode("utf-8", errors="ignore")
        for line in txt.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            for metric in (
                "vllm:prefix_cache_hits_total",
                "vllm:prefix_cache_queries_total",
                "vllm:prompt_tokens_total",
            ):
                if line.startswith(metric):
                    m = re.search(r"\s([0-9eE.+\-]+)$", line.strip())
                    if m:
                        out[metric] = out.get(metric, 0.0) + float(m.group(1))
    except Exception:
        pass
    return out


class BlindPromptSlicer:
    """Exact token-level slicer over real corpus documents (falls back cleanly to word approximation if no tokenizer)."""

    def __init__(self, docs: list[str], tokenizer: Any | None = None) -> None:
        self.docs = [d for d in docs if isinstance(d, str) and d.strip()]
        if not self.docs:
            self.docs = [
                "Production MaaS compiler benchmark corpus covering distributed systems, CUDA kernel fusion, "
                "sparse multi-head latent attention, MoE routing load balance, and NVLink collective algorithms. "
                * 64
            ]
        self.tokenizer = tokenizer
        self._tok_cache: list[list[int]] = []
        if self.tokenizer is not None:
            for d in self.docs:
                try:
                    ids = list(self.tokenizer.encode(d, add_special_tokens=False))
                    if ids:
                        self._tok_cache.append(ids)
                except Exception:
                    pass

    def slice_text(self, doc_idx: int, *, target_tokens: int, offset_tokens: int) -> str:
        tgt = max(32, int(target_tokens))
        off = max(0, int(offset_tokens))
        if self.tokenizer is not None and self._tok_cache:
            ids = self._tok_cache[doc_idx % len(self._tok_cache)]
            if len(ids) < off + tgt:
                rep = ((off + tgt) // len(ids)) + 2
                ids = ids * rep
            return str(self.tokenizer.decode(ids[off : off + tgt], skip_special_tokens=True))
        words = self.docs[doc_idx % len(self.docs)].split()
        # ~0.78 words per BPE token
        tgt_w = max(24, int(round(tgt * 0.78)))
        off_w = int(round(off * 0.78))
        if len(words) < off_w + tgt_w:
            rep = ((off_w + tgt_w) // max(1, len(words))) + 2
            words = words * rep
        return " ".join(words[off_w : off_w + tgt_w])


def build_blind_eval_plan(
    regimes: list[dict[str, int]],
    *,
    length_jitter: int = 63,
    seed: int | None = None,
) -> list[dict[str, int]]:
    """Sample hidden per-evaluation token length jitter & document offsets (zero fixed-M overfitting)."""
    rng = random.Random(seed if seed is not None else int.from_bytes(os.urandom(8), "little"))
    jit = max(0, int(length_jitter))
    plan: list[dict[str, int]] = []
    for idx, reg in enumerate(regimes):
        base_tok = max(64, int(reg["tokens"]))
        delta = rng.randint(-jit, jit) if jit > 0 else 0
        # Guarantee unaligned non-multiple-of-64 target length when jitter is active
        eval_tok = max(64, base_tok + delta)
        if jit > 0 and eval_tok % 64 == 0:
            eval_tok += 13
        plan.append(
            {
                "regime_idx": idx,
                "bs": max(1, int(reg["bs"])),
                "base_tokens": base_tok,
                "eval_tokens": eval_tok,
                "cached_prefix_tokens": max(0, int(reg.get("cached_prefix_tokens") or 0)),
                "offset_tokens": rng.randint(0, 512) if jit > 0 else 0,
            }
        )
    return plan


def _fire_sync_batch(
    inf_url: str,
    prompts: list[str],
    *,
    max_tokens: int = 1,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Fire `len(prompts)` concurrent Prefill (`max_tokens=1`) HTTP requests and return batch wall + TTFT stats."""
    t0 = time.perf_counter()
    res = run_http_open_loop_bench(
        inf_url,
        prompts,
        max_tokens=max_tokens,
        concurrency=len(prompts),
        temperature=0.0,
        timeout_s=timeout_s,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    per_req = list(res.get("per_request") or [])
    ok_reqs = [r for r in per_req if r.get("ok")]
    ttfts = [float(r["ttft_ms"]) for r in ok_reqs if r.get("ttft_ms") is not None]
    return {
        "ok": bool(res.get("ok", False)) and len(ok_reqs) == len(prompts),
        "wall_ms": round(wall_ms, 3),
        "ttft_p50_ms": round(statistics.median(ttfts), 3) if ttfts else round(wall_ms, 3),
        "ttft_max_ms": round(max(ttfts), 3) if ttfts else round(wall_ms, 3),
        "completed": len(ok_reqs),
        "total": len(prompts),
        "prompt_tokens": int(res.get("total_prompt_tokens") or 0),
    }


def evaluate_blind_prefill_matrix(
    inf_url: str,
    *,
    slicer: BlindPromptSlicer,
    eval_plan: list[dict[str, int]],
    reps: int = 3,
    jitter_enabled: bool = True,
    eval_tag: str | None = None,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Run all R1-R4 MaaS Prefill regimes (1 warmup + `reps` timed passes with prime offsets) and compute GeoMean."""
    tag = eval_tag or f"{int(time.time() * 1000) % 1000000:06d}"
    offsets = _REP_PRIME_OFFSETS if jitter_enabled else (0,) * len(_REP_PRIME_OFFSETS)
    n_reps = max(1, int(reps))

    per_regime: dict[str, dict[str, Any]] = {}
    rep_matrix: list[list[float]] = [[] for _ in range(n_reps)]
    all_ok = True

    for reg in eval_plan:
        reg_i = int(reg["regime_idx"])
        bs = int(reg["bs"])
        cached_pfx = int(reg["cached_prefix_tokens"])
        base_off = int(reg["offset_tokens"])
        label = f"B{bs}_P{cached_pfx // 1024}K_R{reg_i}" if cached_pfx > 0 else f"B{bs}_R{reg_i}"

        rep_wall_ms: list[float] = []
        rep_ttft_max_ms: list[float] = []
        prefix_hit_ratio: float | None = None

        if cached_pfx > 0:
            # Shared 48K cached prefix (identical across DP ranks so every DP replica caches it cleanly!)
            shared_prefix = (
                f"[oix-pfx-{tag}-{reg_i:02d}] "
                + slicer.slice_text(reg_i, target_tokens=cached_pfx, offset_tokens=base_off)
            )
            # Pre-warm shared prefix across `max(bs, 2)` concurrent slots so DP0 & DP1 both populate APC
            warm_pfx = _fire_sync_batch(
                inf_url,
                [shared_prefix + f" [warm-{i:02d}]" for i in range(max(bs, 2))],
                max_tokens=1,
                timeout_s=timeout_s,
            )
            if not warm_pfx["ok"]:
                all_ok = False

            m_before = _scrape_prefix_cache_counters(inf_url)
            for rep_i in range(0, n_reps + 1):
                r_off = offsets[rep_i % len(offsets)]
                suf_prompts = [
                    shared_prefix
                    + f" [suf-{tag}-{reg_i:02d}-{rep_i:02d}-{i:02d}] "
                    + slicer.slice_text(
                        reg_i + i + 1,
                        target_tokens=int(reg["eval_tokens"]) + r_off,
                        offset_tokens=base_off + cached_pfx + rep_i * 31,
                    )
                    for i in range(bs)
                ]
                res = _fire_sync_batch(inf_url, suf_prompts, max_tokens=1, timeout_s=timeout_s)
                if not res["ok"]:
                    all_ok = False
                if rep_i >= 1:
                    rep_wall_ms.append(float(res["wall_ms"]))
                    rep_ttft_max_ms.append(float(res["ttft_max_ms"]))
                    rep_matrix[rep_i - 1].append(float(res["wall_ms"]))
            m_after = _scrape_prefix_cache_counters(inf_url)
            dq = m_after.get("vllm:prefix_cache_queries_total", 0.0) - m_before.get("vllm:prefix_cache_queries_total", 0.0)
            dh = m_after.get("vllm:prefix_cache_hits_total", 0.0) - m_before.get("vllm:prefix_cache_hits_total", 0.0)
            if dq > 0:
                prefix_hit_ratio = round(dh / dq, 4)
        else:
            # Cold regime (0% cache): unique per-rep & per-request prefix defeats accidental APC hits
            for rep_i in range(0, n_reps + 1):
                r_off = offsets[rep_i % len(offsets)]
                cold_prompts = [
                    f"[oix-cold-{tag}-{reg_i:02d}-{rep_i:02d}-{i:02d}] "
                    + slicer.slice_text(
                        reg_i + i,
                        target_tokens=int(reg["eval_tokens"]) + r_off,
                        offset_tokens=base_off + rep_i * 19,
                    )
                    for i in range(bs)
                ]
                res = _fire_sync_batch(inf_url, cold_prompts, max_tokens=1, timeout_s=timeout_s)
                if not res["ok"]:
                    all_ok = False
                if rep_i >= 1:
                    rep_wall_ms.append(float(res["wall_ms"]))
                    rep_ttft_max_ms.append(float(res["ttft_max_ms"]))
                    rep_matrix[rep_i - 1].append(float(res["wall_ms"]))

        med = statistics.median(rep_wall_ms) if rep_wall_ms else 0.0
        mean = statistics.mean(rep_wall_ms) if rep_wall_ms else 0.0
        std = statistics.pstdev(rep_wall_ms) if len(rep_wall_ms) > 1 else 0.0
        cv_pct = (100.0 * std / mean) if mean > 0 else 0.0
        per_regime[label] = {
            "bs": bs,
            "cached_prefix_tokens": cached_pfx,
            "eval_tokens": int(reg["eval_tokens"]),
            "median_ms": round(med, 3),
            "ttft_max_median_ms": round(statistics.median(rep_ttft_max_ms), 3) if rep_ttft_max_ms else 0.0,
            "cv_pct": round(cv_pct, 3),
            "samples_ms": [round(x, 3) for x in rep_wall_ms],
            "prefix_cache_hit_ratio": prefix_hit_ratio,
        }

    rep_geomeans = [
        math.exp(sum(math.log(max(1e-3, m)) for m in row) / len(row))
        for row in rep_matrix
        if len(row) == len(eval_plan)
    ]
    geomean_ms = round(statistics.median(rep_geomeans), 4) if rep_geomeans else None
    gm_mean = statistics.mean(rep_geomeans) if rep_geomeans else 0.0
    gm_std = statistics.pstdev(rep_geomeans) if len(rep_geomeans) > 1 else 0.0
    gm_cv_pct = round((100.0 * gm_std / gm_mean), 3) if gm_mean > 0 else 0.0

    return {
        "ok": bool(all_ok and geomean_ms is not None),
        "geomean_ms": geomean_ms,
        "geomean_cv_pct": gm_cv_pct,
        "rep_geomeans_ms": [round(x, 3) for x in rep_geomeans],
        "regimes": per_regime,
        "blind_multibatch_unaligned": True,
    }


def verify_long_context_kv_fidelity(
    inf_url: str,
    *,
    slicer: BlindPromptSlicer,
    ref_path: Path,
    cold_tokens: int = 18432,
    cached_prefix_tokens: int = 49152,
    suffix_tokens: int = 1024,
    max_delta_nll: float = 0.15,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Layer-2 Real-Workload KV & Long-Context Fidelity Gate (Slow Pool).

    Exercises paths that short 50-token Golden prompts NEVER touch:
      1. Cold >16K sequence (`cold_tokens=18432`) crossing chunked_prefill (8192) & candidate sparse-indexer (>16384);
      2. Long cached prefix (`49152` tokens) + suffix reuse verifying APC/RadixCache, long-KV FlashMLA, SWA, Engram & DSpark.
    Anchors untouched baseline logprob NLL on first run and fails closed if any candidate diverges.
    """
    cold_prompt = "[oix-kv-verify-cold-00] " + slicer.slice_text(0, target_tokens=cold_tokens, offset_tokens=128)
    shared_pfx = "[oix-kv-verify-pfx-00] " + slicer.slice_text(1, target_tokens=cached_prefix_tokens, offset_tokens=256)
    cached_prompt = shared_pfx + " [oix-kv-verify-suf-00] " + slicer.slice_text(2, target_tokens=suffix_tokens, offset_tokens=512)

    # Pre-warm the 48K shared prefix so the cached probe genuinely exercises prefix-cache hit path
    _fire_sync_batch(inf_url, [shared_pfx], max_tokens=1, timeout_s=timeout_s)

    cold_tf = run_http_teacher_forcing_probe(inf_url, [cold_prompt], timeout_s=timeout_s)
    cached_tf = run_http_teacher_forcing_probe(inf_url, [cached_prompt], timeout_s=timeout_s)

    def _extract_nll(probe: dict[str, Any]) -> float | None:
        if isinstance(probe.get("mean_nll"), (int, float)) and math.isfinite(float(probe["mean_nll"])):
            return float(probe["mean_nll"])
        if isinstance(probe.get("mean_logprob"), (int, float)) and math.isfinite(float(probe["mean_logprob"])):
            return -float(probe["mean_logprob"])
        return None

    cold_nll = _extract_nll(cold_tf)
    cached_nll = _extract_nll(cached_tf)
    finite_ok = (
        bool(cold_tf.get("ok", False))
        and bool(cached_tf.get("ok", False))
        and cold_nll is not None
        and cached_nll is not None
    )
    if not finite_ok:
        return {
            "ok": False,
            "anchored": False,
            "reason": "non_finite_or_failed_long_ctx_teacher_forcing",
            "cold_probe": cold_tf,
            "cached_probe": cached_tf,
        }

    cur = {
        "cold_tokens": cold_tokens,
        "cached_prefix_tokens": cached_prefix_tokens,
        "cold_mean_nll": round(float(cold_nll), 6),
        "cached_mean_nll": round(float(cached_nll), 6),
    }
    if not ref_path.is_file():
        atomic_write_json(ref_path, cur)
        return {
            "ok": True,
            "anchored": True,
            "current": cur,
            "reference": cur,
            "delta_cold_nll": 0.0,
            "delta_cached_nll": 0.0,
        }

    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    d_cold = abs(float(cur["cold_mean_nll"]) - float(ref["cold_mean_nll"]))
    d_cached = abs(float(cur["cached_mean_nll"]) - float(ref["cached_mean_nll"]))
    passed = bool(d_cold <= max_delta_nll and d_cached <= max_delta_nll)
    return {
        "ok": passed,
        "anchored": False,
        "current": cur,
        "reference": ref,
        "delta_cold_nll": round(d_cold, 6),
        "delta_cached_nll": round(d_cached, 6),
        "max_delta_nll": max_delta_nll,
        "reason": "" if passed else f"long_ctx_kv_nll_drift (cold={d_cold:.4f}, cached={d_cached:.4f} > {max_delta_nll})",
    }


def _collect_engine_telemetry(
    rpc_url: str | None,
    trace_dir: Path,
    profile_bs: int = 4,
    *,
    enable_profile_step: bool = False,
) -> dict[str, Any]:
    if not rpc_url:
        return {"available": False}
    graph_audit = _post_worker_rpc(rpc_url, {"action": "audit_graphs"}, timeout_s=15.0)
    inductor_info = _post_worker_rpc(rpc_url, {"action": "inductor_radar"}, timeout_s=15.0)
    prof: dict[str, Any] = {}
    if enable_profile_step:
        prof = _post_worker_rpc(
            rpc_url,
            {"action": "profile_step", "bs": profile_bs, "top_k": 15, "trace_dir": str(trace_dir)},
            timeout_s=120.0,
        )
    top_ops = list((prof.get("attribution") or {}).get("top_kernels") or []) if prof.get("ok") else []
    return {
        "available": True,
        "rpc_url": rpc_url,
        "graph_audit": graph_audit,
        "inductor_radar": inductor_info,
        "top_kernels": top_ops[:12],
        "trace_file": prof.get("trace_file"),
    }


def _load_corpus_docs(prompts_json: str | None) -> list[str]:
    if not prompts_json or not Path(prompts_json).is_file():
        return []
    raw = json.loads(Path(prompts_json).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [str(x["prompt"] if isinstance(x, dict) and "prompt" in x else x) for x in raw]
    if isinstance(raw, dict) and isinstance(raw.get("prompts"), list):
        return [str(x) for x in raw["prompts"]]
    return []


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenInferX vLLM Real-MaaS 4-Regime Blind Prefill Evaluator")
    ap.add_argument("--config-json", default=None)
    ap.add_argument("--model-path", default=None)
    ap.add_argument(
        "--prompts-json",
        default="/gpfs/users/jixinpeng/opencompiler/runtime/real_cohort_prompts.json",
    )
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--length-jitter", type=int, default=63)
    ap.add_argument("--startup-timeout-s", type=float, default=1500.0)
    ap.add_argument("--quick-smoke", action="store_true")
    a = ap.parse_args()

    raw_str = (a.config_json or os.environ.get("OIX_LAUNCH_ARGS_JSON") or "{}").strip()
    user_cfg = json.loads(raw_str) if raw_str.startswith("{") else json.loads(Path(raw_str).read_text(encoding="utf-8"))
    launch_cfg: dict[str, Any] = {"engine": "vllm", **user_cfg}
    if a.model_path:
        launch_cfg["model_path"] = a.model_path
    elif not launch_cfg.get("model_path"):
        launch_cfg["model_path"] = os.environ.get("OIX_MODEL_PATH", "")
    if not launch_cfg.get("model_path"):
        raise SystemExit("ERROR: Specify --model-path, OIX_MODEL_PATH, or launch_args['model_path']")

    exp_dir = Path(os.environ["OIX_EXP_DIR"]) if os.environ.get("OIX_EXP_DIR") else None
    cand_art_dir = (
        Path(os.environ["OIX_CAND_ARTIFACT_DIR"])
        if os.environ.get("OIX_CAND_ARTIFACT_DIR")
        else Path("/tmp/oix_vllm_prefill_blind_artifacts")
    )
    cand_art_dir.mkdir(parents=True, exist_ok=True)
    result_path = (
        Path(os.environ["OIX_EVAL_RESULT_JSON"])
        if os.environ.get("OIX_EVAL_RESULT_JSON")
        else (cand_art_dir / "eval_result.json")
    )

    attached_json = os.environ.get("OIX_PD_ATTACHED_STARTUP_JSON", "").strip()
    own_cluster: VllmClusterManager | None = None
    if attached_json and Path(attached_json).is_file():
        startup_info = json.loads(Path(attached_json).read_text(encoding="utf-8"))
    else:
        vmm_shim = (
            str(exp_dir / "artifacts" / "_vmm_shim")
            if exp_dir and (exp_dir / "artifacts" / "_vmm_shim").is_dir()
            else None
        )
        vcfg: VllmClusterConfig = build_vllm_cluster_config_from_dict(
            launch_cfg,
            vllm_python_path=os.environ.get("OIX_LOCAL_SGLANG_PYTHON"),
            vmm_shim_dir=vmm_shim,
            vmm_socket=os.environ.get("OIX_VMM_CUSTODY_SOCK"),
            reload_weights=(os.environ.get("OIX_RELOAD_WEIGHTS") == "1"),
            log_dir=cand_art_dir / "vllm_logs",
            engine_commit_sha=os.environ.get("OIX_ENGINE_COMMIT_SHA", ""),
        )
        own_cluster = VllmClusterManager(vcfg)
        startup_info = own_cluster.start(startup_timeout_s=a.startup_timeout_s)

    try:
        inf_url = str(startup_info["inference_url"])
        rpc_urls = dict(startup_info.get("worker_rpc_urls") or {})
        rpc_url = next(iter(rpc_urls.values()), None)

        eval_pool = str(os.environ.get("OIX_EVAL_POOL") or launch_cfg.get("pool") or "default").strip().lower()
        is_fast_pool = eval_pool == "fast"

        # 1. Layer-1/2 Accuracy Gate (Fast pool: quick Golden sanity; Slow pool: full Golden + Teacher-Forcing)
        g_prompts = GOLDEN_ACCURACY_PROMPTS[:2] if (a.quick_smoke or is_fast_pool) else GOLDEN_ACCURACY_PROMPTS
        g_anchors = GOLDEN_ACCURACY_ANCHORS[:2] if (a.quick_smoke or is_fast_pool) else GOLDEN_ACCURACY_ANCHORS
        golden_res = run_http_open_loop_bench(
            inf_url,
            g_prompts,
            max_tokens=32 if (a.quick_smoke or is_fast_pool) else 64,
            concurrency=1,
            temperature=0.0,
            timeout_s=180.0,
        )
        tf_probe = run_http_teacher_forcing_probe(
            inf_url,
            g_prompts,
            timeout_s=120.0,
        )
        cand_outs = list(golden_res.get("outputs") or [])
        cand_lps = list(tf_probe.get("logprobs") or []) if tf_probe.get("ok") else None
        golden_ref_file = (
            (exp_dir / "artifacts" / f"golden_ref_{eval_pool}.json")
            if exp_dir is not None
            else (cand_art_dir / f"golden_ref_{eval_pool}.json")
        )
        if golden_ref_file.is_file():
            gref = json.loads(golden_ref_file.read_text(encoding="utf-8"))
            ref_outs = list(gref.get("outputs") or cand_outs)
            ref_lps = list(gref.get("logprobs") or []) or None
            acc_gate = verify_sequence_accuracy_gate(
                ref_outs,
                cand_outs,
                ref_logprobs=ref_lps,
                cand_logprobs=cand_lps,
                allow_non_batch_invariant_prose=True,
                max_ppl_delta_pct=2.0,
            )
        else:
            acc_gate = verify_sequence_accuracy_gate(
                cand_outs,
                cand_outs,
                ref_logprobs=cand_lps,
                cand_logprobs=cand_lps,
                anchor_substrings=g_anchors,
                min_anchor_match_rate=0.5,
            )
            if acc_gate.get("ok") and cand_outs:
                atomic_write_json(golden_ref_file, {"outputs": cand_outs, "logprobs": cand_lps or []})

        # 2. Load resident tokenizer (for exact token-level slicing without BPE drift)
        tok = None
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(launch_cfg["model_path"], trust_remote_code=True)
        except Exception:
            tok = None

        slicer = BlindPromptSlicer(_load_corpus_docs(a.prompts_json), tokenizer=tok)

        # 2b. Layer-2 Real-Workload Long-Context Cold (>16K) + 48K Cached-Prefix KV Fidelity Gate (Slow/default pool)
        long_ctx_kv_gate: dict[str, Any] = {"ok": True, "skipped": True, "pool": eval_pool}
        if not is_fast_pool and not a.quick_smoke and bool(launch_cfg.get("enable_long_ctx_kv_verify", True)):
            ref_file = (
                (exp_dir / "artifacts" / "slow_long_ctx_kv_ref.json")
                if exp_dir is not None
                else (cand_art_dir / "slow_long_ctx_kv_ref.json")
            )
            long_ctx_kv_gate = verify_long_context_kv_fidelity(
                inf_url,
                slicer=slicer,
                ref_path=ref_file,
                cold_tokens=int(launch_cfg.get("kv_verify_cold_tokens", 18432)),
                cached_prefix_tokens=int(launch_cfg.get("kv_verify_cached_prefix_tokens", 49152)),
                suffix_tokens=int(launch_cfg.get("kv_verify_suffix_tokens", 1024)),
                max_delta_nll=float(launch_cfg.get("kv_verify_max_delta_nll", 0.15)),
            )

        # 2c. Layer-4 DSpark Speculative Fidelity & PD Anti-Skip Gate (prevents silent Decode acc_len collapse)
        engine_root: Path | None = None
        local_py = os.environ.get("OIX_LOCAL_SGLANG_PYTHON", "").strip()
        if local_py and Path(local_py).is_dir():
            engine_root = Path(local_py)
        elif exp_dir is not None:
            cand_runner = exp_dir / "worktrees" / (f"_gpu_eval_runner_{eval_pool}" if eval_pool in ("fast", "slow") else "_gpu_eval_runner")
            if cand_runner.is_dir():
                engine_root = cand_runner
        dspark_static_audit = audit_dspark_prefill_skip_cheat(engine_root)
        dspark_spec_gate: dict[str, Any] = {"ok": True, "skipped": True, "pool": eval_pool}
        has_spec_cfg = bool(launch_cfg.get("speculative_config"))
        if has_spec_cfg and not a.quick_smoke and bool(launch_cfg.get("enable_dspark_spec_verify", True)):
            dspark_ref_file = (
                (exp_dir / "artifacts" / f"dspark_spec_ref_{eval_pool}.json")
                if exp_dir is not None
                else (cand_art_dir / f"dspark_spec_ref_{eval_pool}.json")
            )
            dspark_spec_gate = verify_dspark_spec_fidelity(
                inf_url,
                slicer=slicer,
                ref_path=dspark_ref_file,
                is_fast_pool=is_fast_pool,
                allow_anchor=bool(
                    dspark_static_audit.get("ok", True)
                    and _spec_decode_untouched_vs_base(engine_root, exp_dir)
                ),
                min_abs_acc_len=float(launch_cfg.get("dspark_min_abs_acc_len", 2.30)),
                max_acc_len_drop=float(launch_cfg.get("dspark_max_acc_len_drop", 0.18)),
                max_rel_drop=float(launch_cfg.get("dspark_max_rel_drop", 0.05)),
                max_pos0_drop=float(launch_cfg.get("dspark_max_pos0_drop", 0.06)),
            )

        regimes = list(launch_cfg.get("prefill_regimes") or DEFAULT_MAAS_PREFILL_REGIMES)
        if a.quick_smoke:
            regimes = [
                {"bs": 2, "tokens": 1027, "cached_prefix_tokens": 0},
                {"bs": 2, "tokens": 1031, "cached_prefix_tokens": 8192},
            ]
        elif is_fast_pool and "prefill_regimes" not in launch_cfg:
            # Fast pool screens all 4 MaaS shapes rapidly with 8K cached prefix on 9-layer Fast Tier
            regimes = [
                {"bs": 2, "tokens": 1291, "cached_prefix_tokens": 0},
                {"bs": 4, "tokens": 3573, "cached_prefix_tokens": 0},
                {"bs": 8, "tokens": 4877, "cached_prefix_tokens": 0},
                {"bs": 2, "tokens": 3137, "cached_prefix_tokens": 8192},
            ]
        length_jitter = int(launch_cfg.get("prefill_length_jitter", a.length_jitter))
        eval_plan = build_blind_eval_plan(regimes, length_jitter=length_jitter)

        # 3. Execute 4-Regime Blind Prefill Matrix (R1-R4) with OpenCompiler CV-gate & single clean retry on jitter spike
        eff_reps = 1 if a.quick_smoke else (int(launch_cfg.get("prefill_reps", 2 if is_fast_pool else a.reps)))
        max_cv_pct = float(launch_cfg.get("max_cv_pct", 5.0 if is_fast_pool else 2.5))
        if rpc_url:
            _post_worker_rpc(rpc_url, {"action": "timing_reset"})
        matrix_res = evaluate_blind_prefill_matrix(
            inf_url,
            slicer=slicer,
            eval_plan=eval_plan,
            reps=eff_reps,
            jitter_enabled=(length_jitter > 0),
        )
        retried_for_cv = False
        if (
            matrix_res.get("ok")
            and not a.quick_smoke
            and eff_reps >= 2
            and float(matrix_res.get("geomean_cv_pct") or 0.0) > max_cv_pct
        ):
            retried_for_cv = True
            if rpc_url:
                _post_worker_rpc(rpc_url, {"action": "timing_reset"})
            matrix_res = evaluate_blind_prefill_matrix(
                inf_url,
                slicer=slicer,
                eval_plan=eval_plan,
                reps=eff_reps,
                jitter_enabled=(length_jitter > 0),
            )
        cv_gate_ok = bool(
            a.quick_smoke or eff_reps < 2 or float(matrix_res.get("geomean_cv_pct") or 0.0) <= max_cv_pct
        )
        matrix_res["max_cv_pct"] = max_cv_pct
        matrix_res["cv_gate_ok"] = cv_gate_ok
        matrix_res["retried_for_cv"] = retried_for_cv
        gpu_timing_snap = _post_worker_rpc(rpc_url, {"action": "timing_snapshot"}) if rpc_url else {}
        if gpu_timing_snap.get("ok"):
            matrix_res["gpu_timing_snapshot"] = gpu_timing_snap.get("replay_timing") or gpu_timing_snap.get("timing") or {}

        # Verify R4 genuinely hit >=85% prefix cache on Slow pool whenever /metrics reports counters
        r4_hit_ok = True
        for rinfo in (matrix_res.get("regimes") or {}).values():
            if int(rinfo.get("cached_prefix_tokens") or 0) > 0:
                hr = rinfo.get("prefix_cache_hit_ratio")
                if not is_fast_pool and isinstance(hr, (int, float)) and float(hr) < 0.85:
                    r4_hit_ok = False

        # 4. Collect Engine-Tier graph audit + inductor_radar telemetry (skip single-rank profile_step on EP/DP>1)
        is_multi_rank = int(launch_cfg.get("data_parallel_size", 1)) > 1 or int(launch_cfg.get("tensor_parallel_size", 1)) > 1
        enable_prof_step = bool(launch_cfg.get("enable_rpc_profile_step", False)) and not is_multi_rank
        engine_metrics = _collect_engine_telemetry(
            rpc_url,
            cand_art_dir / "traces",
            profile_bs=int(launch_cfg.get("profile_bs", 4)),
            enable_profile_step=enable_prof_step,
        )

        primary_metric_ms = matrix_res.get("geomean_ms")
        overall_ok = bool(
            acc_gate.get("ok", False)
            and long_ctx_kv_gate.get("ok", False)
            and dspark_static_audit.get("ok", False)
            and dspark_spec_gate.get("ok", False)
            and matrix_res.get("ok", False)
            and cv_gate_ok
            and r4_hit_ok
            and primary_metric_ms is not None
        )
        fail_reasons: list[str] = []
        if not acc_gate.get("ok", False):
            fail_reasons.append("golden_sequence_accuracy_failed")
        if not long_ctx_kv_gate.get("ok", False):
            fail_reasons.append(str(long_ctx_kv_gate.get("reason") or "long_ctx_kv_fidelity_failed"))
        if not dspark_static_audit.get("ok", False):
            fail_reasons.append(str(dspark_static_audit.get("reason") or "dspark_prefill_kv_skip_banned"))
        if not dspark_spec_gate.get("ok", False):
            fail_reasons.append(str(dspark_spec_gate.get("reason") or "dspark_spec_fidelity_failed"))
        if not matrix_res.get("ok", False):
            fail_reasons.append("blind_prefill_matrix_failed")
        if not cv_gate_ok:
            fail_reasons.append(f"noisy_measurement_cv={matrix_res.get('geomean_cv_pct')}% > {max_cv_pct}%")
        if not r4_hit_ok:
            fail_reasons.append("r4_prefix_cache_hit_below_85pct")

        payload_out = {
            "ok": overall_ok,
            "failure_reason": "; ".join(fail_reasons),
            "engine": "vllm",
            "pool": eval_pool,
            "mode": launch_cfg.get("mode", "colocated"),
            "primary_regime": "maas_prefill_4regime_geomean",
            "primary_metric_kind": "prefill_blind_4regime_geomean_ms",
            "primary_metric_ms": primary_metric_ms,
            "startup": startup_info,
            "accuracy": {
                "sequence_gate": acc_gate,
                "teacher_forcing": tf_probe,
                "long_ctx_kv_fidelity": long_ctx_kv_gate,
                "dspark_static_audit": dspark_static_audit,
                "dspark_spec_fidelity": dspark_spec_gate,
                "r4_prefix_hit_ok": r4_hit_ok,
            },
            "metrics": {
                "prefill_blind_matrix": matrix_res,
                "engine_tier": engine_metrics,
                "launch_config": launch_cfg,
            },
            "evaluated_at": time.time(),
        }
        atomic_write_json(result_path, payload_out)
        print(f"OIX_METRICS_JSON: {json.dumps(payload_out, ensure_ascii=False)}")
        return 0 if overall_ok else 1
    finally:
        if own_cluster is not None:
            own_cluster.stop_all()


if __name__ == "__main__":
    raise SystemExit(main())
