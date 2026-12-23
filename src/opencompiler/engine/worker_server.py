"""Persistent Tier Worker Server for OpenCompiler Fast & Slow GPU tiers.

Polls the crash-safe atomic FIFO queue (`FileQueueTransport`) so either a local host
or a remote 0-GPU CPU control plane can drive persistent GPU evaluation with zero
TCP sockets or cluster-orchestrator dependencies.

Supported job actions:
- `evaluate_candidate`: paired `baseline_before -> candidate -> baseline_after`
  with Token-Locked pure CUDA-graph `.replay()` timing, fail-fast self-calibrating
  KV/hidden/decode8 gates, Prefill non-regression guard, and champion Multi-BS snapshot.
- `bench_kernel`: 4-way parallel CPU compile + crash-isolated GPU micro-benchmark + microscope.
- `profile_cupti`: unscored Frontier-Sweep Critical-Path CUPTI breakdown (isolated to Fast).
- `noop_calibration`: verifies <2% CV and <2% drift on untouched baseline.
- `benchmark_matrix`: locked multi-(BS, context_len) operating-point sweep.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import fcntl
import inspect
import math
import os
import random
import socket
import statistics
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from .artifacts import checked_id
from .gpu_timing import compute_paired_aba_ratio
from .queue_transport import FileQueueTransport, TierRegistry
from .verifier import (
    verify_hidden_state_panel,
    verify_kv_preservation,
    verify_logits_panel,
    verify_multistep_decode,
)


def normalize_objective(raw: dict[str, Any] | None = None) -> dict[str, Any]:
    """Normalize a model-agnostic workload objective config.

    Modes:
      - `decode`: optimize Decode speedup (single-point or multi-BS GeoMean) with Prefill floor.
      - `prefill`: optimize cold-cache Prefill (`extend/`) speedup with Decode floor.
      - `joint`: optimize `Prefill^w * Decode^(1-w)` (weighted geometric mean) across both phases.
    """
    cfg = dict(raw or {})
    mode = str(cfg.get("mode", "decode")).lower().strip()
    if mode not in ("decode", "prefill", "joint"):
        raise ValueError(f"Unsupported objective mode {mode!r}; expected 'decode', 'prefill', or 'joint'")
    raw_bs = cfg.get("batch_sizes")
    batch_sizes = tuple(sorted({int(b) for b in raw_bs if int(b) > 0})) if raw_bs else ()
    w = float(cfg.get("prefill_weight", 0.3))
    w = max(0.0, min(1.0, w))
    skip_decode = bool(cfg.get("skip_decode_timing", False))
    default_dec_floor = 0.0 if (mode == "prefill" and skip_decode) else (0.95 if mode == "prefill" else 0.90)
    raw_regimes = cfg.get("prefill_regimes") or []
    prefill_regimes: list[dict[str, int]] = []
    for item in raw_regimes:
        if isinstance(item, dict) and int(item.get("bs", 0)) > 0 and int(item.get("tokens", 0)) >= 64:
            prefill_regimes.append({
                "bs": int(item["bs"]),
                "tokens": int(item["tokens"]),
                "cached_prefix_tokens": max(0, int(item.get("cached_prefix_tokens", 0))),
            })
    return {
        "mode": mode,
        "batch_sizes": list(batch_sizes),
        "context_len": max(128, int(cfg.get("context_len", 4096))),
        "prefill_weight": round(w, 4),
        "prefill_min_speedup": float(cfg.get("prefill_min_speedup", 0.95 if mode == "decode" else 0.90)),
        "decode_min_speedup": float(cfg.get("decode_min_speedup", default_dec_floor)),
        "skip_decode_timing": skip_decode,
        "prefill_regimes": prefill_regimes,
        "prefill_length_jitter": max(0, int(cfg.get("prefill_length_jitter", 0))),
    }


def compute_objective_score(
    objective: dict[str, Any],
    *,
    decode_speedup: float,
    prefill_speedup: float | None = None,
    multi_bs_geomean: float | None = None,
    tier: str = "slow",
) -> dict[str, Any]:
    """Compute composite ranking score & phase non-regression pass flag from measured components."""
    mode = objective["mode"]
    use_multi_bs = (
        tier == "slow"
        and len(objective.get("batch_sizes") or ()) >= 2
        and multi_bs_geomean is not None
        and multi_bs_geomean > 0
    )
    eff_decode = float(multi_bs_geomean) if use_multi_bs else float(decode_speedup)
    eff_prefill = float(prefill_speedup) if (prefill_speedup is not None and prefill_speedup > 0) else None

    if mode == "decode":
        pf_ok = True if (tier != "slow" or eff_prefill is None) else (eff_prefill >= objective["prefill_min_speedup"])
        score = eff_decode
        passed = pf_ok
    elif mode == "prefill":
        dec_floor = float(objective.get("decode_min_speedup", 0.0))
        dec_ok = True if (tier != "slow" or dec_floor <= 0.0 or objective.get("skip_decode_timing")) else (eff_decode >= dec_floor)
        score = eff_prefill if eff_prefill is not None else eff_decode
        passed = dec_ok and (eff_prefill is not None)
    else:  # joint: Prefill^w * Decode^(1-w)
        w = float(objective["prefill_weight"])
        if eff_prefill is None:
            score = eff_decode
            passed = True
        else:
            score = (eff_prefill ** w) * (eff_decode ** (1.0 - w))
            if tier == "slow":
                passed = (
                    eff_prefill >= objective["prefill_min_speedup"]
                    and eff_decode >= objective["decode_min_speedup"]
                )
            else:
                passed = True

    return {
        "mode": mode,
        "score": round(float(score), 6),
        "decode_component": round(eff_decode, 4),
        "decode_source": "multi_bs_geomean" if use_multi_bs else "paired_aba",
        "prefill_component": round(eff_prefill, 4) if eff_prefill is not None else None,
        "prefill_weight": objective["prefill_weight"] if mode == "joint" else (1.0 if mode == "prefill" else 0.0),
        "passed": bool(passed),
    }


class EngineBackendAdapter:
    """Abstract interface over a resident SGLang Engine or test mock backend."""

    def info(self) -> dict[str, Any]:
        raise NotImplementedError

    def direct_swap(self, bundle_dir: Path, manifest_digest: str | None = None) -> dict[str, Any]:
        raise NotImplementedError

    def restore_baseline(self) -> dict[str, Any]:
        raise NotImplementedError

    def reset_timing(self) -> None:
        raise NotImplementedError

    def timing_snapshot(self) -> dict[str, Any]:
        raise NotImplementedError

    def flush_cache(self) -> None:
        return None

    def equalize_prefill_prompts(self, prompts: list[str], *, target_tokens: int = 4096) -> list[str]:
        return list(prompts)

    def slice_prefill_prompts(
        self, prompts: list[str], *, target_tokens: int = 4096, offset_tokens: int = 0
    ) -> list[str]:
        """Slice unique prompts to an exact (possibly unaligned) token count from `offset_tokens`."""
        char_len = max(64, int(target_tokens) * 4)
        char_off = max(0, int(offset_tokens) * 4)
        out: list[str] = []
        for p in prompts:
            if not p:
                out.append("")
                continue
            buf = p * ((char_off + char_len) // max(1, len(p)) + 2)
            out.append(buf[char_off : char_off + char_len])
        return out

    def collect_multistep_decode_probe(self, prompts: list[str], *, steps: int = 8) -> list[dict[str, Any]]:
        return []

    def bench_kernel(self, script_source: str, *, gpu_lock_path: Path | None = None) -> dict[str, Any]:
        from .kernel_bench import run_isolated_kernel_bench

        return run_isolated_kernel_bench(script_source, gpu_lock_path=gpu_lock_path)

    def run_workload_sample(self, prompts: list[str], *, max_new_tokens: int = 32, collect_logits: bool = False) -> dict[str, Any]:
        raise NotImplementedError

    def profile_cupti(self, prompts: list[str], *, max_new_tokens: int = 16) -> dict[str, Any]:
        raise NotImplementedError


class PersistentTierWorker:
    """Serial GPU owner for one tier (fast or slow) with 4-way parallel CPU `bench_kernel` pool."""

    def __init__(
        self,
        runtime_dir: Path,
        tier: str,
        backend: EngineBackendAdapter,
        prompts: list[str],
        *,
        repetitions: int = 3,
        max_new_tokens: int = 32,
        objective: dict[str, Any] | None = None,
    ) -> None:
        self.runtime_dir = runtime_dir.resolve()
        self.tier = checked_id(tier)
        self.backend = backend
        self.prompts = list(prompts)
        self.repetitions = max(3, int(repetitions))
        self.max_new_tokens = max_new_tokens
        self.objective = normalize_objective(objective)

        self.registry = TierRegistry(self.runtime_dir)
        self.queue = FileQueueTransport(self.runtime_dir / "queues" / self.tier)
        self.recovered_orphans = self.queue.recover_orphaned_running(
            "GPU_WORKER_CRASHED_DURING_EVAL: auto-recovered by resident supervisor"
        )
        self._lock = threading.Lock()
        self._gpu_lock_path = self.runtime_dir / "locks" / f"{self.tier}_gpu.lock"
        self._gpu_lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._stop = threading.Event()
        self._warmed_up = False
        self._anchor_baseline_ms: float | None = None
        self._unique_docs_cache: list[str] | None = None
        self._equalized_prefill_docs: list[str] | None = None
        self._prefill_arm_seq: int = 0
        self._blind_rng = random.Random(int.from_bytes(os.urandom(8), "little"))
        self._cached_ref_probes: dict[str, Any] | None = None
        self._calibrated_hidden_thresholds: dict[str, float] = {"min_cosine": 0.992, "max_rel_l2": 0.18}
        self._calibrated_slow_kv_thresholds: dict[str, Any] | None = None
        self._calibrated_decode_thresholds: dict[str, float] = {}
        self._calibration_report: dict[str, Any] = {}
        self._baseline_multi_bs_ms: dict[int, float] = {}
        self._best_slow_speedup: float = 1.0
        self._cupti_contaminated = False
        self._job_durations: list[float] = []

    @contextlib.contextmanager
    def _gpu_exclusive(self):
        """Acquire both in-process lock and inter-process file lock around GPU execution."""
        with self._lock:
            with self._gpu_lock_path.open("a+") as lf:
                fcntl.flock(lf, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lf, fcntl.LOCK_UN)

    def _verifier_thresholds(self, sample: list[Any]) -> dict[str, Any]:
        """Self-calibrated model-agnostic thresholds for dense vectors vs real top-K logprob maps."""
        if not sample or not isinstance(sample[0], dict):
            return {"min_cosine": 0.9995, "max_abs_diff": 0.15, "max_js_div": 0.01}
        if self.tier == "fast":
            return {"min_cosine": 0.75, "max_abs_diff": 8.0, "max_js_div": 0.65, "min_top1_agreement": None}
        if self._calibrated_slow_kv_thresholds is not None:
            return dict(self._calibrated_slow_kv_thresholds)
        return {"min_cosine": 0.95, "max_abs_diff": 2.5, "max_js_div": 0.08, "min_top1_agreement": 0.875}

    def _set_token_lock(self, mode: str) -> None:
        fn = getattr(self.backend, "set_token_lock", None)
        if callable(fn):
            try:
                fn(mode)
            except Exception:
                pass

    def _ensure_engine_warmed_up(self) -> None:
        if self._warmed_up:
            return
        self.backend.run_workload_sample(self.prompts, max_new_tokens=4, collect_logits=False)
        self.backend.run_workload_sample(self.prompts, max_new_tokens=4, collect_logits=False)
        # Record untouched baseline's real-traffic token trajectory once for low-variance timed arms
        self._set_token_lock("record")
        try:
            self.backend.run_workload_sample(self.prompts, max_new_tokens=self.max_new_tokens, collect_logits=False)
        finally:
            self._set_token_lock("off")
        self._calibrate_baseline_gates()
        # Pre-warm any long-context cached-prefix Prefill regimes (e.g. 48K cached KV + suffix)
        # once at startup so long-KV sparse-indexer / attention JIT kernels compile before arm 0.
        cached_regimes = [
            r for r in (self.objective.get("prefill_regimes") or [])
            if isinstance(r, dict) and int(r.get("cached_prefix_tokens") or 0) > 0
        ]
        if cached_regimes:
            plan = [
                {
                    "bs": int(r["bs"]),
                    "eval_tokens": int(r["tokens"]),
                    "offset_tokens": 0,
                    "cached_prefix_tokens": int(r["cached_prefix_tokens"]),
                }
                for r in cached_regimes
            ]
            self._measure_prefill_arm(reps=1, eval_plan=plan)
        self._warmed_up = True

    @staticmethod
    def _extract_extend_ms(meta: dict[str, Any] | None, *, include_idle: bool = False) -> float:
        buckets = (meta or {}).get("gpu_buckets") or {}
        prefixes = ("extend/", "idle/") if include_idle else ("extend/",)
        return sum(float(v.get("total_s", 0.0)) * 1000.0 for k, v in buckets.items() if str(k).startswith(prefixes))

    def _measure_multi_bs_raw(
        self,
        batch_sizes: tuple[int, ...] = (1, 8, 16, 32),
        *,
        context_len: int = 4096,
    ) -> dict[int, float]:
        """Fast multi-concurrency decode snapshot on real prompt text (model-agnostic)."""
        out: dict[int, float] = {}
        if not self.prompts:
            return out
        seed_text = self.prompts[0]
        target_chars = max(256, int(context_len) * 4)
        base_p = (seed_text * ((target_chars // max(1, len(seed_text))) + 2))[:target_chars]
        self._set_token_lock("off")
        for bs in batch_sizes:
            batch_prompts = [f"[mbs-{i}] " + base_p for i in range(bs)]
            self.backend.run_workload_sample(batch_prompts, max_new_tokens=4, collect_logits=False)
            ms_vals = [
                float(self.backend.run_workload_sample(batch_prompts, max_new_tokens=16, collect_logits=False)["median_step_ms"])
                for _ in range(2)
            ]
            out[int(bs)] = round(statistics.median(ms_vals), 4)
        return out

    def _unique_prefill_docs(self) -> list[str]:
        if self._unique_docs_cache is None:
            unique_docs: list[str] = []
            seen: set[str] = set()
            for p in self.prompts:
                if p not in seen:
                    seen.add(p)
                    unique_docs.append(p)
            self._unique_docs_cache = unique_docs or list(self.prompts)
        return self._unique_docs_cache

    def _sample_prefill_eval_plan(self) -> list[dict[str, int]] | None:
        """Sample a hidden per-evaluation multi-batch unaligned length plan (paired identically
        across b0, cand, and b1 within one eval, rotated with random unaligned jitter across
        evals so exact-M lazy CUDA-graph caches cannot overfit benchmark shapes)."""
        regimes = self.objective.get("prefill_regimes") or []
        if not regimes:
            return None
        jitter = int(self.objective.get("prefill_length_jitter") or 0)
        plan: list[dict[str, int]] = []
        for r in regimes:
            base_tok = int(r["tokens"])
            delta = self._blind_rng.randint(-jitter, jitter) if jitter > 0 else 0
            offset = self._blind_rng.randint(0, 512) if jitter > 0 else 0
            plan.append({
                "bs": int(r["bs"]),
                "base_tokens": base_tok,
                "eval_tokens": max(64, base_tok + delta),
                "offset_tokens": offset,
                "cached_prefix_tokens": max(0, int(r.get("cached_prefix_tokens", 0))),
            })
        return plan

    def _build_regime_prompts(
        self,
        *,
        bs: int,
        target_tokens: int,
        offset_tokens: int,
        rep_idx: int,
        reg_idx: int,
    ) -> list[str]:
        docs = self._unique_prefill_docs()
        if not docs:
            return []
        dp_size = int(getattr(self.backend, "dp_size", 1) or 1)
        dpa = bool(getattr(self.backend, "enable_dp_attention", False))
        seq = self._prefill_arm_seq
        sliced = self.backend.slice_prefill_prompts(
            docs, target_tokens=target_tokens, offset_tokens=offset_tokens
        )
        if dpa and dp_size > 1:
            n_groups = max(1, (bs + dp_size - 1) // dp_size)
            out: list[str] = []
            idx = 0
            for g in range(n_groups):
                doc = sliced[g % len(sliced)]
                for _ in range(dp_size):
                    out.append(f"[pf-{seq:06d}-{rep_idx:02d}-{reg_idx}-{idx:02d}] " + doc)
                    idx += 1
            return out
        return [
            f"[pf-{seq:06d}-{rep_idx:02d}-{reg_idx}-{i:02d}] " + sliced[i % len(sliced)]
            for i in range(max(1, bs))
        ]

    def _prefill_prompts_for_arm(self, *, rep_idx: int = 0) -> list[str]:
        """Build a cold-cache, DP-symmetric prefill cohort with unique per-request prefixes
        so (a) zero accidental cross-request radix-cache hits occur inside a cold Prefill pass
        even when `self.prompts` contains duplicate documents, and (b) every prompt has
        identical token length so DP-Attention ranks receive identical loads regardless of
        round-robin arrival order (eliminates multi-rep CV jitter, 100% model-agnostic)."""
        if not self.prompts:
            return []
        dp_size = int(getattr(self.backend, "dp_size", 1) or 1)
        dpa = bool(getattr(self.backend, "enable_dp_attention", False))
        if self._equalized_prefill_docs is None:
            unique_docs = self._unique_prefill_docs()
            target_toks = int(self.objective.get("context_len") or 4096)
            self._equalized_prefill_docs = self.backend.equalize_prefill_prompts(
                unique_docs, target_tokens=target_toks
            )
        docs = self._equalized_prefill_docs or list(self.prompts)
        seq = self._prefill_arm_seq
        if dpa and dp_size > 1:
            n_base = max(1, min(len(docs), max(1, len(self.prompts) // dp_size)))
            base = docs[:n_base]
            out: list[str] = []
            idx = 0
            for doc in base:
                for _ in range(dp_size):
                    out.append(f"[pf-{seq:06d}-{rep_idx:02d}-{idx:02d}] " + doc)
                    idx += 1
            return out
        return [f"[pf-{seq:06d}-{rep_idx:02d}-{i:02d}] " + doc for i, doc in enumerate(docs)]

    def _measure_prefill_arm(
        self,
        reps: int = 3,
        *,
        eval_plan: list[dict[str, int]] | None = None,
    ) -> tuple[list[float], dict[str, Any]]:
        """Measure pure cold-cache Prefill (`extend/`) GPU ms across `reps` passes for paired A-B-A timing.

        When `eval_plan` specifies multi-batch unaligned regimes, each rep runs all regimes with
        distinct small per-rep prime offsets (+0/+3/+7/+11/+13 tokens, identical across A-B-A arms)
        and returns their geometric-mean latency so every regime contributes equal weight and
        exact-M lazy CUDA-graph caches achieve 0% hit rate on non-canonical shapes.
        """
        vals: list[float] = []
        last_meta: dict[str, Any] = {}
        self._set_token_lock("off")
        self._prefill_arm_seq += 1
        include_idle = bool(getattr(self.backend, "enable_dp_attention", False) and int(getattr(self.backend, "dp_size", 1) or 1) > 1)

        if eval_plan:
            jitter_enabled = int(self.objective.get("prefill_length_jitter") or 0) > 0
            rep_offsets = (0, 3, 7, 11, 13, 17, 19) if jitter_enabled else (0, 0, 0, 0, 0, 0, 0)
            n_reps = max(1, reps)
            per_regime_samples: dict[str, list[float]] = {}
            rep_matrix: list[list[float]] = [[] for _ in range(n_reps)]
            seq = self._prefill_arm_seq

            # Run each regime cleanly (supports both 0%-cache cold regimes and MaaS long-context
            # partial-prefix-cache-hit regimes where `cached_prefix_tokens > 0` pre-warms a long
            # shared KV prefix once per arm and measures unaligned suffix extensions attending over it).
            for reg_i, reg in enumerate(eval_plan):
                cached_pfx = int(reg.get("cached_prefix_tokens") or 0)
                bs = int(reg["bs"])
                base_off = int(reg["offset_tokens"])
                label = f"B{bs}_P{cached_pfx // 1024}K_R{reg_i}" if cached_pfx > 0 else f"B{bs}_R{reg_i}"

                if cached_pfx > 0:
                    # 1. Pre-populate shared long KV prefix ONCE for this arm (DP-symmetric under DP-Attention)
                    prefix_prompts = self._build_regime_prompts(
                        bs=bs,
                        target_tokens=cached_pfx,
                        offset_tokens=base_off,
                        rep_idx=99,
                        reg_idx=reg_i,
                    )
                    self.backend.flush_cache()
                    self.backend.reset_timing()
                    self.backend.run_workload_sample(prefix_prompts, max_new_tokens=1, collect_logits=False)

                    # 2. Untimed warmup (rep_idx=0) + timed reps (rep_idx=1..n_reps) with unique non-overlapping suffixes
                    docs = self._unique_prefill_docs()
                    for rep_i in range(0, n_reps + 1):
                        r_off = rep_offsets[rep_i % len(rep_offsets)]
                        suf_docs = self.backend.slice_prefill_prompts(
                            docs,
                            target_tokens=reg["eval_tokens"] + r_off,
                            offset_tokens=base_off + cached_pfx + rep_i * 31,
                        )
                        ext_prompts = [
                            prefix_prompts[i]
                            + f" [suf-{seq:06d}-{rep_i:02d}-{i:02d}] "
                            + suf_docs[i % len(suf_docs)]
                            for i in range(len(prefix_prompts))
                        ]
                        self.backend.reset_timing()
                        res = self.backend.run_workload_sample(ext_prompts, max_new_tokens=1, collect_logits=False)
                        if rep_i >= 1:
                            ext_ms = self._extract_extend_ms(res, include_idle=include_idle)
                            if ext_ms <= 0.0:
                                ext_ms = float(res.get("median_step_ms") or 0.0)
                            if ext_ms > 0.0:
                                rep_matrix[rep_i - 1].append(ext_ms)
                                per_regime_samples.setdefault(label, []).append(ext_ms)
                            last_meta = {
                                k: res.get(k)
                                for k in ("timing_source", "gpu_buckets", "replay_buckets", "token_lock", "forward_modes")
                            }
                else:
                    # Cold regime (0% cache): untimed warmup + timed reps with flush_cache() every pass
                    for rep_i in range(0, n_reps + 1):
                        r_off = rep_offsets[rep_i % len(rep_offsets)]
                        pf_prompts = self._build_regime_prompts(
                            bs=bs,
                            target_tokens=reg["eval_tokens"] + r_off,
                            offset_tokens=base_off,
                            rep_idx=rep_i,
                            reg_idx=reg_i,
                        )
                        self.backend.flush_cache()
                        self.backend.reset_timing()
                        res = self.backend.run_workload_sample(pf_prompts, max_new_tokens=1, collect_logits=False)
                        if rep_i >= 1:
                            ext_ms = self._extract_extend_ms(res, include_idle=include_idle)
                            if ext_ms <= 0.0:
                                ext_ms = float(res.get("median_step_ms") or 0.0)
                            if ext_ms > 0.0:
                                rep_matrix[rep_i - 1].append(ext_ms)
                                per_regime_samples.setdefault(label, []).append(ext_ms)
                            last_meta = {
                                k: res.get(k)
                                for k in ("timing_source", "gpu_buckets", "replay_buckets", "token_lock", "forward_modes")
                            }

            for reg_ms in rep_matrix:
                if len(reg_ms) == len(eval_plan):
                    vals.append(math.exp(sum(math.log(m) for m in reg_ms) / len(reg_ms)))
            last_meta["prefill_regimes_ms"] = {
                k: round(statistics.median(v), 3) for k, v in per_regime_samples.items() if v
            }
            last_meta["blind_multibatch_unaligned"] = True
            return vals, last_meta

        warm_prompts = self._prefill_prompts_for_arm(rep_idx=0)
        self.backend.flush_cache()
        self.backend.reset_timing()
        self.backend.run_workload_sample(warm_prompts, max_new_tokens=1, collect_logits=False)
        for rep_i in range(1, max(1, reps) + 1):
            pf_prompts = self._prefill_prompts_for_arm(rep_idx=rep_i)
            self.backend.flush_cache()
            self.backend.reset_timing()
            res = self.backend.run_workload_sample(pf_prompts, max_new_tokens=1, collect_logits=False)
            ext_ms = self._extract_extend_ms(res, include_idle=include_idle)
            if ext_ms <= 0.0:
                ext_ms = float(res.get("median_step_ms") or 0.0)
            if ext_ms > 0.0:
                vals.append(ext_ms)
            last_meta = {
                k: res.get(k)
                for k in ("timing_source", "gpu_buckets", "replay_buckets", "token_lock", "forward_modes")
            }
        return vals, last_meta

    def _measure_cold_prefill_ms(self, reps: int = 3) -> float | None:
        """Measure pure cold-cache Prefill (`extend/`) GPU ms (used for `prefill` and `joint` objectives)."""
        vals, _ = self._measure_prefill_arm(reps=reps)
        return round(statistics.median(vals), 3) if vals else None

    def _calibrate_baseline_gates(self) -> None:
        """Measure untouched baseline self-consistency (A vs B) to auto-calibrate gates and cache probes."""
        pure_prefill = bool(self.objective["mode"] == "prefill" and self.objective.get("skip_decode_timing"))
        ref_cold, ref_cached, ref_h_cold, ref_h_cached = self._collect_cold_and_cached_logits()
        ref_decode8 = (
            self.backend.collect_multistep_decode_probe(self.prompts, steps=8)
            if (self.tier == "slow" and not pure_prefill)
            else []
        )
        self._cached_ref_probes = {
            "cold": ref_cold,
            "cached": ref_cached,
            "h_cold": ref_h_cold,
            "h_cached": ref_h_cached,
            "decode8": ref_decode8,
        }
        if not (ref_cold and isinstance(ref_cold[0], dict)):
            return
        try:
            b_cold, b_cached, b_h_cold, b_h_cached = self._collect_cold_and_cached_logits()
            if self.tier == "fast" and ref_h_cold and b_h_cold and ref_h_cached and b_h_cached:
                hc = verify_hidden_state_panel(ref_h_cold, b_h_cold, min_cosine=0.0, max_rel_l2=999.0)
                hk = verify_hidden_state_panel(ref_h_cached, b_h_cached, min_cosine=0.0, max_rel_l2=999.0)
                base_rel_l2 = max(float(hc.get("max_rel_l2", 0.05)), float(hk.get("max_rel_l2", 0.05)))
                base_cos = min(float(hc.get("min_cosine", 0.999)), float(hk.get("min_cosine", 0.999)))
                self._calibrated_hidden_thresholds = {
                    "min_cosine": round(min(0.992, max(0.985, 1.0 - max(0.008, (1.0 - base_cos) * 3.0))), 4),
                    "max_rel_l2": round(max(0.12, min(0.32, base_rel_l2 * 2.5)), 4),
                }
                self._calibration_report["fast_hidden"] = {
                    "baseline_noise_cos": base_cos,
                    "baseline_noise_rel_l2": base_rel_l2,
                    "thresholds": dict(self._calibrated_hidden_thresholds),
                }
            elif self.tier == "slow" and ref_cold and b_cold and ref_cached and b_cached:
                kv_self = verify_kv_preservation(
                    ref_cold, b_cold, ref_cached, b_cached,
                    min_cosine=0.0, max_abs_diff=999.0, max_js_div=999.0, min_top1_agreement=0.0,
                )
                base_cos = min(float(kv_self["cold_check"]["min_cosine"]), float(kv_self["cached_prefix_check"]["min_cosine"]))
                base_js = max(float(kv_self["cold_check"]["max_js_div"]), float(kv_self["cached_prefix_check"]["max_js_div"]))
                base_diff = max(float(kv_self["cold_check"]["max_abs_diff"]), float(kv_self["cached_prefix_check"]["max_abs_diff"]))
                self._calibrated_slow_kv_thresholds = {
                    "min_cosine": round(min(0.96, max(0.93, 1.0 - max(0.04, (1.0 - base_cos) * 2.5))), 4),
                    "max_abs_diff": round(max(2.5, min(3.5, base_diff * 2.2)), 4),
                    "max_js_div": round(max(0.06, min(0.12, base_js * 3.0)), 4),
                    "min_top1_agreement": 0.875,
                }
                self._calibration_report["slow_kv"] = {
                    "baseline_noise_cos": base_cos,
                    "baseline_noise_js": base_js,
                    "baseline_noise_diff": base_diff,
                    "thresholds": dict(self._calibrated_slow_kv_thresholds),
                }
                if ref_decode8:
                    b_decode8 = self.backend.collect_multistep_decode_probe(self.prompts, steps=8)
                    if b_decode8:
                        dec_self = verify_multistep_decode(
                            ref_decode8, b_decode8,
                            min_step1_top1=0.0, min_step1_cosine=0.0, max_step1_abs_diff=999.0,
                            max_step1_js=999.0, min_token_match_rate=0.0,
                        )
                        base_match = float(dec_self.get("token_match_rate", 0.80))
                        base_s1_top1 = float((dec_self.get("step1_decode_check") or {}).get("top1_agreement", 0.875))
                        self._calibrated_decode_thresholds = {
                            "min_token_match_rate": round(min(0.55, max(0.40, base_match * 0.72)), 4),
                            "min_step1_top1": round(min(0.875, max(0.625, base_s1_top1 - 0.125)), 4),
                        }
                        self._calibration_report["slow_decode8"] = {
                            "baseline_noise_match_rate": base_match,
                            "baseline_noise_step1_top1": base_s1_top1,
                            "thresholds": dict(self._calibrated_decode_thresholds),
                        }
                if not pure_prefill:
                    try:
                        mbs_sizes = tuple(self.objective["batch_sizes"]) or (1, 8, 16, 32)
                        self._baseline_multi_bs_ms = self._measure_multi_bs_raw(
                            mbs_sizes, context_len=self.objective["context_len"]
                        )
                        if self._baseline_multi_bs_ms:
                            self._calibration_report["slow_multi_bs_baseline_ms"] = dict(self._baseline_multi_bs_ms)
                    except Exception:
                        self._baseline_multi_bs_ms = {}
        except Exception:
            pass

    def _collect_cold_and_cached_logits(self) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
        self.backend.flush_cache()
        cold_res = self.backend.run_workload_sample(self.prompts, max_new_tokens=1, collect_logits=True)
        cached_res = self.backend.run_workload_sample(self.prompts, max_new_tokens=1, collect_logits=True)
        return (
            cold_res.get("logits", []),
            cached_res.get("logits", []),
            cold_res.get("hidden_probes", []),
            cached_res.get("hidden_probes", []),
        )

    def _measure_arm(self, *, collect_logits: bool = False) -> tuple[list[float], list[Any], dict[str, Any]]:
        samples_ms: list[float] = []
        logits: list[Any] = []
        last_meta: dict[str, Any] = {}
        self.backend.reset_timing()
        # Three warmup passes populate prefix cache and settle GPU boost clocks after graph recapture.
        self._set_token_lock("off")
        for tok_n in (4, 8, 8):
            self.backend.run_workload_sample(self.prompts, max_new_tokens=tok_n, collect_logits=False)
        self._set_token_lock("lock")
        try:
            for _ in range(self.repetitions):
                res = self.backend.run_workload_sample(self.prompts, max_new_tokens=self.max_new_tokens, collect_logits=False)
                samples_ms.append(float(res["median_step_ms"]))
                last_meta = {
                    k: res.get(k)
                    for k in ("timing_source", "gpu_buckets", "replay_buckets", "token_lock", "forward_modes")
                }
            if len(samples_ms) >= 3:
                mean_v = statistics.mean(samples_ms)
                cv_pct = (statistics.stdev(samples_ms) / mean_v * 100.0) if mean_v > 0 else 0.0
                if 2.0 < cv_pct <= 3.5:
                    for _ in range(2):
                        res = self.backend.run_workload_sample(
                            self.prompts, max_new_tokens=self.max_new_tokens, collect_logits=False
                        )
                        samples_ms.append(float(res["median_step_ms"]))
                    samples_ms = sorted(samples_ms)[1:-1]
        finally:
            self._set_token_lock("off")
        if collect_logits:
            logits = self.backend.run_workload_sample(self.prompts, max_new_tokens=1, collect_logits=True).get("logits", [])
        return samples_ms, logits, last_meta

    def _run_bench_kernel(self, payload: dict[str, Any], t0: float) -> tuple[bool, dict[str, Any]]:
        try:
            script_src = str(payload["script_source"])
            sig = inspect.signature(self.backend.bench_kernel)
            if "gpu_lock_path" in sig.parameters:
                res = self.backend.bench_kernel(script_src, gpu_lock_path=self._gpu_lock_path)
            else:
                with self._gpu_exclusive():
                    res = self.backend.bench_kernel(script_src)
            return bool(res.get("ok")), {
                "action": "bench_kernel",
                "tier": self.tier,
                "scored": False,
                **res,
                "elapsed_s": round(time.monotonic() - t0, 4),
            }
        except Exception as exc:
            return False, {
                "action": "bench_kernel",
                "tier": self.tier,
                "scored": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

    def _run_profile_cupti(self, payload: dict[str, Any], t0: float) -> tuple[bool, dict[str, Any]]:
        if self.tier == "slow" and not bool(payload.get("allow_slow_cupti", False)):
            return False, {
                "action": "profile_cupti",
                "tier": self.tier,
                "scored": False,
                "error": (
                    "CUPTI_ISOLATION_POLICY: Slow Tier keeps a pure uncontaminated CUDA context "
                    "for high-fidelity timing. Run `profile_candidate` with `tier='fast'` instead."
                ),
                "elapsed_s": round(time.monotonic() - t0, 4),
            }
        self._ensure_engine_warmed_up()
        self._cupti_contaminated = True
        bundle_dir = payload.get("bundle_dir")
        if bundle_dir:
            self.backend.direct_swap(Path(bundle_dir), payload.get("manifest_digest"))
        default_phase = "prefill" if self.objective["mode"] == "prefill" else "decode"
        phase = str(payload.get("phase") or default_phase).lower()
        batch_size = payload.get("batch_size")
        batch_size_int = int(batch_size) if batch_size is not None else None
        try:
            sig = inspect.signature(self.backend.profile_cupti)
            kwargs: dict[str, Any] = {"max_new_tokens": 1 if phase == "prefill" else 16}
            if "phase" in sig.parameters:
                kwargs["phase"] = phase
            if "batch_size" in sig.parameters and batch_size_int is not None:
                kwargs["batch_size"] = batch_size_int
            profile = self.backend.profile_cupti(self.prompts, **kwargs)
        finally:
            if bundle_dir:
                self.backend.restore_baseline()
        return True, {
            "action": "profile_cupti",
            "tier": self.tier,
            "scored": False,
            "phase": phase,
            "batch_size": batch_size_int,
            "profile": profile,
            "elapsed_s": round(time.monotonic() - t0, 4),
        }

    def _run_noop_calibration(self, t0: float) -> tuple[bool, dict[str, Any]]:
        self._ensure_engine_warmed_up()
        b0, ref_cold, b0_meta = self._measure_arm(collect_logits=True)
        cand, cand_cold, cand_meta = self._measure_arm(collect_logits=True)
        b1, _, _ = self._measure_arm(collect_logits=False)
        aba = compute_paired_aba_ratio(b0, cand, b1)
        num = verify_logits_panel(ref_cold, cand_cold, **self._verifier_thresholds(ref_cold)) if (ref_cold and cand_cold) else {"passed": True}
        ok = bool(aba["valid"] and num["passed"] and abs(aba["speedup"] - 1.0) <= 0.02)
        return ok, {
            "action": "noop_calibration",
            "tier": self.tier,
            "paired_aba": aba,
            "numerical": num,
            "diagnostics": {"baseline": b0_meta, "candidate": cand_meta},
            "elapsed_s": round(time.monotonic() - t0, 4),
        }

    def _run_champion_multi_bs(self) -> dict[str, Any] | None:
        try:
            mbs_sizes = tuple(sorted(self._baseline_multi_bs_ms.keys())) or tuple(self.objective["batch_sizes"]) or (1, 8, 16, 32)
            c_mbs = self._measure_multi_bs_raw(mbs_sizes, context_len=self.objective["context_len"])
            ratios: dict[str, float] = {}
            vals: list[float] = []
            for bs, b_ms in sorted(self._baseline_multi_bs_ms.items()):
                c_ms = c_mbs.get(bs)
                if c_ms and c_ms > 0 and b_ms > 0:
                    sp = b_ms / c_ms
                    ratios[f"B{bs}"] = round(sp, 4)
                    vals.append(sp)
            if not vals:
                return None
            geo = math.exp(sum(math.log(v) for v in vals) / len(vals))
            return {
                "speedups": ratios,
                "geomean": round(geo, 4),
                "candidate_ms": {f"B{k}": v for k, v in sorted(c_mbs.items())},
                "baseline_ms": {f"B{k}": v for k, v in sorted(self._baseline_multi_bs_ms.items())},
            }
        except Exception:
            return None

    def _run_evaluate_candidate(self, payload: dict[str, Any], t0: float) -> tuple[bool, dict[str, Any]]:
        self._ensure_engine_warmed_up()
        bundle_dir = Path(payload["bundle_dir"])
        manifest_digest = payload.get("manifest_digest")
        pure_prefill = bool(self.objective["mode"] == "prefill" and self.objective.get("skip_decode_timing"))
        pf_eval_plan = self._sample_prefill_eval_plan() if pure_prefill else None
        pf_reps = 3 if (pf_eval_plan and len(pf_eval_plan) >= 2) else max(3, min(5, self.repetitions))
        if pure_prefill:
            b0, b0_meta = self._measure_prefill_arm(reps=pf_reps, eval_plan=pf_eval_plan)
        else:
            b0, _, b0_meta = self._measure_arm(collect_logits=False)
        b0_med = statistics.median(b0)
        if self._anchor_baseline_ms is None:
            self._anchor_baseline_ms = b0_med
        anchor_drift_pct = (b0_med - self._anchor_baseline_ms) / max(1e-9, self._anchor_baseline_ms) * 100.0
        baseline_anchor = {
            "anchor_ms": round(self._anchor_baseline_ms, 4),
            "observed_b0_ms": round(b0_med, 4),
            "drift_pct": round(anchor_drift_pct, 3),
            "contaminated": abs(anchor_drift_pct) > 15.0,
        }
        if self._cached_ref_probes is not None:
            ref_cold = self._cached_ref_probes["cold"]
            ref_cached = self._cached_ref_probes["cached"]
            ref_h_cold = self._cached_ref_probes["h_cold"]
            ref_h_cached = self._cached_ref_probes["h_cached"]
            ref_decode8 = self._cached_ref_probes["decode8"]
        else:
            ref_cold, ref_cached, ref_h_cold, ref_h_cached = self._collect_cold_and_cached_logits()
            ref_decode8 = (
                self.backend.collect_multistep_decode_probe(self.prompts, steps=8)
                if (self.tier == "slow" and not pure_prefill)
                else []
            )

        base_cold_pf_ms = (
            round(b0_med, 3)
            if pure_prefill
            else (
                self._measure_cold_prefill_ms(reps=2 if self.tier == "fast" else 3)
                if self.objective["mode"] in ("prefill", "joint")
                else None
            )
        )
        swap_info = self.backend.direct_swap(bundle_dir, manifest_digest)
        cand_ms: list[float] | None = None
        cand_meta: dict[str, Any] = {}
        cand_multi_bs: dict[str, Any] | None = None
        cand_cold_pf_ms: float | None = None
        kv_gate: dict[str, Any] = {"passed": True}
        try:
            cand_cold, cand_cached, cand_h_cold, cand_h_cached = self._collect_cold_and_cached_logits()
            cand_decode8 = (
                self.backend.collect_multistep_decode_probe(self.prompts, steps=8)
                if (self.tier == "slow" and not pure_prefill)
                else []
            )
            if ref_cold and cand_cold and ref_cached and cand_cached:
                kv_gate = verify_kv_preservation(
                    ref_cold, cand_cold, ref_cached, cand_cached, **self._verifier_thresholds(ref_cold)
                )
            if self.tier == "slow" and not pure_prefill and ref_decode8 and cand_decode8:
                decode_gate = verify_multistep_decode(ref_decode8, cand_decode8, **self._calibrated_decode_thresholds)
                kv_gate["multistep_decode_check"] = decode_gate
                kv_gate["passed"] = bool(kv_gate["passed"] and decode_gate["passed"])
            if self.tier == "fast" and ref_h_cold and cand_h_cold and ref_h_cached and cand_h_cached:
                ht = self._calibrated_hidden_thresholds
                h_cold = verify_hidden_state_panel(ref_h_cold, cand_h_cold, min_cosine=ht["min_cosine"], max_rel_l2=ht["max_rel_l2"])
                h_cached = verify_hidden_state_panel(ref_h_cached, cand_h_cached, min_cosine=ht["min_cosine"], max_rel_l2=ht["max_rel_l2"])
                kv_gate["hidden_state_check"] = {
                    "passed": bool(h_cold["passed"] and h_cached["passed"]),
                    "cold_hidden": h_cold,
                    "cached_hidden": h_cached,
                }
                kv_gate["passed"] = bool(kv_gate["passed"] and kv_gate["hidden_state_check"]["passed"])

            if kv_gate["passed"]:
                if pure_prefill:
                    cand_ms, cand_meta = self._measure_prefill_arm(reps=pf_reps, eval_plan=pf_eval_plan)
                    cand_cold_pf_ms = round(statistics.median(cand_ms), 3) if cand_ms else None
                else:
                    cand_ms, _, cand_meta = self._measure_arm(collect_logits=False)
                    if self.objective["mode"] in ("prefill", "joint"):
                        cand_cold_pf_ms = self._measure_cold_prefill_ms(reps=2 if self.tier == "fast" else 3)
                    need_multi_bs_for_score = (
                        self.tier == "slow"
                        and len(self.objective["batch_sizes"]) >= 2
                        and self.objective["mode"] in ("decode", "joint")
                        and bool(self._baseline_multi_bs_ms)
                    )
                    champ_trigger_multi_bs = (
                        self.tier == "slow"
                        and bool(self._baseline_multi_bs_ms)
                        and bool(cand_ms)
                        and (b0_med / max(1e-9, statistics.median(cand_ms))) >= (self._best_slow_speedup - 0.005)
                    )
                    if need_multi_bs_for_score or champ_trigger_multi_bs:
                        cand_multi_bs = self._run_champion_multi_bs()
        finally:
            restore_info = self.backend.restore_baseline()

        cid = payload.get("candidate_id", bundle_dir.name)
        base_receipt = {
            "action": "evaluate_candidate",
            "tier": self.tier,
            "candidate_id": cid,
            "manifest_digest": manifest_digest,
            "swap": swap_info,
            "restore": restore_info,
            "kv_verification": kv_gate,
            "baseline_anchor": baseline_anchor,
            "calibration": self._calibration_report or None,
            "cupti_contaminated": self._cupti_contaminated,
            "diagnostics": {"baseline": b0_meta, "candidate": cand_meta},
        }
        if not kv_gate["passed"] or not cand_ms:
            return False, {
                **base_receipt,
                "paired_aba": None,
                "fail_fast": True,
                "speedup": None,
                "valid": False,
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        if pure_prefill:
            b1, _ = self._measure_prefill_arm(reps=pf_reps, eval_plan=pf_eval_plan)
        else:
            b1, _, _ = self._measure_arm(collect_logits=False)
        aba = compute_paired_aba_ratio(b0, cand_ms, b1)
        if not aba["valid"] and aba["max_cv_pct"] <= 2.0 and 3.0 < aba["drift_pct"] <= 5.0:
            if pure_prefill:
                b1_retry, _ = self._measure_prefill_arm(reps=pf_reps, eval_plan=pf_eval_plan)
            else:
                b1_retry, _, _ = self._measure_arm(collect_logits=False)
            aba_retry = compute_paired_aba_ratio(b0, cand_ms, b1_retry)
            if aba_retry["valid"] or aba_retry["drift_pct"] < aba["drift_pct"]:
                aba = aba_retry

        if pure_prefill:
            pf_sp = float(aba["speedup"])
            prefill_guard = {
                "baseline_ms": round(float(aba["baseline_median_ms"]), 3),
                "candidate_ms": round(float(aba["candidate_median_ms"]), 3),
                "speedup": round(pf_sp, 4),
                "cold_cache": True,
                "paired_aba": True,
                "passed": True,
                "min_speedup": None,
            }
        else:
            base_ext_ms = base_cold_pf_ms if base_cold_pf_ms is not None else self._extract_extend_ms(b0_meta)
            cand_ext_ms = cand_cold_pf_ms if cand_cold_pf_ms is not None else self._extract_extend_ms(cand_meta)
            pf_sp = None
            if base_ext_ms >= 5.0 and cand_ext_ms > 0.0:
                pf_sp = base_ext_ms / cand_ext_ms
                prefill_guard = {
                    "baseline_ms": round(base_ext_ms, 3),
                    "candidate_ms": round(cand_ext_ms, 3),
                    "speedup": round(pf_sp, 4),
                    "cold_cache": base_cold_pf_ms is not None,
                    "passed": (pf_sp >= self.objective["prefill_min_speedup"]) if self.tier == "slow" else True,
                    "min_speedup": self.objective["prefill_min_speedup"] if self.tier == "slow" else None,
                }
            else:
                prefill_guard = {"passed": True, "skipped": True}

        obj_res = compute_objective_score(
            self.objective,
            decode_speedup=float(aba["speedup"]),
            prefill_speedup=pf_sp,
            multi_bs_geomean=(cand_multi_bs.get("geomean") if isinstance(cand_multi_bs, dict) else None),
            tier=self.tier,
        )
        passed = bool(aba["valid"] and kv_gate["passed"] and obj_res["passed"] and not baseline_anchor["contaminated"])
        if passed and self.tier == "slow" and obj_res["score"] > self._best_slow_speedup:
            self._best_slow_speedup = float(obj_res["score"])
        return passed, {
            **base_receipt,
            "paired_aba": aba,
            "prefill": prefill_guard,
            "multi_bs": cand_multi_bs,
            "objective": obj_res,
            "speedup": obj_res["score"] if passed else None,
            "valid": passed,
            "elapsed_s": round(time.monotonic() - t0, 4),
        }

    def _run_benchmark_matrix(self, payload: dict[str, Any], t0: float) -> tuple[bool, dict[str, Any]]:
        self._ensure_engine_warmed_up()
        bundle_dir = payload.get("bundle_dir")
        if bundle_dir:
            self.backend.direct_swap(Path(bundle_dir), payload.get("manifest_digest"))
        rows = []
        try:
            reps = int(payload.get("repetitions", 3))
            max_new = int(payload.get("max_new_tokens", 32))
            seed_text = self.prompts[0]
            for case in payload.get("cases") or []:
                bs, approx_toks = int(case["batch_size"]), int(case["context_len"])
                target_chars = max(64, approx_toks * 4)
                base_p = (seed_text * ((target_chars // max(1, len(seed_text))) + 2))[:target_chars]
                batch_prompts = [f"[req-{i}] " + base_p for i in range(bs)]
                self.backend.run_workload_sample(batch_prompts, max_new_tokens=4, collect_logits=False)
                step_ms_list, tps_list, last_buckets = [], [], {}
                for _ in range(reps):
                    r = self.backend.run_workload_sample(batch_prompts, max_new_tokens=max_new, collect_logits=False)
                    step_ms_list.append(float(r["median_step_ms"]))
                    tps_list.append(float(r["tokens_per_s"]))
                    last_buckets = r.get("gpu_buckets") or {}
                med_tps = statistics.median(tps_list)
                rows.append(
                    {
                        "batch_size": bs,
                        "context_len": approx_toks,
                        "median_step_ms": round(statistics.median(step_ms_list), 4),
                        "samples_ms": [round(x, 4) for x in step_ms_list],
                        "median_output_tps": round(med_tps, 2),
                        "per_user_tps": round(med_tps / max(1, bs), 2),
                        "gpu_buckets": last_buckets,
                    }
                )
        finally:
            if bundle_dir:
                self.backend.restore_baseline()
        return True, {
            "action": "benchmark_matrix",
            "tier": self.tier,
            "candidate_id": payload.get("candidate_id", "baseline"),
            "rows": rows,
            "elapsed_s": round(time.monotonic() - t0, 4),
        }

    def execute_job(self, payload: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        action = payload.get("action", "evaluate_candidate")
        t0 = time.monotonic()
        if action == "bench_kernel":
            return self._run_bench_kernel(payload, t0)
        with self._gpu_exclusive():
            try:
                if action == "profile_cupti":
                    return self._run_profile_cupti(payload, t0)
                if action == "noop_calibration":
                    return self._run_noop_calibration(t0)
                if action == "evaluate_candidate":
                    return self._run_evaluate_candidate(payload, t0)
                if action == "benchmark_matrix":
                    return self._run_benchmark_matrix(payload, t0)
                raise ValueError(f"Unsupported job action: {action!r}")
            except Exception as exc:
                try:
                    self.backend.restore_baseline()
                except Exception:
                    pass
                return False, {
                    "action": action,
                    "tier": self.tier,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "elapsed_s": round(time.monotonic() - t0, 4),
                }

    def _finish_claimed_job(self, running_path: Path, data: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        ok, res = self.execute_job(data["payload"])
        self._job_durations.append(time.monotonic() - t0)
        if len(self._job_durations) > 64:
            self._job_durations = self._job_durations[-64:]
        receipt = self.queue.complete(running_path, res, ok=ok)
        self._publish_heartbeat()
        return receipt

    def process_one_queued_job(self) -> dict[str, Any] | None:
        claimed = self.queue.claim_next()
        return self._finish_claimed_job(*claimed) if claimed is not None else None

    def run_forever(self, poll_interval_s: float = 0.2, heartbeat_interval_s: float = 10.0) -> None:
        self._publish_heartbeat()
        last_hb = time.monotonic()
        max_parallel_bench = 4
        bench_pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_parallel_bench, thread_name_prefix="kbench")
        inflight_bench: set[concurrent.futures.Future[Any]] = set()
        try:
            while not self._stop.is_set():
                if inflight_bench:
                    for f in [f for f in inflight_bench if f.done()]:
                        inflight_bench.discard(f)
                        try:
                            f.result()
                        except Exception:
                            pass
                        last_hb = time.monotonic()
                claimed = self.queue.claim_next()
                if claimed is None:
                    now = time.monotonic()
                    if now - last_hb >= heartbeat_interval_s:
                        self._publish_heartbeat()
                        last_hb = now
                    time.sleep(poll_interval_s)
                    continue
                running_path, data = claimed
                act = (data.get("payload") or {}).get("action", "evaluate_candidate")
                if act == "bench_kernel":
                    while len(inflight_bench) >= max_parallel_bench and not self._stop.is_set():
                        done_set, _ = concurrent.futures.wait(
                            inflight_bench, timeout=0.2, return_when=concurrent.futures.FIRST_COMPLETED
                        )
                        inflight_bench.difference_update(done_set)
                    inflight_bench.add(bench_pool.submit(self._finish_claimed_job, running_path, data))
                else:
                    self._finish_claimed_job(running_path, data)
                last_hb = time.monotonic()
        finally:
            bench_pool.shutdown(wait=False)

    def _publish_heartbeat(self) -> None:
        med_s = statistics.median(self._job_durations) if self._job_durations else None
        self.registry.publish_heartbeat(
            self.tier,
            {
                "status": "ready",
                "hostname": socket.gethostname(),
                "pid": os.getpid(),
                "queue_depth": self.queue.queue_depth(),
                "median_job_s": round(med_s, 3) if med_s is not None else None,
                "backend": self.backend.info(),
            },
        )

    def stop(self) -> None:
        self._stop.set()
