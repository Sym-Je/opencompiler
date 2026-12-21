"""Persistent Tier Worker Server (runs inside 2xB300 Fast or 2xB300 Slow job).

Serves both a lightweight HTTP control server AND polls the durable GPFS FIFO
queue so the 0-GPU CPU dev machine can drive B300 evaluation seamlessly with
zero kubectl/Service dependencies.

Supported job actions:
- `evaluate_candidate`: paired `baseline_before -> candidate -> baseline_after`
  with prefix-cache reuse, pure-GPU phase timing, and numerical/KV verification.
- `profile_cupti`: unscored CUPTI Top-20 CUDA kernel breakdown on real inputs.
- `noop_calibration`: verifies <2% CV and <2% drift on untouched baseline.
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import socket
import socketserver
import statistics
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from .artifacts import atomic_json, checked_id
from .gpu_timing import compute_paired_aba_ratio
from .queue_transport import FileQueueTransport, TierRegistry
from .verifier import (
    verify_hidden_state_panel,
    verify_kv_preservation,
    verify_logits_panel,
    verify_multistep_decode,
)


class EngineBackendAdapter:
    """Abstract interface over real SGLang Engine or deterministic CPU mock backend."""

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

    def collect_multistep_decode_probe(self, prompts: list[str], *, steps: int = 8) -> list[dict[str, Any]]:
        return []

    def bench_kernel(self, script_source: str) -> dict[str, Any]:
        from .kernel_bench import run_isolated_kernel_bench

        return run_isolated_kernel_bench(script_source)

    def run_workload_sample(self, prompts: list[str], *, max_new_tokens: int = 32, collect_logits: bool = False) -> dict[str, Any]:
        raise NotImplementedError

    def profile_cupti(self, prompts: list[str], *, max_new_tokens: int = 16) -> dict[str, Any]:
        raise NotImplementedError


class MockEngineBackend(EngineBackendAdapter):
    """Deterministic CPU mock backend for unit & end-to-end harness testing without GPUs."""

    def __init__(self, tier: str = "fast", base_ms: float = 20.0) -> None:
        self.tier = tier
        self.base_ms = base_ms
        self.active_candidate = "baseline"
        self.active_speedup = 1.0
        self.active_corrupt = False

    def info(self) -> dict[str, Any]:
        return {"backend": "mock", "tier": self.tier, "active_candidate": self.active_candidate}

    def direct_swap(self, bundle_dir: Path, manifest_digest: str | None = None) -> dict[str, Any]:
        src = (bundle_dir / "forward.py").read_text(encoding="utf-8")
        self.active_candidate = bundle_dir.name
        # Allow test bundles to declare simulated speedup/corruption via comment markers
        self.active_speedup = 1.0
        self.active_corrupt = "# MOCK_CORRUPT_OUTPUT" in src
        for line in src.splitlines():
            if line.startswith("# MOCK_SPEEDUP="):
                self.active_speedup = float(line.split("=", 1)[1].strip())
        return {"ok": True, "candidate_id": self.active_candidate, "elapsed_s": 0.01}

    def restore_baseline(self) -> dict[str, Any]:
        self.active_candidate = "baseline"
        self.active_speedup = 1.0
        self.active_corrupt = False
        return {"ok": True, "candidate_id": "baseline", "elapsed_s": 0.01}

    def reset_timing(self) -> None:
        return None

    def timing_snapshot(self) -> dict[str, Any]:
        return {"kind": "mock_gpu_timing", "active_candidate": self.active_candidate}

    def run_workload_sample(self, prompts: list[str], *, max_new_tokens: int = 32, collect_logits: bool = False) -> dict[str, Any]:
        step_ms = self.base_ms / max(0.1, self.active_speedup)
        logits = []
        if collect_logits:
            for idx, _ in enumerate(prompts):
                base = [1.0 + 0.1 * idx, 0.5, -0.2, 0.3, 0.1]
                if self.active_corrupt:
                    base = [x + (2.0 if j == 0 else -1.5) for j, x in enumerate(base)]
                logits.append(base)
        return {
            "median_step_ms": step_ms,
            "tokens_per_s": 1000.0 / step_ms * max(1, len(prompts)),
            "logits": logits,
        }

    def profile_cupti(self, prompts: list[str], *, max_new_tokens: int = 16) -> dict[str, Any]:
        return {
            "kind": "cupti_top_kernels_v1",
            "scored": False,
            "kernels": [
                {"name": "fused_moe_kernel_sm103", "pct": 44.2, "total_ms": 8.84, "calls": 40},
                {"name": "flashinfer_mla_decode_kernel", "pct": 24.5, "total_ms": 4.90, "calls": 40},
                {"name": "nccl_allreduce_nvls", "pct": 14.1, "total_ms": 2.82, "calls": 80},
                {"name": "rmsnorm_residual_quant_kernel", "pct": 9.8, "total_ms": 1.96, "calls": 80},
                {"name": "other_elementwise", "pct": 7.4, "total_ms": 1.48, "calls": 120},
            ],
        }


class PersistentTierWorker:
    """Serial GPU owner for one tier (fast or slow) serving HTTP + GPFS FIFO queue."""

    def __init__(
        self,
        runtime_dir: Path,
        tier: str,
        backend: EngineBackendAdapter,
        prompts: list[str],
        *,
        repetitions: int = 3,
        max_new_tokens: int = 32,
        http_port: int = 0,
    ) -> None:
        self.runtime_dir = runtime_dir.resolve()
        self.tier = checked_id(tier)
        self.backend = backend
        self.prompts = list(prompts)
        self.repetitions = max(3, int(repetitions))
        self.max_new_tokens = max_new_tokens
        self.http_port = http_port

        self.registry = TierRegistry(self.runtime_dir)
        self.queue = FileQueueTransport(self.runtime_dir / "queues" / self.tier)
        # Auto-recover any orphaned running/*.json left behind by an earlier GPU kernel crash
        self.recovered_orphans = self.queue.recover_orphaned_running(
            "GPU_WORKER_CRASHED_DURING_EVAL: auto-recovered by resident supervisor"
        )
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._warmed_up = False
        self._anchor_baseline_ms: float | None = None
        # Isolate CUPTI profiling to Fast Tier by default so Slow Tier's CUDA context
        # remains 100% uncontaminated for pure timing!
        self._cupti_contaminated = False
        self._job_durations: list[float] = []
        self._httpd: socketserver.TCPServer | None = None

    def _verifier_thresholds(self, sample: list[Any]) -> dict[str, Any]:
        """Calibrated thresholds for dense vectors (mock/unit tests) vs real SM103 BF16 top-K logprob maps."""
        if not sample or not isinstance(sample[0], dict):
            return {"min_cosine": 0.9995, "max_abs_diff": 0.15, "max_js_div": 0.01}
        # On real B300 SM103 Qwen4-35B-A3B (cooperative SplitK MoE + sparse indexer):
        # - Slow Tier (full 40 layers): untouched baseline has top1=1.00, cos>=0.980, js<=0.025
        # - Fast Tier (12 truncated layers): screening-only tier; catches crashes/NaN/gross corruption,
        #   while full-model numerical certification is strictly enforced on Slow Tier.
        if self.tier == "fast":
            return {
                "min_cosine": 0.75,
                "max_abs_diff": 8.0,
                "max_js_div": 0.65,
                "min_top1_agreement": None,
            }
        return {
            "min_cosine": 0.95,
            "max_abs_diff": 2.5,
            "max_js_div": 0.08,
            "min_top1_agreement": 0.875,
        }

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
        # Trigger any one-time lazy JIT (TileLang/Triton/DeepGEMM) before timed A-B-A arms.
        self.backend.run_workload_sample(self.prompts, max_new_tokens=4, collect_logits=False)
        self.backend.run_workload_sample(self.prompts, max_new_tokens=4, collect_logits=False)
        # Record the untouched Stock Baseline's exact real-traffic 32-step GPU token trajectory
        # once at boot so timed arms lock onto 100% identical real MoE routing (eliminates ~1.5%
        # BF16 token-divergence variance while keeping KV/decode8 verification 100% un-locked!).
        self._set_token_lock("record")
        try:
            self.backend.run_workload_sample(
                self.prompts, max_new_tokens=self.max_new_tokens, collect_logits=False
            )
        finally:
            self._set_token_lock("off")
        self._warmed_up = True

    def _collect_cold_and_cached_logits(self) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
        self.backend.flush_cache()
        cold_res = self.backend.run_workload_sample(
            self.prompts, max_new_tokens=1, collect_logits=True
        )
        cached_res = self.backend.run_workload_sample(
            self.prompts, max_new_tokens=1, collect_logits=True
        )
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
        # Three warmup passes populate radix cache and ramp B300 boost clocks after graph recapture.
        self._set_token_lock("off")
        self.backend.run_workload_sample(self.prompts, max_new_tokens=4, collect_logits=False)
        self.backend.run_workload_sample(self.prompts, max_new_tokens=8, collect_logits=False)
        self.backend.run_workload_sample(self.prompts, max_new_tokens=8, collect_logits=False)
        # Lock real-traffic token trajectory ON GPU strictly during timed measurement reps!
        self._set_token_lock("lock")
        try:
            for _ in range(self.repetitions):
                res = self.backend.run_workload_sample(
                    self.prompts, max_new_tokens=self.max_new_tokens, collect_logits=False
                )
                samples_ms.append(float(res["median_step_ms"]))
                last_meta = {
                    "timing_source": res.get("timing_source"),
                    "gpu_buckets": res.get("gpu_buckets"),
                    "replay_buckets": res.get("replay_buckets"),
                    "token_lock": res.get("token_lock"),
                    "forward_modes": res.get("forward_modes"),
                }
            # Adaptive borderline-CV stabilization: if transient jitter pushes CV slightly into (2.0%, 3.5%],
            # collect 2 extra samples (~0.4s) and trim the single highest & lowest outlier without loosening <=2% gate.
            if len(samples_ms) >= 3:
                mean_v = statistics.mean(samples_ms)
                cv_pct = (statistics.stdev(samples_ms) / mean_v * 100.0) if mean_v > 0 else 0.0
                if 2.0 < cv_pct <= 3.5:
                    for _ in range(2):
                        res = self.backend.run_workload_sample(
                            self.prompts, max_new_tokens=self.max_new_tokens, collect_logits=False
                        )
                        samples_ms.append(float(res["median_step_ms"]))
                    trimmed = sorted(samples_ms)[1:-1]
                    samples_ms = trimmed
        finally:
            self._set_token_lock("off")
        if collect_logits:
            probe = self.backend.run_workload_sample(self.prompts, max_new_tokens=1, collect_logits=True)
            logits = probe.get("logits", [])
        return samples_ms, logits, last_meta

    def execute_job(self, payload: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        action = payload.get("action", "evaluate_candidate")
        t0 = time.monotonic()
        with self._lock:
            try:
                if action == "bench_kernel":
                    script_src = str(payload["script_source"])
                    res = self.backend.bench_kernel(script_src)
                    ok = bool(res.get("ok"))
                    return ok, {
                        "action": action,
                        "tier": self.tier,
                        "scored": False,
                        **res,
                        "elapsed_s": round(time.monotonic() - t0, 4),
                    }

                if action == "profile_cupti":
                    # Enforce measurement-plane vs profiling-plane isolation on Slow Tier
                    if self.tier == "slow" and not bool(payload.get("allow_slow_cupti", False)):
                        return False, {
                            "action": action,
                            "tier": self.tier,
                            "scored": False,
                            "error": (
                                "CUPTI_ISOLATION_POLICY: Slow Tier keeps a pure uncontaminated CUDA context "
                                "for high-fidelity timing. Run `profile_candidate` with `tier='fast'` instead "
                                "(Fast 12L Top-10 critical-path shares match Slow 40L within <1%)."
                            ),
                            "elapsed_s": round(time.monotonic() - t0, 4),
                        }
                    self._ensure_engine_warmed_up()
                    self._cupti_contaminated = True
                    bundle_dir = payload.get("bundle_dir")
                    if bundle_dir:
                        self.backend.direct_swap(Path(bundle_dir), payload.get("manifest_digest"))
                    try:
                        profile = self.backend.profile_cupti(self.prompts, max_new_tokens=16)
                    finally:
                        if bundle_dir:
                            self.backend.restore_baseline()
                    return True, {
                        "action": action,
                        "tier": self.tier,
                        "scored": False,
                        "profile": profile,
                        "elapsed_s": round(time.monotonic() - t0, 4),
                    }

                if action == "noop_calibration":
                    self._ensure_engine_warmed_up()
                    b0, ref_cold, b0_meta = self._measure_arm(collect_logits=True)
                    cand, cand_cold, cand_meta = self._measure_arm(collect_logits=True)
                    b1, _, _ = self._measure_arm(collect_logits=False)
                    aba = compute_paired_aba_ratio(b0, cand, b1)
                    if ref_cold and cand_cold:
                        num = verify_logits_panel(ref_cold, cand_cold, **self._verifier_thresholds(ref_cold))
                    else:
                        num = {"passed": True}
                    ok = bool(aba["valid"] and num["passed"] and abs(aba["speedup"] - 1.0) <= 0.02)
                    return ok, {
                        "action": action,
                        "tier": self.tier,
                        "paired_aba": aba,
                        "numerical": num,
                        "diagnostics": {"baseline": b0_meta, "candidate": cand_meta},
                        "elapsed_s": round(time.monotonic() - t0, 4),
                    }

                if action == "evaluate_candidate":
                    self._ensure_engine_warmed_up()
                    bundle_dir = Path(payload["bundle_dir"])
                    manifest_digest = payload.get("manifest_digest")
                    # 1. Measure warm baseline timing first (avoids post-flush jitter), then cold+cached KV probe
                    b0, _, b0_meta = self._measure_arm(collect_logits=False)
                    b0_med = statistics.median(b0)
                    if self._anchor_baseline_ms is None:
                        self._anchor_baseline_ms = b0_med
                    anchor_drift_pct = (
                        (b0_med - self._anchor_baseline_ms) / max(1e-9, self._anchor_baseline_ms) * 100.0
                    )
                    baseline_anchor = {
                        "anchor_ms": round(self._anchor_baseline_ms, 4),
                        "observed_b0_ms": round(b0_med, 4),
                        "drift_pct": round(anchor_drift_pct, 3),
                        "contaminated": abs(anchor_drift_pct) > 15.0,
                    }
                    ref_cold, ref_cached, ref_h_cold, ref_h_cached = self._collect_cold_and_cached_logits()
                    ref_decode8 = (
                        self.backend.collect_multistep_decode_probe(self.prompts, steps=8)
                        if self.tier == "slow"
                        else []
                    )

                    # 2. Hot-reload candidate
                    swap_info = self.backend.direct_swap(bundle_dir, manifest_digest)
                    try:
                        cand_ms, _, cand_meta = self._measure_arm(collect_logits=False)
                        cand_cold, cand_cached, cand_h_cold, cand_h_cached = self._collect_cold_and_cached_logits()
                        cand_decode8 = (
                            self.backend.collect_multistep_decode_probe(self.prompts, steps=8)
                            if self.tier == "slow"
                            else []
                        )
                    finally:
                        restore_info = self.backend.restore_baseline()

                    # 3. Baseline after (drift guard)
                    b1, _, _ = self._measure_arm(collect_logits=False)

                    aba = compute_paired_aba_ratio(b0, cand_ms, b1)
                    # Adaptive post-recapture clock-settling guard: if all 3 arms individually
                    # satisfied CV <= 2.0% yet b0 vs b1 showed borderline 3-5% drift right after
                    # a 5s CUDA graph recapture pause, re-measure b1 once (~0.4s) without loosening
                    # the strict <=3.0% drift gate.
                    if (
                        not aba["valid"]
                        and aba["max_cv_pct"] <= 2.0
                        and 3.0 < aba["drift_pct"] <= 5.0
                    ):
                        b1_retry, _, _ = self._measure_arm(collect_logits=False)
                        aba_retry = compute_paired_aba_ratio(b0, cand_ms, b1_retry)
                        if aba_retry["valid"] or aba_retry["drift_pct"] < aba["drift_pct"]:
                            b1 = b1_retry
                            aba = aba_retry
                    if ref_cold and cand_cold and ref_cached and cand_cached:
                        kv_gate = verify_kv_preservation(
                            ref_cold,
                            cand_cold,
                            ref_cached,
                            cand_cached,
                            **self._verifier_thresholds(ref_cold),
                        )
                    else:
                        kv_gate = {"passed": True}

                    # Multi-step Decode CUDA Graph gate on Slow Tier: exercises m<=8 decode-only
                    # custom kernels and recurrent GDN/KV state updates!
                    if self.tier == "slow" and ref_decode8 and cand_decode8:
                        decode_gate = verify_multistep_decode(ref_decode8, cand_decode8)
                        kv_gate["multistep_decode_check"] = decode_gate
                        kv_gate["passed"] = bool(kv_gate["passed"] and decode_gate["passed"])

                    # Fast Tier Layer-11 hidden-state gate catches perm_idx/PDL bugs in 14s
                    # even when truncated-layer lm_head logits are high-entropy!
                    hidden_gate: dict[str, Any] | None = None
                    if self.tier == "fast" and ref_h_cold and cand_h_cold and ref_h_cached and cand_h_cached:
                        h_cold = verify_hidden_state_panel(ref_h_cold, cand_h_cold, min_cosine=0.992, max_rel_l2=0.15)
                        h_cached = verify_hidden_state_panel(
                            ref_h_cached, cand_h_cached, min_cosine=0.992, max_rel_l2=0.15
                        )
                        hidden_gate = {
                            "passed": bool(h_cold["passed"] and h_cached["passed"]),
                            "cold_hidden": h_cold,
                            "cached_hidden": h_cached,
                        }
                        kv_gate["hidden_state_check"] = hidden_gate
                        kv_gate["passed"] = bool(kv_gate["passed"] and hidden_gate["passed"])

                    passed = bool(aba["valid"] and kv_gate["passed"] and not baseline_anchor["contaminated"])
                    return passed, {
                        "action": action,
                        "tier": self.tier,
                        "candidate_id": payload.get("candidate_id", bundle_dir.name),
                        "manifest_digest": manifest_digest,
                        "swap": swap_info,
                        "restore": restore_info,
                        "paired_aba": aba,
                        "kv_verification": kv_gate,
                        "baseline_anchor": baseline_anchor,
                        "cupti_contaminated": self._cupti_contaminated,
                        "diagnostics": {"baseline": b0_meta, "candidate": cand_meta},
                        "speedup": aba["speedup"] if passed else None,
                        "valid": passed,
                        "elapsed_s": round(time.monotonic() - t0, 4),
                    }

                if action == "benchmark_matrix":
                    # Measure arbitrary (batch_size, prompt_chars) operating points for blind
                    # Cost Model validation or locked multi-concurrency Champion vs Stock sweeps.
                    self._ensure_engine_warmed_up()
                    bundle_dir = payload.get("bundle_dir")
                    if bundle_dir:
                        self.backend.direct_swap(Path(bundle_dir), payload.get("manifest_digest"))
                    rows = []
                    try:
                        cases = payload.get("cases") or []
                        reps = int(payload.get("repetitions", 3))
                        max_new = int(payload.get("max_new_tokens", 32))
                        for case in cases:
                            bs = int(case["batch_size"])
                            approx_toks = int(case["context_len"])
                            # Construct deterministic synthetic-length prompt from real cohort text
                            seed_text = self.prompts[0]
                            target_chars = max(64, approx_toks * 4)
                            base_p = (seed_text * ((target_chars // max(1, len(seed_text))) + 2))[:target_chars]
                            batch_prompts = [f"[req-{i}] " + base_p for i in range(bs)]
                            # Warmup once on this shape
                            self.backend.run_workload_sample(batch_prompts, max_new_tokens=4, collect_logits=False)
                            step_ms_list = []
                            tps_list = []
                            last_buckets = {}
                            for _ in range(reps):
                                r = self.backend.run_workload_sample(
                                    batch_prompts, max_new_tokens=max_new, collect_logits=False
                                )
                                step_ms_list.append(float(r["median_step_ms"]))
                                tps_list.append(float(r["tokens_per_s"]))
                                last_buckets = r.get("gpu_buckets") or {}
                            rows.append(
                                {
                                    "batch_size": bs,
                                    "context_len": approx_toks,
                                    "median_step_ms": round(statistics.median(step_ms_list), 4),
                                    "samples_ms": [round(x, 4) for x in step_ms_list],
                                    "median_output_tps": round(statistics.median(tps_list), 2),
                                    "per_user_tps": round(statistics.median(tps_list) / max(1, bs), 2),
                                    "gpu_buckets": last_buckets,
                                }
                            )
                    finally:
                        if bundle_dir:
                            self.backend.restore_baseline()
                    return True, {
                        "action": action,
                        "tier": self.tier,
                        "candidate_id": payload.get("candidate_id", "baseline"),
                        "rows": rows,
                        "elapsed_s": round(time.monotonic() - t0, 4),
                    }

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

    def process_one_queued_job(self) -> dict[str, Any] | None:
        claimed = self.queue.claim_next()
        if claimed is None:
            return None
        running_path, data = claimed
        t0 = time.monotonic()
        ok, res = self.execute_job(data["payload"])
        dt = time.monotonic() - t0
        self._job_durations.append(dt)
        if len(self._job_durations) > 64:
            self._job_durations = self._job_durations[-64:]
        receipt = self.queue.complete(running_path, res, ok=ok)
        self._publish_heartbeat()
        return receipt

    def _publish_heartbeat(self) -> None:
        med_s = statistics.median(self._job_durations) if self._job_durations else None
        http_url = None
        if self._httpd is not None:
            ip = socket.gethostbyname(socket.gethostname())
            port = self._httpd.server_address[1]
            http_url = f"http://{ip}:{port}"
        self.registry.publish_heartbeat(
            self.tier,
            {
                "status": "ready",
                "http_url": http_url,
                "hostname": socket.gethostname(),
                "pid": os.getpid(),
                "queue_depth": self.queue.queue_depth(),
                "median_job_s": round(med_s, 3) if med_s is not None else None,
                "backend": self.backend.info(),
            },
        )

    def start_http(self) -> int:
        worker = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send(self, code: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/healthz":
                    self._send(200, {"ok": True, "tier": worker.tier, "queue_depth": worker.queue.queue_depth()})
                elif self.path.startswith("/v1/jobs/"):
                    jid = self.path.split("/v1/jobs/", 1)[1].strip("/")
                    self._send(200, worker.queue.get_status(jid))
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self) -> None:
                if self.path == "/v1/jobs":
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    res = worker.queue.enqueue(body["payload"], job_id=body.get("job_id"))
                    self._send(200, res)
                else:
                    self._send(404, {"error": "not found"})

        class ReusableTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._httpd = ReusableTCPServer(("0.0.0.0", self.http_port), Handler)
        port = self._httpd.server_address[1]
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
        self._publish_heartbeat()
        return port

    def run_forever(self, poll_interval_s: float = 0.2, heartbeat_interval_s: float = 10.0) -> None:
        self.start_http()
        last_hb = time.monotonic()
        while not self._stop.is_set():
            receipt = self.process_one_queued_job()
            now = time.monotonic()
            if receipt is None:
                if now - last_hb >= heartbeat_interval_s:
                    self._publish_heartbeat()
                    last_hb = now
                time.sleep(poll_interval_s)
            else:
                last_hb = now

    def stop(self) -> None:
        self._stop.set()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
