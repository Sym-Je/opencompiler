"""vLLM V1 Worker Extension for OpenCompiler persistent transactional hot-reloading.

Loaded natively via vLLM's official `worker_extension_cls` hook (zero upstream vLLM edits):
  LLM(..., worker_extension_cls="opencompiler.engine.vllm_worker_ext.OpenCompilerVLLMWorkerExtension")

Invoked across all TP / EP / DP GPU workers atomically via `llm.collective_rpc("oc_rpc", args=(req,))`.
Reuses OpenCompiler's engine-agnostic CandidateSlot, PhaseTimingCollector, and CUPTI critical-path analyzer.
"""

from __future__ import annotations

import functools
import os
import time
import traceback
from pathlib import Path
from typing import Any

from .gpu_timing import PhaseTimingCollector
from .slot import CandidateSlot


def _snapshot_vllm_memory_contract(runner: Any) -> dict[str, Any]:
    """Record resident model weight and KV cache tensor pointers to enforce 0-realloc invariance."""
    model = getattr(runner, "model", None)
    w_ptrs: dict[str, int] = {}
    if model is not None:
        for name, p in model.named_parameters():
            try:
                w_ptrs[name] = int(p.data_ptr())
            except Exception:
                pass
    kv_ptrs: list[int] = []
    kv_caches = getattr(runner, "kv_caches", None)
    if isinstance(kv_caches, (list, tuple)):
        for item in kv_caches:
            if hasattr(item, "data_ptr"):
                kv_ptrs.append(int(item.data_ptr()))
            elif isinstance(item, (list, tuple)):
                for sub in item:
                    if hasattr(sub, "data_ptr"):
                        kv_ptrs.append(int(sub.data_ptr()))
    elif isinstance(kv_caches, dict):
        for item in kv_caches.values():
            if hasattr(item, "data_ptr"):
                kv_ptrs.append(int(item.data_ptr()))
    return {"weights": w_ptrs, "kv_ptrs": kv_ptrs}


def _check_vllm_memory_contract(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    w_ok = before.get("weights") == after.get("weights")
    kv_ok = before.get("kv_ptrs") == after.get("kv_ptrs")
    return {
        "weights_ok": bool(w_ok),
        "kv_pool_ok": bool(kv_ok),
        "param_count": len(after.get("weights") or {}),
        "kv_tensor_count": len(after.get("kv_ptrs") or []),
    }


def _classify_vllm_step(scheduler_output: Any) -> tuple[str, int, int]:
    """Infer ('extend' | 'decode', batch_size, total_tokens) from a vLLM V1 SchedulerOutput."""
    if scheduler_output is None:
        return "extend", 1, 1
    total_toks = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
    num_sched = getattr(scheduler_output, "num_scheduled_tokens", None)
    if isinstance(num_sched, dict) and num_sched:
        bs = len(num_sched)
        max_toks_per_req = max(int(v) for v in num_sched.values())
        if total_toks <= 0:
            total_toks = sum(int(v) for v in num_sched.values())
    else:
        bs = 1
        max_toks_per_req = total_toks
    new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None) or []
    is_prefill = bool(new_reqs) or (max_toks_per_req > 8)
    mode = "extend" if is_prefill else "decode"
    return mode, max(1, bs), max(1, total_toks)


class OpenCompilerVLLMWorkerExtension:
    """Mixin injected onto vLLM V1 GPU workers via `worker_extension_cls`."""

    def _oc_ensure_initialized(self) -> CandidateSlot:
        slot = getattr(self, "_oc_slot", None)
        if slot is not None:
            return slot
        runner = getattr(self, "model_runner", None)
        if runner is None:
            raise RuntimeError("Could not locate vLLM model_runner on GPU worker")
        rank = int(getattr(self, "rank", getattr(self, "local_rank", 0)) or 0)
        slot = CandidateSlot(runner, rank=rank)
        self._oc_slot = slot
        self._oc_timing = PhaseTimingCollector()
        self._oc_pending_events: list[tuple[str, int, int, Any, Any]] = []
        self._oc_cupti_prof: Any = None
        self._oc_cupti_dir: str | None = None
        self._oc_install_timing_hook(runner)
        return slot

    def _oc_install_timing_hook(self, runner: Any) -> None:
        if getattr(runner, "_oc_vllm_timing_hooked", False):
            return
        orig_exec = getattr(runner, "execute_model", None)
        if not callable(orig_exec):
            return
        worker_self = self

        @functools.wraps(orig_exec)
        def _wrapped_execute_model(scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
            import torch

            if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
                return orig_exec(scheduler_output, *args, **kwargs)
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            out = orig_exec(scheduler_output, *args, **kwargs)
            e_ev.record()
            mode, bs, toks = _classify_vllm_step(scheduler_output)
            worker_self._oc_pending_events.append((mode, bs, toks, s_ev, e_ev))
            while worker_self._oc_pending_events and worker_self._oc_pending_events[0][4].query():
                m, b, t, se, ee = worker_self._oc_pending_events.pop(0)
                try:
                    worker_self._oc_timing.record(m, b, t, float(se.elapsed_time(ee)) / 1000.0)
                except Exception:
                    pass
            return out

        runner.execute_model = _wrapped_execute_model
        runner._oc_vllm_timing_hooked = True

    def _oc_drain_events(self) -> None:
        if not self._oc_pending_events:
            return
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            while self._oc_pending_events:
                m, b, t, se, ee = self._oc_pending_events.pop(0)
                try:
                    self._oc_timing.record(m, b, t, float(se.elapsed_time(ee)) / 1000.0)
                except Exception:
                    pass

    def oc_rpc(self, req: dict[str, Any]) -> dict[str, Any]:
        """Handle transactional OpenCompiler RPC on this vLLM GPU worker."""
        action = str((req or {}).get("action") or "status")
        t0 = time.monotonic()
        try:
            slot = self._oc_ensure_initialized()
            runner = self.model_runner
            if action == "status":
                self._oc_drain_events()
                return {
                    "ok": True,
                    "action": action,
                    "rank": slot.rank,
                    "slot": slot.snapshot(),
                    "timing": self._oc_timing.snapshot(),
                    "replay_timing": {"buckets": {}},
                    "token_lock": "off",
                    "hidden_probes": [],
                }
            if action == "reset_timing":
                self._oc_drain_events()
                self._oc_timing.reset()
                return {"ok": True, "action": action, "rank": slot.rank}
            if action == "set_token_lock":
                return {"ok": True, "action": action, "rank": slot.rank, "mode": "off"}
            if action == "direct_swap":
                self._oc_drain_events()
                bdir = Path(req["bundle_dir"])
                digest = req.get("manifest_digest")
                mem_before = _snapshot_vllm_memory_contract(runner)
                prep = slot.prepare(bdir, expected_digest=digest)
                cid = str(prep.get("candidate_id") or bdir.name)
                cand_digest = str(prep.get("manifest_digest") or "")
                slot.commit(cid, cand_digest)
                mem_after = _snapshot_vllm_memory_contract(runner)
                mem_contract = _check_vllm_memory_contract(mem_before, mem_after)
                if not (mem_contract["weights_ok"] and mem_contract["kv_pool_ok"]):
                    slot.bind_baseline()
                    return {
                        "ok": False,
                        "action": action,
                        "error": f"Memory contract violated (weights/KV pool mutated): {mem_contract}",
                        "memory_contract": mem_contract,
                    }
                return {
                    "ok": True,
                    "action": action,
                    "rank": slot.rank,
                    "candidate_id": cid,
                    "manifest_digest": cand_digest,
                    "preserve_kv_cache": True,
                    "memory_contract": mem_contract,
                    "elapsed_s": round(time.monotonic() - t0, 4),
                }
            if action == "restore_baseline":
                self._oc_drain_events()
                slot.bind_baseline()
                return {
                    "ok": True,
                    "action": action,
                    "rank": slot.rank,
                    "restored": slot.snapshot(),
                    "elapsed_s": round(time.monotonic() - t0, 4),
                }
            if action == "cupti_start":
                if slot.rank == 0:
                    import tempfile
                    import torch

                    self._oc_cupti_dir = tempfile.mkdtemp(prefix="oc_vllm_cupti_")
                    activities = [torch.profiler.ProfilerActivity.CPU]
                    if torch.cuda.is_available():
                        activities.append(torch.profiler.ProfilerActivity.CUDA)
                    prof = torch.profiler.profile(activities=activities, record_shapes=False, with_stack=False)
                    prof.__enter__()
                    self._oc_cupti_prof = prof
                return {"ok": True, "action": action, "rank": slot.rank}
            if action == "cupti_stop":
                profile_out: dict[str, Any] | None = None
                if slot.rank == 0 and self._oc_cupti_prof is not None:
                    import torch
                    from .cupti_critical_path import compute_critical_path_attribution

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    prof = self._oc_cupti_prof
                    self._oc_cupti_prof = None
                    prof.__exit__(None, None, None)
                    trace_path = os.path.join(self._oc_cupti_dir or "/tmp", "trace.json")
                    prof.export_chrome_trace(trace_path)
                    profile_out = compute_critical_path_attribution(trace_path)
                return {"ok": True, "action": action, "rank": slot.rank, "profile": profile_out}
            return {"ok": False, "action": action, "error": f"Unsupported action {action!r}"}
        except Exception as exc:
            return {
                "ok": False,
                "action": action,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
