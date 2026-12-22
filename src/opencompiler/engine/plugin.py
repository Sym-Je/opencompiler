"""Zero-patch SGLang plugin for OpenCompiler persistent engine hot-reloading.

Hooks SGLang's HookRegistry (no upstream source edits):
- DefaultModelLoader._get_all_weights (optional Fast-Tier layer subset)
- ModelRunner.forward (pure-GPU CUDA event phase timing + graph replay counters)
- Scheduler.handle_rpc_request (`opencompiler_rpc` method for transactional hot-reload)
"""

from __future__ import annotations

import functools
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any

from .layer_subset import register_sglang_layer_subset_hook
from .shadow_graph import direct_swap_candidate, recapture_decode_graphs
from .slot import CandidateSlot
from .gpu_timing import PhaseTimingCollector

RPC_METHOD = "opencompiler_rpc"


def _ensure_slot(scheduler: Any) -> CandidateSlot:
    slot = getattr(scheduler, "_opencompiler_slot", None)
    if slot is not None:
        return slot
    tp_worker = getattr(scheduler, "tp_worker", None)
    runner = getattr(tp_worker, "model_runner", None) if tp_worker is not None else getattr(scheduler, "model_runner", None)
    if runner is None:
        raise RuntimeError("Could not locate SGLang ModelRunner on Scheduler")
    rank = int(getattr(runner, "tp_rank", 0))
    slot = CandidateSlot(runner, rank=rank)
    scheduler._opencompiler_slot = slot
    runner._opencompiler_slot = slot
    if not hasattr(runner, "_opencompiler_timing"):
        runner._opencompiler_timing = PhaseTimingCollector()
    if not hasattr(runner, "_opencompiler_replay_timing"):
        runner._opencompiler_replay_timing = PhaseTimingCollector()
    _ensure_pure_replay_hook(runner)
    _ensure_token_lock_hook(runner)
    return slot


def _ensure_pure_replay_hook(runner: Any) -> bool:
    """Install a class-level pure CUDA Graph `.replay()` event bracket so CPU metadata prep
    and Python scheduler bubbles inside ModelRunner.forward never leak into GPU decode timing.
    Survives every `recapture_decode_graphs()` automatically.
    """
    cg_runner = getattr(runner, "decode_cuda_graph_runner", None)
    backend = getattr(cg_runner, "backend", None) if cg_runner is not None else None
    if backend is None:
        return False
    backend_cls = type(backend)
    if getattr(backend_cls, "_opencompiler_replay_hooked", False):
        backend_cls._opencompiler_active_runner = runner
        return True
    orig_replay = getattr(backend_cls, "replay", None)
    if not callable(orig_replay):
        return False

    backend_cls._opencompiler_active_runner = runner

    @functools.wraps(orig_replay)
    def _wrapped_replay(self: Any, shape_key: Any, static_forward_batch: Any, *args: Any, **kwargs: Any) -> Any:
        import torch

        active_runner = getattr(backend_cls, "_opencompiler_active_runner", None)
        timing = getattr(active_runner, "_opencompiler_replay_timing", None) if active_runner is not None else None
        if timing is None or not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
            return orig_replay(self, shape_key, static_forward_batch, *args, **kwargs)
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        out = orig_replay(self, shape_key, static_forward_batch, *args, **kwargs)
        e_ev.record()
        bs = int(getattr(shape_key, "size", 0) or getattr(static_forward_batch, "batch_size", 0) or 0)
        pending = getattr(active_runner, "_opencompiler_replay_pending", None)
        if pending is None:
            pending = []
            active_runner._opencompiler_replay_pending = pending
        pending.append(("decode_graph", bs, bs, s_ev, e_ev))
        while pending and pending[0][4].query():
            m, b, t, se, ee = pending.pop(0)
            try:
                timing.record(m, b, t, float(se.elapsed_time(ee)) / 1000.0)
            except Exception:
                pass
        return out

    backend_cls.replay = _wrapped_replay
    backend_cls._opencompiler_replay_hooked = True
    return True


def _ensure_token_lock_hook(runner: Any) -> bool:
    """Install a GPU-only teacher-forcing hook on ModelRunner.sample for timed arms ONLY.

    Eliminates BF16 MoE autoregressive token-trajectory divergence across repeats/arms
    (which caused 1.2%-1.9% Slow CV) with 0 CPU syncs and 100% real-traffic routing fidelity.
    Always OFF during cold/cached/decode8_bs8 correctness verification!
    """
    if getattr(runner, "_opencompiler_token_lock_hooked", False):
        return True
    orig_sample = getattr(runner, "sample", None)
    if not callable(orig_sample):
        return False

    runner._opencompiler_token_lock_mode = "off"  # "off" | "record" | "lock"
    runner._opencompiler_ref_extend_chunks = []
    runner._opencompiler_ref_extend_flat = None
    runner._opencompiler_ref_decode_steps = []
    runner._opencompiler_lock_extend_off = 0
    runner._opencompiler_lock_decode_step = 0

    @functools.wraps(orig_sample)
    def _wrapped_sample(logits_output: Any, forward_batch: Any, *args: Any, **kwargs: Any) -> Any:
        toks = orig_sample(logits_output, forward_batch, *args, **kwargs)
        mode = getattr(runner, "_opencompiler_token_lock_mode", "off")
        if mode == "off" or getattr(forward_batch, "return_logprob", False):
            return toks
        import torch

        if not isinstance(toks, torch.Tensor) or toks.numel() == 0:
            return toks
        fmode = getattr(getattr(forward_batch, "forward_mode", None), "name", "").lower()
        if fmode == "decode":
            step = int(getattr(runner, "_opencompiler_lock_decode_step", 0))
            if mode == "record":
                runner._opencompiler_ref_decode_steps.append(toks.detach().clone())
            elif mode == "lock":
                refs = runner._opencompiler_ref_decode_steps
                if step < len(refs):
                    ref_t = refs[step]
                    if ref_t.shape == toks.shape and ref_t.dtype == toks.dtype:
                        toks.copy_(ref_t)
            runner._opencompiler_lock_decode_step = step + 1
        else:
            # Prefill/extend may split a batch of 8 into (1, 7) or (8,) across runs;
            # indexing by flat prompt offset guarantees identical step-0 tokens regardless of split!
            n = int(toks.numel())
            if mode == "record":
                runner._opencompiler_ref_extend_chunks.append(toks.detach().clone().reshape(-1))
                runner._opencompiler_ref_extend_flat = torch.cat(runner._opencompiler_ref_extend_chunks, dim=0)
            elif mode == "lock":
                flat = runner._opencompiler_ref_extend_flat
                off = int(getattr(runner, "_opencompiler_lock_extend_off", 0))
                if flat is not None and off + n <= int(flat.numel()):
                    ref_slice = flat[off : off + n].view_as(toks)
                    if ref_slice.dtype == toks.dtype:
                        toks.copy_(ref_slice)
                runner._opencompiler_lock_extend_off = off + n
        return toks

    runner.sample = _wrapped_sample
    runner._opencompiler_token_lock_hooked = True
    return True


def _drain_pending_events(runner: Any, *, sync: bool = False) -> None:
    pending = getattr(runner, "_opencompiler_pending_events", None)
    timing = getattr(runner, "_opencompiler_timing", None)
    rpending = getattr(runner, "_opencompiler_replay_pending", None)
    rtiming = getattr(runner, "_opencompiler_replay_timing", None)
    if sync and (pending or rpending):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    if pending and timing is not None:
        while pending and (sync or pending[0][4].query()):
            m, b, t, s_ev, e_ev = pending.pop(0)
            try:
                timing.record(m, b, t, float(s_ev.elapsed_time(e_ev)) / 1000.0)
            except Exception:
                pass
    if rpending and rtiming is not None:
        while rpending and (sync or rpending[0][4].query()):
            m, b, t, s_ev, e_ev = rpending.pop(0)
            try:
                rtiming.record(m, b, t, float(s_ev.elapsed_time(e_ev)) / 1000.0)
            except Exception:
                pass


def _locate_last_decoder_layer(model: Any) -> Any | None:
    """Model-agnostic lookup for the final transformer layer for Fast-Tier hidden-state probes."""
    for path in (
        ("language_model", "model", "layers"),
        ("model", "layers"),
        ("model", "decoder", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("layers",),
    ):
        cur = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None and hasattr(cur, "__len__") and len(cur) > 0:
            try:
                return cur[-1]
            except Exception:
                pass
    return None


def _ensure_hidden_hook(slot: CandidateSlot) -> bool:
    if getattr(slot.runner, "_opencompiler_hidden_hook_installed", False):
        return True
    last_layer = _locate_last_decoder_layer(slot.model)
    if last_layer is None or not hasattr(last_layer, "register_forward_hook"):
        return False
    slot.runner._opencompiler_hidden_capture = False
    slot.runner._opencompiler_hidden_probes = []

    def _hook(_module: Any, _inputs: Any, output: Any) -> None:
        if not getattr(slot.runner, "_opencompiler_hidden_capture", False):
            return
        import torch

        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        tensor = output[0] if isinstance(output, (tuple, list)) and output else output
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            return
        with torch.no_grad():
            flat = tensor.detach().reshape(-1, tensor.shape[-1])
            last_tok = flat[-1].float()
            # Deterministic 64-dim stride slice + L2 norm (compact ~260 bytes on CPU)
            step = max(1, last_tok.numel() // 64)
            vec = last_tok[::step][:64].cpu().tolist()
            vec.append(float(torch.linalg.vector_norm(last_tok).cpu().item()))
            slot.runner._opencompiler_hidden_probes.append(vec)

    last_layer.register_forward_hook(_hook)
    slot.runner._opencompiler_hidden_hook_installed = True
    return True


def execute_rpc(scheduler: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one transactional control command inside each rank's scheduler."""
    action = payload.get("action")
    t0 = time.monotonic()
    try:
        slot = _ensure_slot(scheduler)
        if action == "status":
            _drain_pending_events(slot.runner, sync=True)
            timing = getattr(slot.runner, "_opencompiler_timing", None)
            rtiming = getattr(slot.runner, "_opencompiler_replay_timing", None)
            return {
                "ok": True,
                "action": action,
                "slot": slot.snapshot(),
                "timing": timing.summary() if timing is not None else None,
                "replay_timing": rtiming.summary() if rtiming is not None else None,
                "token_lock": {
                    "mode": getattr(slot.runner, "_opencompiler_token_lock_mode", "off"),
                    "ref_decode_steps": len(getattr(slot.runner, "_opencompiler_ref_decode_steps", []) or []),
                    "ref_extend_tokens": (
                        int(slot.runner._opencompiler_ref_extend_flat.numel())
                        if getattr(slot.runner, "_opencompiler_ref_extend_flat", None) is not None
                        else 0
                    ),
                },
                "hidden_probes": list(getattr(slot.runner, "_opencompiler_hidden_probes", []) or []),
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        if action == "set_token_lock":
            mode = str(payload.get("mode", "off")).lower()
            if mode not in ("off", "record", "lock"):
                raise ValueError(f"Invalid token_lock mode: {mode!r}")
            installed = _ensure_token_lock_hook(slot.runner)
            if mode == "record":
                slot.runner._opencompiler_ref_extend_chunks = []
                slot.runner._opencompiler_ref_extend_flat = None
                slot.runner._opencompiler_ref_decode_steps = []
            slot.runner._opencompiler_lock_extend_off = 0
            slot.runner._opencompiler_lock_decode_step = 0
            slot.runner._opencompiler_token_lock_mode = mode if installed else "off"
            return {
                "ok": True,
                "action": action,
                "installed": installed,
                "mode": slot.runner._opencompiler_token_lock_mode,
                "ref_decode_steps": len(getattr(slot.runner, "_opencompiler_ref_decode_steps", []) or []),
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        if action == "set_hidden_capture":
            enabled = bool(payload.get("enabled", False))
            installed = _ensure_hidden_hook(slot)
            slot.runner._opencompiler_hidden_capture = enabled and installed
            if payload.get("clear", True):
                slot.runner._opencompiler_hidden_probes = []
            return {
                "ok": True,
                "action": action,
                "installed": installed,
                "enabled": bool(getattr(slot.runner, "_opencompiler_hidden_capture", False)),
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        if action == "reset_timing":
            _drain_pending_events(slot.runner, sync=True)
            timing = getattr(slot.runner, "_opencompiler_timing", None)
            if timing is not None:
                timing.reset()
            rtiming = getattr(slot.runner, "_opencompiler_replay_timing", None)
            if rtiming is not None:
                rtiming.reset()
            slot.runner._opencompiler_lock_extend_off = 0
            slot.runner._opencompiler_lock_decode_step = 0
            if hasattr(slot.runner, "_opencompiler_hidden_probes"):
                slot.runner._opencompiler_hidden_probes = []
            return {"ok": True, "action": action, "elapsed_s": round(time.monotonic() - t0, 4)}

        if action == "start_cupti":
            import torch

            prev = getattr(scheduler, "_opencompiler_profiler", None)
            if prev is not None:
                try:
                    prev.__exit__(None, None, None)
                except Exception:
                    pass
            acts = [torch.profiler.ProfilerActivity.CUDA] if torch.cuda.is_available() else [
                torch.profiler.ProfilerActivity.CPU
            ]
            prof = torch.profiler.profile(activities=acts, record_shapes=False, with_stack=False)
            prof.__enter__()
            scheduler._opencompiler_profiler = prof
            return {"ok": True, "action": action, "elapsed_s": round(time.monotonic() - t0, 4)}

        if action == "stop_cupti":
            import torch
            from .cupti_critical_path import compute_critical_path_attribution

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            prof = getattr(scheduler, "_opencompiler_profiler", None)
            scheduler._opencompiler_profiler = None
            if prof is None:
                return {"ok": False, "action": action, "error": "No active profiler"}
            prof.__exit__(None, None, None)

            # Extract raw CUDA kernel [start_us, end_us] timeline for Frontier-Sweep Critical-Path attribution
            cuda_dev = getattr(torch.autograd.DeviceType, "CUDA", None)
            intervals: list[tuple[float, float, str]] = []
            try:
                for evt in prof.events():
                    dev_type = getattr(evt, "device_type", None)
                    if cuda_dev is not None and dev_type is not None and dev_type != cuda_dev:
                        continue
                    tr = getattr(evt, "time_range", None)
                    if tr is not None and float(tr.end) > float(tr.start):
                        intervals.append((float(tr.start), float(tr.end), str(evt.name)))
            except Exception:
                intervals = []

            if intervals:
                profile = compute_critical_path_attribution(intervals, top_k=25)
            else:
                avgs = prof.key_averages()
                cuda_rows = []
                total_cuda_us = 0.0
                for item in avgs:
                    dev_type = getattr(item, "device_type", None)
                    if cuda_dev is not None and dev_type is not None and dev_type != cuda_dev:
                        continue
                    self_cuda = float(
                        getattr(item, "self_device_time_total", getattr(item, "self_cuda_time_total", 0.0))
                    )
                    if self_cuda > 0:
                        total_cuda_us += self_cuda
                        cuda_rows.append((self_cuda, item.key, int(item.count)))
                cuda_rows.sort(reverse=True)
                top = [
                    {
                        "name": name,
                        "pct": round(us / max(1e-9, total_cuda_us) * 100.0, 2),
                        "total_ms": round(us / 1000.0, 4),
                        "calls": calls,
                    }
                    for us, name, calls in cuda_rows[:25]
                ]
                profile = {
                    "kind": "cupti_top_kernels_v1",
                    "scored": False,
                    "total_cuda_ms": round(total_cuda_us / 1000.0, 3),
                    "kernels": top,
                }
            return {
                "ok": True,
                "action": action,
                "profile": profile,
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        if action == "bench_kernel":
            from .kernel_bench import run_isolated_kernel_bench

            res = run_isolated_kernel_bench(str(payload["script_source"]))
            res["action"] = action
            return res

        if action == "direct_swap":
            bundle_dir = Path(payload["bundle_dir"])
            expected_digest = payload.get("manifest_digest")
            bs_ladder = payload.get("bs_ladder")
            preserve_kv = bool(payload.get("preserve_kv_cache", True))
            res = direct_swap_candidate(
                slot,
                bundle_dir,
                expected_digest=expected_digest,
                bs_ladder=bs_ladder,
                preserve_kv_cache=preserve_kv,
            )
            _ensure_pure_replay_hook(slot.runner)
            res["action"] = action
            return res

        if action == "restore_baseline":
            bs_ladder = payload.get("bs_ladder")
            if slot.handle is not None:
                slot.bind_baseline()
                slot.discard_prepared()
            graph_stats = recapture_decode_graphs(slot.runner, bs_ladder=bs_ladder)
            _ensure_pure_replay_hook(slot.runner)
            slot.graph_epoch += 1
            mem = slot.contract.verify()
            return {
                "ok": True,
                "action": action,
                "candidate_id": "baseline",
                "graph_stats": graph_stats,
                "memory_contract": mem,
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        if action == "update_schedule_params":
            params = payload.get("params") or {}
            updated = {}
            allowed = {"chunked_prefill_size", "max_running_requests"}
            for k, v in params.items():
                if k not in allowed:
                    raise ValueError(f"Unsupported live schedule param: {k}")
                if hasattr(scheduler, k):
                    setattr(scheduler, k, int(v))
                    updated[k] = int(v)
                elif hasattr(getattr(scheduler, "server_args", None), k):
                    setattr(scheduler.server_args, k, int(v))
                    updated[k] = int(v)
            return {
                "ok": True,
                "action": action,
                "updated": updated,
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        raise ValueError(f"Unknown opencompiler RPC action: {action!r}")
    except Exception as exc:
        return {
            "ok": False,
            "action": action,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "elapsed_s": round(time.monotonic() - t0, 4),
        }


def _forward_hook(original: Any, runner: Any, *args: Any, **kwargs: Any) -> Any:
    slot = getattr(runner, "_opencompiler_slot", None)
    timing = getattr(runner, "_opencompiler_timing", None)

    import torch

    capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    if timing is None or capturing or not torch.cuda.is_available():
        result = original(runner, *args, **kwargs)
    else:
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        result = original(runner, *args, **kwargs)
        end_ev.record()
        # Synchronize event lazily on next measurement snapshot or lightweight query
        pending = getattr(runner, "_opencompiler_pending_events", None)
        if pending is None:
            pending = []
            runner._opencompiler_pending_events = pending
        batch = args[0] if args else kwargs.get("forward_batch")
        mode_name = getattr(getattr(batch, "forward_mode", None), "name", "unknown")
        bs = int(getattr(batch, "batch_size", 0) or 0)
        ids = getattr(batch, "input_ids", None)
        toks = int(ids.numel()) if ids is not None and hasattr(ids, "numel") else 0
        pending.append((mode_name, bs, toks, start_ev, end_ev))
        # Drain completed events without stalling GPU pipeline
        while pending and pending[0][4].query():
            m, b, t, s_ev, e_ev = pending.pop(0)
            timing.record(m, b, t, float(s_ev.elapsed_time(e_ev)) / 1000.0)

    if slot is not None and timing is not None:
        slot.forward_count += 1
        can_graph = bool(getattr(result, "can_run_graph", False))
        slot.graph_replay_count += int(can_graph)
        batch = args[0] if args else kwargs.get("forward_batch")
        mode = getattr(getattr(batch, "forward_mode", None), "name", "unknown").lower()
        row = slot.forward_modes.setdefault(mode, {"calls": 0, "graph": 0, "eager": 0})
        row["calls"] += 1
        row["graph"] += int(can_graph)
        row["eager"] += int(not can_graph)
    return result


def _load_production_champion_if_configured(runner: Any) -> bool:
    """Auto-load a compiled champion bundle into standard `sglang.launch_server` before CUDA Graph capture."""
    champ_env = os.environ.get("OPENCOMPILER_CHAMPION_DIR", "").strip()
    if not champ_env or getattr(runner, "_opencompiler_champion_loaded", False):
        return False
    champ_dir = Path(champ_env).expanduser().resolve()
    if not (champ_dir / "forward.py").is_file():
        raise FileNotFoundError(f"OPENCOMPILER_CHAMPION_DIR missing forward.py: {champ_dir}")
    rank = int(getattr(runner, "tp_rank", 0))
    slot = getattr(runner, "_opencompiler_slot", None) or CandidateSlot(runner, rank=rank)
    runner._opencompiler_slot = slot
    info = slot.prepare(champ_dir)
    slot.commit(info["candidate_id"], info["manifest_digest"])
    runner._opencompiler_champion_loaded = True
    print(
        f"[opencompiler] Production champion loaded on rank={rank}: {info['candidate_id']} ({champ_dir})",
        flush=True,
    )
    return True


def _init_cuda_graphs_hook(original: Any, runner: Any, *args: Any, **kwargs: Any) -> Any:
    _load_production_champion_if_configured(runner)
    return original(runner, *args, **kwargs)


def _rpc_hook(original: Any, scheduler: Any, request: Any) -> Any:
    if getattr(request, "method", None) != RPC_METHOD:
        return original(scheduler, request)
    from sglang.srt.managers.io_struct import RpcReqOutput

    payload = json.loads(request.parameters["payload"])
    result = execute_rpc(scheduler, payload)
    # Multi-GPU TP>1 barrier: keep all TP ranks strictly synchronized after swap/graph recapture
    tp_group = getattr(scheduler, "tp_group", None)
    cpu_group = getattr(tp_group, "cpu_group", None) if tp_group is not None else None
    if cpu_group is not None and int(getattr(scheduler, "tp_size", 1) or 1) > 1:
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                dist.barrier(group=cpu_group)
        except Exception:
            pass
    return RpcReqOutput(success=bool(result.get("ok")), message=json.dumps(result))


class _NullRpcSocket:
    """No-op ZMQ socket stand-in for `tp_rank != 0` DP leaders so SGLang's
    `sock_recv(self.recv_from_rpc, zmq.NOBLOCK)` exits cleanly via `zmq.Again`
    and `sock_send(self.recv_from_rpc, output)` never emits duplicate replies."""

    def recv_pyobj(self, *args: Any, **kwargs: Any) -> Any:
        import zmq

        raise zmq.Again()

    def recv(self, *args: Any, **kwargs: Any) -> bytes:
        import zmq

        raise zmq.Again()

    def recv_multipart(self, *args: Any, **kwargs: Any) -> list[bytes]:
        import zmq

        raise zmq.Again()

    def send_pyobj(self, *args: Any, **kwargs: Any) -> None:
        return None

    def send(self, *args: Any, **kwargs: Any) -> None:
        return None

    def send_multipart(self, *args: Any, **kwargs: Any) -> None:
        return None

    def close(self, *args: Any, **kwargs: Any) -> None:
        return None


def _ipc_channels_create_hook(original: Any, cls: Any, *args: Any, **kwargs: Any) -> Any:
    """Under DP-Attention (`attn_dp_size > 1`), every DP leader has `attn_tp_rank == 0`
    and would connect a second ZMQ DEALER to `rpc_ipc_name`, causing ZMQ round-robin to
    route half of RPCs to `tp_rank != 0` where `broadcast_pyobj(src=0)` drops them while
    sending duplicate replies! Keeping the real `recv_from_rpc` exclusively on `tp_rank == 0`
    and using `_NullRpcSocket` on `tp_rank != 0` guarantees 1-to-1 RPC framing and atomic
    broadcast to all DP/TP ranks without breaking unguarded `sock_recv` calls."""
    channels = original(cls, *args, **kwargs)
    if getattr(channels, "recv_from_rpc", None) is None:
        return channels
    try:
        import dataclasses
        from sglang.srt.runtime_context import get_parallel

        if int(getattr(get_parallel(), "tp_rank", 0) or 0) != 0:
            try:
                channels.recv_from_rpc.close(linger=0)
            except Exception:
                pass
            channels = dataclasses.replace(channels, recv_from_rpc=_NullRpcSocket())
    except Exception:
        pass
    return channels


def register() -> None:
    """Entry point invoked automatically by SGLang when SGLANG_PLUGINS includes opencompiler."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    register_sglang_layer_subset_hook(HookRegistry, HookType)
    HookRegistry.register(
        "sglang.srt.managers.scheduler_components.ipc_channels.SchedulerIpcChannels.create",
        _ipc_channels_create_hook,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.ModelRunner.init_cuda_graphs",
        _init_cuda_graphs_hook,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.handle_rpc_request",
        _rpc_hook,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.ModelRunner.forward",
        _forward_hook,
        HookType.AROUND,
    )
