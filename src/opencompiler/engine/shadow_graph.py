"""Compact geometric CUDA graph ladder and hot-reload / shadow-slot helpers.

Keeps CUDA Graph recapture fast (~10-14s on compact geometric buckets vs ~50s
on exhaustive 1..32+64 buckets) while preserving Radix KV cache across swaps.
"""

from __future__ import annotations

import gc
import time
from typing import Any

# Compact geometric BS ladder proven in NorthInferCompiler to halve recapture time
# while avoiding coarse-padding traps at low concurrency.
DEFAULT_COMPACT_BS_LADDER: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)


def normalize_capture_bs(bs_list: list[int] | tuple[int, ...] | None, max_bs: int = 64) -> list[int]:
    base = list(DEFAULT_COMPACT_BS_LADDER) if not bs_list else [int(x) for x in bs_list]
    filtered = sorted({x for x in base if 1 <= x <= max_bs})
    if not filtered:
        return [1]
    return filtered


def _clear_model_graph_caches(model: Any) -> int:
    """Generically clear any model-owned lazy CUDA graph caches (e.g. RowBucketGraphRunner)
    bound to SGLang's global graph memory pool before tearing down the pool."""
    if model is None:
        return 0
    cleared = 0
    seen: set[int] = set()
    objs: list[Any] = [model]
    if callable(getattr(model, "modules", None)):
        try:
            objs.extend(model.modules())
        except Exception:
            pass
    for obj in objs:
        oid = id(obj)
        if oid in seen:
            continue
        seen.add(oid)
        for attr in list(getattr(obj, "__dict__", {}).values()):
            if attr is None:
                continue
            # Match either a RowBucketGraphRunner directly or a wrapper holding `.runner`
            runner_obj = getattr(attr, "runner", attr)
            graphs_dict = getattr(runner_obj, "_graphs", None)
            static_dict = getattr(runner_obj, "_static", None)
            if isinstance(graphs_dict, dict) and isinstance(static_dict, dict):
                n_prev = len(graphs_dict)
                graphs_dict.clear()
                static_dict.clear()
                for extra_name in ("_static_ids_global", "_bridge_buffers"):
                    ex = getattr(attr, extra_name, None)
                    if isinstance(ex, dict):
                        ex.clear()
                cleared += max(1, n_prev)
    return cleared


def recapture_decode_graphs(runner: Any, *, bs_ladder: list[int] | None = None) -> dict[str, Any]:
    """Drop and recapture SGLang decode CUDA graphs cleanly without restarting workers or freeing weights/KV."""
    t0 = time.monotonic()
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    cleared_model_graphs = _clear_model_graph_caches(getattr(runner, "model", None))

    eager_runner = getattr(runner, "eager_runner", None)
    dropped = False
    for runner_attr in ("decode_cuda_graph_runner", "graph_runner", "prefill_cuda_graph_runner"):
        gr = getattr(runner, runner_attr, None)
        if gr is not None and gr is not eager_runner:
            backend = getattr(gr, "backend", None)
            if backend is not None and callable(getattr(backend, "cleanup", None)):
                backend.cleanup()
            setattr(runner, runner_attr, eager_runner if runner_attr == "prefill_cuda_graph_runner" else None)
            dropped = True

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    try:
        from sglang.srt.model_executor.runner_utils.pool import set_global_graph_memory_pool

        set_global_graph_memory_pool(None)
    except Exception:
        pass

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    t_drop = time.monotonic()

    captured = False
    orig_cuda_graph_cls = getattr(torch.cuda, "CUDAGraph", None)
    patched_cg = False
    if orig_cuda_graph_cls is not None and torch.cuda.is_available():
        class _KeepGraphCUDAGraph(orig_cuda_graph_cls):  # type: ignore[misc, valid-type]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                kwargs.setdefault("keep_graph", True)
                super().__init__(*args, **kwargs)

        torch.cuda.CUDAGraph = _KeepGraphCUDAGraph  # type: ignore[assignment]
        patched_cg = True
    try:
        for method_name in ("init_decode_cuda_graph", "recapture_decode_cuda_graph", "init_cuda_graphs", "capture_cuda_graph"):
            fn = getattr(runner, method_name, None)
            if callable(fn):
                fn()
                captured = True
                break
    finally:
        if patched_cg and orig_cuda_graph_cls is not None:
            torch.cuda.CUDAGraph = orig_cuda_graph_cls  # type: ignore[assignment]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_cap = time.monotonic()
    return {
        "dropped": dropped,
        "cleared_model_graphs": cleared_model_graphs,
        "captured": captured,
        "drop_s": round(t_drop - t0, 4),
        "capture_s": round(t_cap - t_drop, 4),
        "total_s": round(t_cap - t0, 4),
    }


def direct_swap_candidate(
    slot: Any,
    bundle_dir: Any,
    expected_digest: str | None = None,
    *,
    bs_ladder: list[int] | None = None,
    preserve_kv_cache: bool = True,
) -> dict[str, Any]:
    """Atomic A -> B direct swap with single CUDA graph recapture and KV cache preservation."""
    t0 = time.monotonic()
    # 1. Validate & pre-verify bundle BEFORE tearing down active candidate or graphs
    from .artifacts import manifest_digest, read_bundle

    manifest, _ = read_bundle(bundle_dir)
    actual_digest = manifest_digest(manifest)
    if expected_digest is not None and actual_digest != expected_digest:
        raise ValueError(f"Expected manifest digest {expected_digest}, got {actual_digest}")

    # 2. Unbind previous candidate in pure Python (zero intermediate graph recapture!)
    if slot.handle is not None:
        slot.bind_baseline()
        slot.discard_prepared()

    # 3. Prepare & commit new candidate
    prep = slot.prepare(bundle_dir, expected_digest=actual_digest)
    slot.commit(prep["candidate_id"], cand_digest=actual_digest)

    # 4. Single CUDA graph recapture + 0-host-node topology audit
    graph_stats = recapture_decode_graphs(slot.runner, bs_ladder=bs_ladder)
    slot.graph_epoch += 1

    from .graph_audit import audit_runner_decode_graphs

    graph_audit = audit_runner_decode_graphs(slot.runner)
    if not graph_audit.get("ok", True):
        raise RuntimeError(
            f"CUDA_GRAPH_HOST_NODE_VIOLATION: captured decode graph contains "
            f"{graph_audit.get('total_host_nodes')} host nodes"
        )

    # 5. Verify weights and KV pool addresses are completely unchanged
    mem = slot.contract.verify()
    return {
        "ok": True,
        "candidate_id": prep["candidate_id"],
        "manifest_digest": actual_digest,
        "preserve_kv_cache": preserve_kv_cache,
        "graph_stats": graph_stats,
        "graph_audit": graph_audit,
        "memory_contract": mem,
        "elapsed_s": round(time.monotonic() - t0, 4),
    }
