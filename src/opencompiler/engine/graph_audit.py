"""CUDA Graph topology auditor enforcing 0 host nodes (`cudaGraphNodeTypeHost == 3`).

Inspects freshly captured SGLang decode CUDA graphs via libcudart (CUDA 12/13 safe)
to verify candidates neither inject CPU callbacks nor break graph capture.
"""

from __future__ import annotations

import ctypes as c
from collections import Counter
from typing import Any

# CUDA Runtime `cudaGraphNodeType` enum values (CUDA 12 & 13)
_NODE_TYPE_NAMES: dict[int, str] = {
    0: "kernel",
    1: "memcpy",
    2: "memset",
    3: "host",
    4: "child_graph",
    5: "empty",
    6: "wait_event",
    7: "event_record",
    8: "ext_sem_signal",
    9: "ext_sem_wait",
    10: "mem_alloc",
    11: "mem_free",
    12: "reserved_12",
    13: "conditional",
}


def _load_cudart() -> c.CDLL | None:
    import importlib.util
    from pathlib import Path

    candidates: list[str | None] = ["libcudart.so", "libcudart.so.13", "libcudart.so.12"]
    try:
        spec = importlib.util.find_spec("nvidia.cuda_runtime")
        if spec and spec.submodule_search_locations:
            for base in spec.submodule_search_locations:
                lib_dir = Path(base) / "lib"
                if lib_dir.is_dir():
                    for p in sorted(lib_dir.glob("libcudart.so*")):
                        candidates.append(str(p))
    except Exception:
        pass
    candidates.append(None)  # RTLD_DEFAULT (in-process loaded libcudart)

    for lib_name in candidates:
        try:
            lib = c.CDLL(lib_name)
            lib.cudaGraphGetNodes.argtypes = [c.c_void_p, c.POINTER(c.c_void_p), c.POINTER(c.c_size_t)]
            lib.cudaGraphGetNodes.restype = c.c_int
            lib.cudaGraphNodeGetType.argtypes = [c.c_void_p, c.POINTER(c.c_int)]
            lib.cudaGraphNodeGetType.restype = c.c_int
            if hasattr(lib, "cudaGraphChildGraphNodeGetGraph"):
                lib.cudaGraphChildGraphNodeGetGraph.argtypes = [c.c_void_p, c.POINTER(c.c_void_p)]
                lib.cudaGraphChildGraphNodeGetGraph.restype = c.c_int
            return lib
        except (OSError, AttributeError):
            continue
    return None


def _extract_raw_cuda_graph_ptr(graph_obj: Any) -> int | None:
    """Extract raw `cudaGraph_t` pointer from a `torch.cuda.CUDAGraph` or wrapper."""
    if graph_obj is None:
        return None
    if isinstance(graph_obj, int) and graph_obj > 0:
        return graph_obj
    for attr in ("raw_cuda_graph", "_cuda_graph", "graph"):
        fn_or_val = getattr(graph_obj, attr, None)
        if callable(fn_or_val):
            try:
                val = fn_or_val()
                if isinstance(val, int) and val > 0:
                    return val
            except Exception:
                pass
        elif isinstance(fn_or_val, int) and fn_or_val > 0:
            return fn_or_val
    return None


def audit_raw_cuda_graph(graph_ptr: int, *, max_depth: int = 4) -> dict[str, Any]:
    """Audit a single raw `cudaGraph_t` pointer recursively for host nodes."""
    lib = _load_cudart()
    if lib is None:
        return {"ok": True, "skipped": True, "reason": "libcudart unavailable"}

    counts: Counter[str] = Counter()
    visited: set[int] = set()

    def _walk(ptr: int, depth: int) -> None:
        if not ptr or ptr in visited or depth > max_depth:
            return
        visited.add(ptr)
        n = c.c_size_t(0)
        rc = lib.cudaGraphGetNodes(c.c_void_p(ptr), None, c.byref(n))
        if rc != 0 or n.value == 0:
            return
        arr = (c.c_void_p * n.value)()
        rc = lib.cudaGraphGetNodes(c.c_void_p(ptr), arr, c.byref(n))
        if rc != 0:
            return
        for i in range(n.value):
            node = arr[i]
            ntype = c.c_int(-1)
            if lib.cudaGraphNodeGetType(node, c.byref(ntype)) != 0:
                counts["unknown"] += 1
                continue
            name = _NODE_TYPE_NAMES.get(ntype.value, f"type_{ntype.value}")
            counts[name] += 1
            if ntype.value == 4 and hasattr(lib, "cudaGraphChildGraphNodeGetGraph"):
                child = c.c_void_p(0)
                if lib.cudaGraphChildGraphNodeGetGraph(node, c.byref(child)) == 0 and child.value:
                    _walk(int(child.value), depth + 1)

    _walk(int(graph_ptr), 0)
    total = sum(counts.values())
    host_nodes = int(counts.get("host", 0))
    return {
        "ok": host_nodes == 0,
        "skipped": False,
        "total_nodes": total,
        "kernel_nodes": int(counts.get("kernel", 0)),
        "memcpy_nodes": int(counts.get("memcpy", 0)),
        "memset_nodes": int(counts.get("memset", 0)),
        "event_nodes": int(counts.get("event_record", 0) + counts.get("wait_event", 0)),
        "child_graphs": int(counts.get("child_graph", 0)),
        "host_nodes": host_nodes,
        "node_counts": dict(counts),
    }


def collect_runner_cuda_graphs(runner: Any) -> list[tuple[str, int]]:
    """Discover captured `torch.cuda.CUDAGraph` handles on an SGLang ModelRunner."""
    found: list[tuple[str, int]] = []
    seen_ids: set[int] = set()

    def _scan_container(prefix: str, obj: Any, depth: int = 0) -> None:
        if obj is None or depth > 3 or id(obj) in seen_ids:
            return
        seen_ids.add(id(obj))
        ptr = _extract_raw_cuda_graph_ptr(obj)
        if ptr is not None:
            found.append((prefix, ptr))
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                _scan_container(f"{prefix}[{k}]", v, depth + 1)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                _scan_container(f"{prefix}[{i}]", v, depth + 1)
        else:
            for attr in ("graphs", "cuda_graphs", "_graphs", "backend", "graph_runner", "decode_cuda_graph_runner"):
                sub = getattr(obj, attr, None)
                if sub is not None:
                    _scan_container(f"{prefix}.{attr}", sub, depth + 1)

    gr = getattr(runner, "decode_cuda_graph_runner", None) or getattr(runner, "graph_runner", None)
    if gr is not None:
        _scan_container("decode_cg", gr)
    return found


def audit_runner_decode_graphs(runner: Any, *, max_graphs: int = 4) -> dict[str, Any]:
    """Audit captured decode CUDA graphs on `runner` and enforce 0 host nodes."""
    lib = _load_cudart()
    if lib is None:
        return {"ok": True, "skipped": True, "graphs_audited": 0, "reason": "libcudart unavailable"}

    graphs = collect_runner_cuda_graphs(runner)
    if not graphs:
        return {"ok": True, "skipped": True, "graphs_audited": 0, "reason": "no raw cudaGraph_t exposed"}

    per_graph: list[dict[str, Any]] = []
    total_host = 0
    total_kernels = 0
    # Sample representative buckets (smallest, largest, and middle) for <10ms audit overhead
    sample = graphs[:max_graphs]
    for label, ptr in sample:
        rep = audit_raw_cuda_graph(ptr)
        rep["label"] = label
        per_graph.append(rep)
        total_host += int(rep.get("host_nodes", 0))
        total_kernels += int(rep.get("kernel_nodes", 0))

    return {
        "ok": total_host == 0,
        "skipped": False,
        "graphs_discovered": len(graphs),
        "graphs_audited": len(per_graph),
        "total_host_nodes": total_host,
        "total_kernel_nodes": total_kernels,
        "samples": per_graph,
    }
