"""Sub-second isolated GPU kernel micro-benchmark sandbox (Gate 0.5).

Allows agents to verify accuracy (against a PyTorch reference) and measure cold-L2
paired ABBA CUDA-event latency of a single CUDA/CuTeDSL/Triton kernel in ~1-2 seconds
WITHOUT hot-reloading the full model or recapturing CUDA graphs!

Contract for `bench_script`:
    Define `def build_benchmark(context):` returning a dict:
        {
            "ref_fn": callable() -> torch.Tensor | tuple[torch.Tensor, ...],
            "cand_fn": callable() -> torch.Tensor | tuple[torch.Tensor, ...],
            "atol": 1e-2,          # optional
            "rtol": 1e-2,          # optional
            "min_cosine": 0.999,   # optional
            "iters": 40,           # optional
            "l2_evict_mb": 128,    # optional read-only L2 cache eviction buffer size
        }
`context` provides `context.device`, `context.compile_cuda`, `context.scratch_arena`.
"""

from __future__ import annotations

import math
import statistics
import time
import types
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .jit_cas import compile_cuda_cas
from .scratch_arena import StaticScratchArena


def _flatten_outputs(out: Any) -> list[Any]:
    if isinstance(out, (tuple, list)):
        res: list[Any] = []
        for item in out:
            res.extend(_flatten_outputs(item))
        return res
    return [out]


def _verify_tensor_outputs(ref_out: Any, cand_out: Any, *, min_cosine: float = 0.999, max_abs_diff: float = 0.1) -> dict[str, Any]:
    import torch

    r_list = _flatten_outputs(ref_out)
    c_list = _flatten_outputs(cand_out)
    if len(r_list) != len(c_list) or not r_list:
        return {"passed": False, "error": f"Output arity mismatch: {len(r_list)} vs {len(c_list)}"}

    worst_cos = 1.0
    worst_diff = 0.0
    worst_rel_l2 = 0.0
    all_finite = True
    for r, c in zip(r_list, c_list):
        if not (isinstance(r, torch.Tensor) and isinstance(c, torch.Tensor)):
            continue
        if tuple(r.shape) != tuple(c.shape):
            return {"passed": False, "error": f"Shape mismatch: {tuple(r.shape)} vs {tuple(c.shape)}"}
        rf = r.detach().float().reshape(-1)
        cf = c.detach().float().reshape(-1)
        if not (torch.isfinite(rf).all().item() and torch.isfinite(cf).all().item()):
            all_finite = False
            worst_cos = 0.0
            worst_diff = 999.0
            worst_rel_l2 = 999.0
            continue
        diff = (rf - cf).abs().max().item() if rf.numel() else 0.0
        r_norm = torch.linalg.vector_norm(rf).item()
        c_norm = torch.linalg.vector_norm(cf).item()
        if r_norm > 0 and c_norm > 0:
            cos = float(torch.dot(rf, cf).item() / (r_norm * c_norm))
        else:
            cos = 1.0 if diff == 0.0 else 0.0
        rel_l2 = float(torch.linalg.vector_norm(rf - cf).item() / max(1e-8, r_norm))
        worst_cos = min(worst_cos, cos)
        worst_diff = max(worst_diff, float(diff))
        worst_rel_l2 = max(worst_rel_l2, rel_l2)

    passed = all_finite and worst_cos >= min_cosine and worst_diff <= max_abs_diff
    return {
        "passed": passed,
        "all_finite": all_finite,
        "min_cosine": round(worst_cos, 6),
        "max_abs_diff": round(worst_diff, 6),
        "max_rel_l2": round(worst_rel_l2, 6),
        "thresholds": {"min_cosine": min_cosine, "max_abs_diff": max_abs_diff},
    }


def run_isolated_kernel_bench(script_source: str, *, work_dir: Path | None = None) -> dict[str, Any]:
    """Execute one isolated cold-L2 ABBA kernel micro-benchmark on the live GPU."""
    t0 = time.monotonic()
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mod_name = f"_opencompiler_kbench_{uuid.uuid4().hex[:12]}"
    mod = types.ModuleType(mod_name)
    arena = StaticScratchArena(device=device, capacity_bytes=32 * 1024 * 1024)
    ctx = SimpleNamespace(
        device=device,
        compile_cuda=compile_cuda_cas,
        scratch_arena=arena,
        work_dir=work_dir,
    )

    exec(compile(script_source, f"{mod_name}.py", "exec"), mod.__dict__)
    build_fn = getattr(mod, "build_benchmark", None)
    if not callable(build_fn):
        raise TypeError("Kernel benchmark script must define `def build_benchmark(context):`")

    spec = build_fn(ctx)
    if not isinstance(spec, dict) or not callable(spec.get("ref_fn")) or not callable(spec.get("cand_fn")):
        raise TypeError("build_benchmark(context) must return dict with callable `ref_fn` and `cand_fn`")

    ref_fn = spec["ref_fn"]
    cand_fn = spec["cand_fn"]
    min_cosine = float(spec.get("min_cosine", 0.999))
    max_abs_diff = float(spec.get("max_abs_diff", spec.get("atol", 0.1)))
    iters = max(4, min(200, int(spec.get("iters", 32))))
    l2_mb = max(0, min(256, int(spec.get("l2_evict_mb", 128))))

    # 1. Warmup + Exact Accuracy Verification vs Reference
    with torch.no_grad():
        ref_out = ref_fn()
        cand_out = cand_fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        acc = _verify_tensor_outputs(ref_out, cand_out, min_cosine=min_cosine, max_abs_diff=max_abs_diff)

        # 2. Cold-L2 Paired ABBA CUDA-Event Micro-Benchmark
        evict_buf = (
            torch.empty((l2_mb * 1024 * 1024 // 4,), dtype=torch.int32, device=device)
            if (device.type == "cuda" and l2_mb > 0)
            else None
        )

        def _evict_l2() -> None:
            # Read-only L2 eviction (avoids dirty writeback interference!)
            if evict_buf is not None:
                _ = evict_buf.sum()

        def _time_one(fn: Any) -> float:
            if device.type == "cuda":
                _evict_l2()
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                fn()
                e.record()
                e.synchronize()
                return float(s.elapsed_time(e)) * 1000.0  # microseconds
            ts = time.perf_counter()
            fn()
            return (time.perf_counter() - ts) * 1e6

        # Warmup 5 iterations each
        for _ in range(5):
            ref_fn()
            cand_fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        ref_us: list[float] = []
        cand_us: list[float] = []
        # Paired ABBA interleaving cancels clock & thermal drift!
        for _ in range(iters // 2):
            ref_us.append(_time_one(ref_fn))
            cand_us.append(_time_one(cand_fn))
            cand_us.append(_time_one(cand_fn))
            ref_us.append(_time_one(ref_fn))

    ref_med = statistics.median(ref_us)
    cand_med = statistics.median(cand_us)
    speedup = ref_med / max(1e-9, cand_med)
    return {
        "ok": bool(acc["passed"]),
        "accuracy": acc,
        "ref_median_us": round(ref_med, 3),
        "cand_median_us": round(cand_med, 3),
        "speedup": round(speedup, 4),
        "iters": len(ref_us),
        "l2_evict_mb": l2_mb,
        "elapsed_s": round(time.monotonic() - t0, 4),
    }
