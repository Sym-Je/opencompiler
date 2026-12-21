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

import contextlib
import fcntl
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
import types
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .jit_cas import compile_cuda_cas, compile_cuda_raw_cas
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


class _YieldableGpuLock:
    """Inter-process exclusive GPU lock that temporarily yields during pure-CPU `nvcc` compilation.

    Guarantees ZERO concurrent CUDA context init or tensor allocation on the GPU (protecting
    Fast Tier's ~0.1% CV timing) while allowing 4x parallel CPU `nvcc` builds!
    """

    def __init__(self, lock_path: Path | None) -> None:
        self.lock_path = lock_path
        self._fh: Any = None
        self._held = False

    def acquire(self) -> None:
        if self.lock_path is None or self._held:
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if self._fh is None:
            self._fh = self.lock_path.open("a+")
        fcntl.flock(self._fh, fcntl.LOCK_EX)
        self._held = True

    def release(self) -> None:
        if not self._held or self._fh is None:
            return
        fcntl.flock(self._fh, fcntl.LOCK_UN)
        self._held = False

    def close(self) -> None:
        self.release()
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None

    @contextlib.contextmanager
    def yielded(self):
        was_held = self._held
        if was_held:
            self.release()
        try:
            yield
        finally:
            if was_held:
                self.acquire()


def run_isolated_kernel_bench(
    script_source: str,
    *,
    work_dir: Path | None = None,
    gpu_lock_path: Path | None = None,
) -> dict[str, Any]:
    """Execute one isolated cold-L2 ABBA kernel micro-benchmark on the live GPU.

    Holds `gpu_lock_path` around ALL GPU/CUDA work (preventing CUDA context-init jitter on
    concurrent `evaluate_candidate` runs) and automatically YIELDS the GPU lock during pure-CPU
    `nvcc` compilation inside `compile_cuda` / `compile_cuda_raw`!
    """
    t0 = time.monotonic()
    gpu_lock = _YieldableGpuLock(gpu_lock_path)
    gpu_lock.acquire()
    compile_s_accum = 0.0
    compile_audits: list[dict[str, Any]] = []
    try:
        import torch
        from .jit_cas import resolve_cuda_arch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        resolved_arch = resolve_cuda_arch()

        def _yielding_compile_cuda(*args: Any, **kwargs: Any):
            nonlocal compile_s_accum
            kwargs.setdefault("arch", resolved_arch)
            tc0 = time.monotonic()
            with gpu_lock.yielded():
                res = compile_cuda_cas(*args, **kwargs)
            compile_s_accum += time.monotonic() - tc0
            if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict):
                aud = res[1].get("audit")
                if isinstance(aud, dict):
                    compile_audits.append(
                        {
                            "digest": res[1].get("digest"),
                            "cache_hit": res[1].get("cache_hit"),
                            "ptxas": aud.get("ptxas"),
                            "sass_mix": aud.get("sass_mix"),
                        }
                    )
            return res

        def _yielding_compile_cuda_raw(*args: Any, **kwargs: Any):
            nonlocal compile_s_accum
            kwargs.setdefault("arch", resolved_arch)
            tc0 = time.monotonic()
            with gpu_lock.yielded():
                res = compile_cuda_raw_cas(*args, **kwargs)
            compile_s_accum += time.monotonic() - tc0
            if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict):
                aud = res[1].get("audit")
                if isinstance(aud, dict):
                    compile_audits.append(
                        {
                            "digest": res[1].get("digest"),
                            "cache_hit": res[1].get("cache_hit"),
                            "cabi": True,
                            "ptxas": aud.get("ptxas"),
                            "sass_mix": aud.get("sass_mix"),
                        }
                    )
            return res

        mod_name = f"_opencompiler_kbench_{uuid.uuid4().hex[:12]}"
        mod = types.ModuleType(mod_name)
        arena = StaticScratchArena(device=device, capacity_bytes=32 * 1024 * 1024)
        ctx = SimpleNamespace(
            device=device,
            compile_cuda=_yielding_compile_cuda,
            compile_cuda_raw=_yielding_compile_cuda_raw,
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

        t_gpu0 = time.monotonic()
        with torch.no_grad():
            ref_out = ref_fn()
            cand_out = cand_fn()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            acc = _verify_tensor_outputs(ref_out, cand_out, min_cosine=min_cosine, max_abs_diff=max_abs_diff)

            evict_buf = (
                torch.empty((l2_mb * 1024 * 1024 // 4,), dtype=torch.int32, device=device)
                if (device.type == "cuda" and l2_mb > 0)
                else None
            )

            def _evict_l2() -> None:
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
                    return float(s.elapsed_time(e)) * 1000.0
                ts = time.perf_counter()
                fn()
                return (time.perf_counter() - ts) * 1e6

            for _ in range(5):
                ref_fn()
                cand_fn()
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            ref_us: list[float] = []
            cand_us: list[float] = []
            for _ in range(iters // 2):
                ref_us.append(_time_one(ref_fn))
                cand_us.append(_time_one(cand_fn))
                cand_us.append(_time_one(cand_fn))
                ref_us.append(_time_one(ref_fn))

            # Zero-privilege Hardware Microscope: quick Warm-L2 pass (~0.1s) reveals whether
            # kernel is HBM-bandwidth-bound (cold/warm > 1.5) vs compute/latency-bound (≈ 1.0)!
            warm_ref_us: list[float] = []
            warm_cand_us: list[float] = []
            if device.type == "cuda" and l2_mb > 0:
                def _time_warm(fn: Any) -> float:
                    s = torch.cuda.Event(enable_timing=True)
                    e = torch.cuda.Event(enable_timing=True)
                    s.record()
                    fn()
                    e.record()
                    e.synchronize()
                    return float(s.elapsed_time(e)) * 1000.0

                for _ in range(3):
                    ref_fn()
                    cand_fn()
                for _ in range(6):
                    warm_ref_us.append(_time_warm(ref_fn))
                    warm_cand_us.append(_time_warm(cand_fn))
        t_gpu_s = time.monotonic() - t_gpu0
    finally:
        gpu_lock.close()

    ref_med = statistics.median(ref_us)
    cand_med = statistics.median(cand_us)
    speedup = ref_med / max(1e-9, cand_med)
    microscope: dict[str, Any] = {}
    if warm_cand_us and warm_ref_us:
        w_ref = statistics.median(warm_ref_us)
        w_cand = statistics.median(warm_cand_us)
        c2w_cand = cand_med / max(1e-9, w_cand)
        microscope["warm_ref_median_us"] = round(w_ref, 3)
        microscope["warm_cand_median_us"] = round(w_cand, 3)
        microscope["warm_speedup"] = round(w_ref / max(1e-9, w_cand), 4)
        microscope["cand_cold_to_warm_ratio"] = round(c2w_cand, 3)
        microscope["regime_hint"] = (
            "hbm_bandwidth_bound" if c2w_cand >= 1.45 else ("mixed_l2_compute" if c2w_cand >= 1.15 else "compute_or_latency_bound")
        )
    bytes_moved = spec.get("bytes_moved")
    if isinstance(bytes_moved, (int, float)) and bytes_moved > 0:
        microscope["cand_hbm_gbps"] = round(float(bytes_moved) / (max(1e-9, cand_med) * 1e3), 1)
        microscope["ref_hbm_gbps"] = round(float(bytes_moved) / (max(1e-9, ref_med) * 1e3), 1)
    else:
        # Auto-estimate lower-bound output traffic (bytes written) when `bytes_moved` is omitted
        out_bytes = sum(t.numel() * t.element_size() for t in _flatten_outputs(cand_out) if isinstance(t, torch.Tensor))
        if out_bytes > 0:
            microscope["est_min_out_gbps"] = round(float(out_bytes) / (max(1e-9, cand_med) * 1e3), 1)
    if compile_audits:
        microscope["compile_audits"] = compile_audits[-4:]
    used_cabi = any(a.get("cabi") for a in compile_audits)
    if compile_s_accum > 15.0 and not used_cabi:
        microscope["compile_hint"] = (
            f"Cold load_inline build took {compile_s_accum:.1f}s; use context.compile_cuda_raw for ~3-4s C-ABI builds."
        )
    return {
        "ok": bool(acc["passed"]),
        "accuracy": acc,
        "ref_median_us": round(ref_med, 3),
        "cand_median_us": round(cand_med, 3),
        "speedup": round(speedup, 4),
        "microscope": microscope or None,
        "iters": len(ref_us),
        "l2_evict_mb": l2_mb,
        "compile_build_s": round(compile_s_accum, 4),
        "gpu_exec_s": round(t_gpu_s, 4),
        "elapsed_s": round(time.monotonic() - t0, 4),
    }


def run_isolated_kernel_bench_subprocess(
    script_source: str,
    *,
    timeout_s: float = 240.0,
    gpu_lock_path: Path | None = None,
) -> dict[str, Any]:
    """Run `run_isolated_kernel_bench` in an isolated child process so sticky CUDA errors
    (`cudaErrorIllegalAddress`, misaligned access, SIGSEGV) cannot poison the parent SGLang engine,
    and CPU compilation runs lock-free in parallel while GPU timing acquires `gpu_lock_path`.
    """
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="oc_kbench_") as tmp:
        td = Path(tmp)
        script_path = td / "bench_script.py"
        out_path = td / "result.json"
        script_path.write_text(script_source, encoding="utf-8")
        cmd = [sys.executable, "-m", "opencompiler.engine.kernel_bench", str(script_path), str(out_path)]
        if gpu_lock_path is not None:
            cmd.append(str(gpu_lock_path))
        env = dict(os.environ)
        env.setdefault("MAX_JOBS", "4")
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "error": f"bench_kernel timed out after {timeout_s:.0f}s (isolated subprocess killed; Fast engine unaffected)",
                "isolated_subprocess": True,
                "elapsed_s": round(time.monotonic() - t0, 4),
            }
        if out_path.is_file():
            try:
                data = json.loads(out_path.read_text(encoding="utf-8"))
                data["isolated_subprocess"] = True
                data["elapsed_s"] = round(time.monotonic() - t0, 4)
                return data
            except Exception:
                pass
        err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-1800:]
        return {
            "ok": False,
            "error": err_tail or f"bench_kernel child exited with code {proc.returncode}",
            "returncode": proc.returncode,
            "isolated_subprocess": True,
            "elapsed_s": round(time.monotonic() - t0, 4),
        }


def _main() -> None:
    if len(sys.argv) not in (3, 4):
        raise SystemExit("Usage: python -m opencompiler.engine.kernel_bench <script.py> <out.json> [gpu_lock_path]")
    script_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    gpu_lock_path = Path(sys.argv[3]) if len(sys.argv) == 4 else None
    try:
        # Lower CPU scheduling priority slightly so parallel nvcc builds never starve SGLang's scheduler
        try:
            os.nice(8)
        except OSError:
            pass
        res = run_isolated_kernel_bench(
            script_path.read_text(encoding="utf-8"),
            work_dir=script_path.parent,
            gpu_lock_path=gpu_lock_path,
        )
    except Exception as exc:
        import traceback

        res = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-1500:],
        }
    out_path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    _main()
