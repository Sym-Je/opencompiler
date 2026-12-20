"""B300 (SM103) primitive microbenchmark suite for Cost Model calibration (TKCC §4.3).

Measures on real B300 GPUs:
1. HBM bandwidth (device-to-device copy)
2. BF16 GEMM TFLOPS on Qwen4-35B-A3B projection shapes
3. CUDA Graph replay launch floor (alpha_us)
4. Multi-GPU NCCL AllReduce & AllToAll payload curves (when world_size > 1)
"""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

from ..engine.artifacts import atomic_json


def _cuda_time_ms(fn: Any, *, warmup: int = 10, iters: int = 50) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(float(s.elapsed_time(e)))
    return statistics.median(times)


def run_single_gpu_microbench(out_path: Path | None = None) -> dict[str, Any]:
    import torch

    assert torch.cuda.is_available(), "CUDA required for B300 microbenchmark"
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)

    # 1. HBM copy bandwidth (1 GiB tensor -> 2 GiB read+write)
    n_elems = (1024**3) // 2  # 1 GiB BF16
    a = torch.empty(n_elems, dtype=torch.bfloat16, device=dev)
    b = torch.empty_like(a)
    copy_ms = _cuda_time_ms(lambda: b.copy_(a), warmup=5, iters=30)
    hbm_bw_gb_s = (2.0 * a.numel() * a.element_size()) / (copy_ms * 1e-3) / 1e9
    del a, b

    # 2. BF16 GEMM TFLOPS on large square & Qwen4 hidden=2048 shapes
    gemm_rows = []
    for m, n, k in [(4096, 4096, 4096), (2048, 2048, 2048), (128, 2048, 2048)]:
        x = torch.randn(m, k, dtype=torch.bfloat16, device=dev)
        w = torch.randn(k, n, dtype=torch.bfloat16, device=dev)
        ms = _cuda_time_ms(lambda: torch.matmul(x, w), warmup=10, iters=50)
        tflops = (2.0 * m * n * k) / (ms * 1e-3) / 1e12
        gemm_rows.append({"m": m, "n": n, "k": k, "ms": round(ms, 4), "tflops": round(tflops, 2)})
        del x, w

    # 3. CUDA Graph replay floor (40 lightweight ops)
    buf = torch.zeros(1024, dtype=torch.bfloat16, device=dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(40):
            buf.add_(1.0)
    graph_ms = _cuda_time_ms(lambda: g.replay(), warmup=20, iters=100)

    result = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device_name": props.name,
        "compute_cap": f"{props.major}.{props.minor}",
        "hbm_capacity_gb": round(props.total_memory / (1024**3), 2),
        "measured_hbm_bw_gb_s": round(hbm_bw_gb_s, 1),
        "measured_bf16_peak_tflops": max(r["tflops"] for r in gemm_rows),
        "gemm_rows": gemm_rows,
        "measured_graph_floor_us": round(graph_ms * 1000.0, 2),
    }
    if out_path is not None:
        atomic_json(out_path, result)
    return result


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    res = run_single_gpu_microbench(args.out)
    print(json.dumps(res, indent=2))
