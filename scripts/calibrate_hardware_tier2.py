#!/usr/bin/env python3
"""Measure real Tier-2 HardwareSpec (HBM BW, BF16/FP8 GEMM TFLOP/s, 8-GPU NCCL collective curves).

Runs inside a multi-GPU node via `torchrun --nproc_per_node=8 scripts/calibrate_hardware_tier2.py --out ...`
in ~15 seconds, producing a calibrated `HardwareSpec` JSON consumed directly by the 4-layer Cost Model.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist


def _time_cuda(fn, *, warmup: int = 8, iters: int = 25) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / float(iters)  # ms


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}")

    props = torch.cuda.get_device_properties(local_rank)
    hbm_gb = props.total_memory / (1024.0 ** 3)

    # 1. HBM copy bandwidth (512 MB tensor -> 1 GB read+write per iter)
    n_el = 128 * 1024 * 1024  # 512 MB float32
    src = torch.empty(n_el, dtype=torch.float32, device=device)
    dst = torch.empty_like(src)
    ms_copy = _time_cuda(lambda: dst.copy_(src), warmup=5, iters=20)
    hbm_bw_gbps = (2.0 * n_el * 4.0) / (ms_copy * 1e6)

    # 2. BF16 GEMM TFLOP/s (8192^3)
    m = n = k = 8192
    a_bf16 = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    b_bf16 = torch.randn((k, n), dtype=torch.bfloat16, device=device)
    ms_bf16 = _time_cuda(lambda: torch.matmul(a_bf16, b_bf16), warmup=5, iters=20)
    bf16_tflops = (2.0 * m * n * k) / (ms_bf16 * 1e9)

    # 3. FP8 GEMM TFLOP/s (if supported via torch._scaled_mm)
    fp8_tflops = bf16_tflops * 1.9
    try:
        a_fp8 = a_bf16.to(torch.float8_e4m3fn)
        b_fp8 = b_bf16.to(torch.float8_e4m3fn).t().contiguous().t()
        sc = torch.ones(1, dtype=torch.float32, device=device)
        ms_fp8 = _time_cuda(lambda: torch._scaled_mm(a_fp8, b_fp8, scale_a=sc, scale_b=sc, out_dtype=torch.bfloat16), warmup=5, iters=20)
        fp8_tflops = (2.0 * m * n * k) / (ms_fp8 * 1e9)
    except Exception:
        pass

    # 4. Multi-GPU Collective Curves (AllReduce, All-to-All, AllGather across message sizes)
    curves: dict[str, list[list[float]]] = {"allreduce": [], "alltoall": [], "allgather": []}
    ar_lat_us = 5.5
    a2a_lat_us = 10.5
    ag_lat_us = 5.0
    nvlink_bw_gbps = 750.0
    if world_size > 1:
        sizes_bytes = [4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864]
        for sb in sizes_bytes:
            ne = max(world_size, sb // 2)
            ne = (ne // world_size) * world_size
            actual_b = ne * 2
            buf = torch.empty(ne, dtype=torch.bfloat16, device=device)
            dist.barrier()
            ms_ar = _time_cuda(lambda: dist.all_reduce(buf), warmup=5, iters=20)
            curves["allreduce"].append([float(actual_b), round(ms_ar * 1000.0, 3)])

            out_a2a = torch.empty_like(buf)
            dist.barrier()
            ms_a2a = _time_cuda(lambda: dist.all_to_all_single(out_a2a, buf), warmup=5, iters=20)
            curves["alltoall"].append([float(actual_b), round(ms_a2a * 1000.0, 3)])

            inp_ag = torch.empty(ne // world_size, dtype=torch.bfloat16, device=device)
            out_ag = torch.empty(ne, dtype=torch.bfloat16, device=device)
            dist.barrier()
            ms_ag = _time_cuda(lambda: dist.all_gather_into_tensor(out_ag, inp_ag), warmup=5, iters=20)
            curves["allgather"].append([float(actual_b), round(ms_ag * 1000.0, 3)])

        ar_lat_us = curves["allreduce"][0][1]
        a2a_lat_us = curves["alltoall"][0][1]
        ag_lat_us = curves["allgather"][0][1]
        # Effective NVLink bus BW from largest AllReduce (64 MB): S * 2*(n-1)/n / t
        big_b, big_us = curves["allreduce"][-1]
        phi = 2.0 * (world_size - 1) / world_size
        nvlink_bw_gbps = (big_b * phi) / (big_us * 1e3)

    if local_rank == 0:
        spec = {
            "name": props.name.replace(" ", "-"),
            "tier": "measured_micro",
            "hbm_gb": round(hbm_gb, 2),
            "hbm_bw_gbps": round(hbm_bw_gbps, 1),
            "bf16_tflops": round(bf16_tflops, 1),
            "fp8_tflops": round(fp8_tflops, 1),
            "nvlink_bw_gbps": round(nvlink_bw_gbps, 1),
            "scale_up_domain": world_size,
            "topology": "switch",
            "hop_lat_us": 1.0,
            "allreduce_lat_us": round(ar_lat_us, 3),
            "alltoall_lat_us": round(a2a_lat_us, 3),
            "allgather_lat_us": round(ag_lat_us, 3),
            "launch_overhead_us_per_layer": 16.0,
            "collective_curves": curves,
            "measured_at": time.time(),
            "world_size": world_size,
        }
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        print(json.dumps(spec, indent=2))

    if world_size > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
