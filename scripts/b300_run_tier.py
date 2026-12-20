#!/usr/bin/env python3
"""B300 Job entrypoint for launching a persistent Fast or Slow tier worker."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.umask(0o000)

from opencompiler.engine.sglang_backend import SGLangEngineBackend
from opencompiler.engine.worker_server import MockEngineBackend, PersistentTierWorker


DEFAULT_PROMPTS = [
    "You are a systems compiler engineer. Explain in detail how GPU warp scheduling, shared memory bank conflicts, and TMA asynchronous copies interact in a fused Mixture-of-Experts GEMM kernel on NVIDIA Blackwell.",
    "Write a complete, production-ready Python implementation of a lock-free ring buffer with backpressure metrics and explain every memory ordering invariant.",
    "Analyze the performance tradeoff between Tensor Parallelism and Expert Parallelism for a 40-layer 256-expert MoE model when batch size increases from 1 to 64 under skewed Zipf routing.",
    "Design a rigorous numerical verification suite for detecting silent KV-cache corruption across prefix-cached multi-turn requests in an LLM serving engine.",
]


def main() -> int:
    p = argparse.ArgumentParser(description="Launch OpenCompiler persistent B300 tier worker")
    p.add_argument("--tier", choices=("fast", "slow"), required=True)
    p.add_argument("--runtime-dir", type=Path, required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--tp-size", type=int, default=2)
    p.add_argument("--ep-size", type=int, default=1)
    p.add_argument("--fast-layers", type=int, default=12)
    p.add_argument("--mem-fraction", type=float, default=0.80)
    p.add_argument("--prompts-json", type=Path, default=None)
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--http-port", type=int, default=0)
    p.add_argument("--mock", action="store_true")
    a = p.parse_args()

    prompts = (
        json.loads(a.prompts_json.read_text(encoding="utf-8"))
        if a.prompts_json and a.prompts_json.is_file()
        else list(DEFAULT_PROMPTS)
    )

    if a.mock:
        backend = MockEngineBackend(tier=a.tier)
    else:
        backend = SGLangEngineBackend(
            model_path=a.model_path,
            tier=a.tier,
            tp_size=a.tp_size,
            ep_size=a.ep_size,
            fast_num_layers=a.fast_layers,
            mem_fraction_static=a.mem_fraction,
        )

    worker = PersistentTierWorker(
        a.runtime_dir,
        a.tier,
        backend,
        prompts,
        repetitions=a.repetitions,
        max_new_tokens=a.max_new_tokens,
        http_port=a.http_port,
    )
    print(f"[opencompiler] Persistent tier={a.tier} ready; runtime_dir={a.runtime_dir}", flush=True)
    worker.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
