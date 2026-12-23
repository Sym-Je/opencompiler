#!/usr/bin/env python3
"""Generic entrypoint for launching a persistent Fast or Slow GPU tier worker."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.umask(0o000)

from opencompiler.engine.sglang_backend import SGLangEngineBackend
from opencompiler.engine.vllm_backend import VLLMEngineBackend
from opencompiler.engine.worker_server import PersistentTierWorker

DEFAULT_PROMPTS = [
    "You are a systems compiler engineer. Explain in detail how GPU warp scheduling, shared memory bank conflicts, and asynchronous copies interact in a fused GEMM kernel.",
    "Write a complete, production-ready Python implementation of a lock-free ring buffer with backpressure metrics and explain every memory ordering invariant.",
    "Analyze the performance tradeoff between memory-bandwidth-bound decode and compute-bound prefill in modern Transformer inference engines as batch size scales from 1 to 64.",
    "Design a rigorous numerical verification suite for detecting silent KV-cache corruption across prefix-cached multi-turn requests in an LLM serving engine.",
]


def main() -> int:
    p = argparse.ArgumentParser(description="Launch OpenCompiler persistent GPU tier worker")
    p.add_argument("--tier", choices=("fast", "slow"), required=True)
    p.add_argument("--runtime-dir", type=Path, required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--tp-size", type=int, default=1)
    p.add_argument("--ep-size", type=int, default=1)
    p.add_argument("--dp-size", type=int, default=1)
    p.add_argument("--enable-dp-attention", action="store_true")
    p.add_argument("--fast-layers", type=int, default=12)
    p.add_argument("--mem-fraction", type=float, default=0.80)
    p.add_argument("--prompts-json", type=Path, default=None)
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--config", type=Path, default=None, help="Optional campaign config.json to load `objective`, `engine_backend` & `engine_kwargs`")
    p.add_argument("--backend", choices=("auto", "sglang", "vllm"), default="auto", help="Inference engine backend")
    p.add_argument("--objective-json", default=None, help="Optional JSON override for workload `objective`")
    p.add_argument("--engine-kwargs-json", default=None, help="Optional JSON override for extra engine kwargs (e.g. engram_config)")
    a = p.parse_args()

    objective = None
    engine_kwargs: dict[str, object] = {}
    cfg_backend = "sglang"
    if a.config and a.config.is_file():
        cfg_data = json.loads(a.config.read_text(encoding="utf-8"))
        objective = cfg_data.get("objective")
        cfg_backend = str(cfg_data.get("engine_backend") or "sglang").lower()
        if isinstance(cfg_data.get("engine_kwargs"), dict):
            engine_kwargs.update(cfg_data["engine_kwargs"])
    if a.objective_json:
        objective = json.loads(a.objective_json)
    if a.engine_kwargs_json:
        engine_kwargs.update(json.loads(a.engine_kwargs_json))

    prompts = (
        json.loads(a.prompts_json.read_text(encoding="utf-8"))
        if a.prompts_json and a.prompts_json.is_file()
        else list(DEFAULT_PROMPTS)
    )
    eff_backend = cfg_backend if a.backend == "auto" else a.backend
    if eff_backend == "vllm":
        backend = VLLMEngineBackend(
            model_path=a.model_path,
            tier=a.tier,
            tp_size=a.tp_size,
            ep_size=a.ep_size,
            dp_size=a.dp_size,
            enable_dp_attention=a.enable_dp_attention,
            mem_fraction_static=a.mem_fraction,
            extra_engine_kwargs=engine_kwargs or None,
        )
    else:
        backend = SGLangEngineBackend(
            model_path=a.model_path,
            tier=a.tier,
            tp_size=a.tp_size,
            ep_size=a.ep_size,
            dp_size=a.dp_size,
            enable_dp_attention=a.enable_dp_attention,
            fast_num_layers=a.fast_layers,
            mem_fraction_static=a.mem_fraction,
            extra_engine_kwargs=engine_kwargs or None,
        )
    worker = PersistentTierWorker(
        a.runtime_dir,
        a.tier,
        backend,
        prompts,
        repetitions=a.repetitions,
        max_new_tokens=a.max_new_tokens,
        objective=objective,
    )
    print(f"[opencompiler] Persistent tier={a.tier} ready; objective={worker.objective}; runtime_dir={a.runtime_dir}", flush=True)
    worker.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
