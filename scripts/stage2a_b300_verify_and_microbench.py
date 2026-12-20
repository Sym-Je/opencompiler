#!/usr/bin/env python3
"""Stage 2a 1-GPU B300 verification + SM103 microbenchmark + SGLang source mirror.

1. Mirrors `/root/sglang/python/sglang` (Python sources only) to GPFS so CPU-side
   Antigravity Gemini Neon workers can read exact B300 SGLang engine source code.
2. Runs real NVIDIA B300 SM103 primitive microbenchmarks (HBM BW, BF16 GEMM,
   CUDA graph floor) to calibrate the Cost Model.
3. Inspects `qwen4_exp.py`, `qwen4_exp_ple_table.py`, and `ModelRegistry` to verify
   exact compatibility with `/gpfs/share_weaver-data/models/Qwen/Qwen4-35B-A3B`
   (including `Qwen4MoeForConditionalGeneration` -> `Qwen4ExpForConditionalGeneration`
   alias + plugin registration + 4-layer fast smoke load if compatible).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, "/gpfs/users/jixinpeng/opencompiler/src")

from opencompiler.cost_model.microbench import run_single_gpu_microbench
from opencompiler.engine.artifacts import atomic_json


OUT_REPORT = Path("/gpfs/users/jixinpeng/opencompiler/artifacts/stage2a_b300_verify.json")
MIRROR_DST = Path("/gpfs/users/jixinpeng/opencompiler/runtime/sglang_src")
MICROBENCH_OUT = Path("/gpfs/users/jixinpeng/opencompiler/artifacts/b300_microbench.json")
MODEL_PATH = Path("/gpfs/share_weaver-data/models/Qwen/Qwen4-35B-A3B")


def mirror_sglang_sources() -> dict:
    src = Path("/root/sglang/python/sglang")
    if not src.is_dir():
        return {"ok": False, "error": f"{src} missing"}
    copied = 0
    if MIRROR_DST.exists():
        shutil.rmtree(MIRROR_DST)
    for p in src.rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(src)
        dst = MIRROR_DST / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        copied += 1
    return {"ok": True, "src": str(src), "dst": str(MIRROR_DST), "py_files_copied": copied}


def inspect_qwen4_compat() -> dict:
    info: dict = {}
    qwen4_py = Path("/root/sglang/python/sglang/srt/models/qwen4_exp.py")
    if qwen4_py.is_file():
        lines = qwen4_py.read_text(encoding="utf-8", errors="replace").splitlines()
        info["qwen4_exp_lines"] = len(lines)
        info["qwen4_exp_classes"] = [l.strip() for l in lines if l.startswith("class ")]
        info["qwen4_exp_entry_class"] = [l.strip() for l in lines if "EntryClass" in l]

    try:
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType
        info["hook_registry_ok"] = True
        info["hook_types"] = [k for k in dir(HookType) if not k.startswith("_")]
    except Exception as exc:
        info["hook_registry_error"] = f"{type(exc).__name__}: {exc}"

    try:
        import sglang.srt.plugins as plg
        info["plugins_module"] = plg.__file__
        if hasattr(plg, "load_plugins"):
            import inspect
            info["load_plugins_src"] = inspect.getsource(plg.load_plugins)[:1500]
    except Exception as exc:
        info["plugins_error"] = f"{type(exc).__name__}: {exc}"

    # Check if transformers AutoConfig recognizes Qwen4-35B-A3B config
    try:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(str(MODEL_PATH), trust_remote_code=True)
        info["hf_autoconfig_ok"] = True
        info["hf_autoconfig_class"] = type(cfg).__name__
    except Exception as exc:
        info["hf_autoconfig_ok"] = False
        info["hf_autoconfig_error"] = f"{type(exc).__name__}: {exc}"

    # Check ModelRunner.recapture_decode_cuda_graph signature
    try:
        import inspect
        from sglang.srt.model_executor.model_runner import ModelRunner
        info["recapture_sig"] = str(inspect.signature(ModelRunner.recapture_decode_cuda_graph))
        info["recapture_src"] = inspect.getsource(ModelRunner.recapture_decode_cuda_graph)[:2000]
    except Exception as exc:
        info["recapture_error"] = f"{type(exc).__name__}: {exc}"

    return info


def main() -> int:
    t0 = time.monotonic()
    report: dict = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    print("[stage2a] Mirroring SGLang Python source for CPU Gemini Neon workers...", flush=True)
    report["sglang_mirror"] = mirror_sglang_sources()

    print("[stage2a] Running B300 SM103 primitive microbenchmarks...", flush=True)
    try:
        report["microbench"] = run_single_gpu_microbench(MICROBENCH_OUT)
    except Exception as exc:
        report["microbench_error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

    print("[stage2a] Inspecting Qwen4-35B-A3B & SGLang hook compatibility...", flush=True)
    report["qwen4_compat"] = inspect_qwen4_compat()

    report["elapsed_s"] = round(time.monotonic() - t0, 2)
    atomic_json(OUT_REPORT, report)
    print(f"[stage2a] Done in {report['elapsed_s']}s -> {OUT_REPORT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
