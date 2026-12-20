#!/usr/bin/env python3
"""Stage 0 1-GPU B300 environment probe for OpenCompiler.

Inspects GPU hardware, HBM capacity, mounts, SGLang version/hooks,
Qwen4MoeForConditionalGeneration support, and pod network details,
saving a structured JSON report under /gpfs/users/jixinpeng/opencompiler/artifacts/.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path


OUT_PATH = Path("/gpfs/users/jixinpeng/opencompiler/artifacts/stage0_probe.json")


def run_cmd(cmd: list[str], timeout: int = 20) -> dict:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"rc": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except Exception as exc:
        return {"rc": -1, "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": socket.gethostname(),
        "python": sys.version,
        "platform": platform.platform(),
        "pid": os.getpid(),
    }

    report["nvidia_smi_L"] = run_cmd(["nvidia-smi", "-L"])
    report["nvidia_smi_query"] = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader",
        ]
    )
    report["hostname_I"] = run_cmd(["hostname", "-I"])
    report["df_h"] = run_cmd(["df", "-h"])

    # Check key mounts & paths
    paths_to_check = [
        "/gpfs/users/jixinpeng",
        "/gpfs/users/jixinpeng/opencompiler",
        "/gpfs/shared_data",
        "/gpfs/shared_data/maas/agentx-kit",
        "/gpfs/shared_data/maas/replay-datasets/k31-20261216-1100-1130",
        "/gpfs/share_weaver-data",
        "/gpfs/share_weaver-data/models/Qwen/Qwen4-35B-A3B",
        "/gpfs/share_weaver-data/models/Qwen/Qwen4-35B-A3B/config.json",
    ]
    report["paths"] = {
        p: {
            "exists": os.path.exists(p),
            "isdir": os.path.isdir(p),
            "readable": os.access(p, os.R_OK),
        }
        for p in paths_to_check
    }

    # Check torch / triton / flashinfer / sglang
    packages = {}
    for mod_name in ("torch", "triton", "flashinfer", "sgl_kernel", "sglang", "transformers"):
        try:
            mod = importlib.import_module(mod_name)
            packages[mod_name] = {
                "version": getattr(mod, "__version__", "unknown"),
                "file": getattr(mod, "__file__", None),
            }
        except Exception as exc:
            packages[mod_name] = {"error": f"{type(exc).__name__}: {exc}"}
    report["packages"] = packages

    try:
        import torch

        report["torch_cuda"] = {
            "available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "cuda_version": torch.version.cuda,
            "device_0_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "device_0_capability": (
                list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None
            ),
            "device_0_total_mem_gb": (
                round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
                if torch.cuda.is_available()
                else None
            ),
        }
    except Exception as exc:
        report["torch_cuda"] = {"error": f"{type(exc).__name__}: {exc}"}

    # Inspect SGLang model registry, plugin hooks, and CUDA graph runner structure
    sglang_info: dict = {}
    try:
        import sglang
        sglang_root = Path(sglang.__file__).resolve().parent
        sglang_info["root"] = str(sglang_root)
        sglang_info["git_head"] = run_cmd(["git", "-C", str(sglang_root.parent), "rev-parse", "HEAD"])
    except Exception as exc:
        sglang_info["root_error"] = f"{type(exc).__name__}: {exc}"

    try:
        from sglang.srt.models.registry import ModelRegistry

        supported = sorted(ModelRegistry.get_supported_archs())
        qwen_archs = [a for a in supported if "qwen" in a.lower()]
        sglang_info["total_supported_archs"] = len(supported)
        sglang_info["qwen_archs"] = qwen_archs
        sglang_info["has_Qwen4MoeForConditionalGeneration"] = (
            "Qwen4MoeForConditionalGeneration" in supported
        )
        # Try finding qwen4 files under sglang/srt/models
        if "root" in sglang_info:
            models_dir = Path(sglang_info["root"]) / "srt" / "models"
            if models_dir.exists():
                sglang_info["qwen_model_files"] = sorted(
                    p.name for p in models_dir.glob("*qwen*")
                )
    except Exception as exc:
        sglang_info["registry_error"] = f"{type(exc).__name__}: {exc}"

    # Check SGLang plugin system & ModelRunner / CudaGraphRunner / Engine APIs
    for probe_name, mod_path, sym in [
        ("model_runner", "sglang.srt.model_executor.model_runner", "ModelRunner"),
        ("cuda_graph_runner", "sglang.srt.model_executor.cuda_graph_runner", "CudaGraphRunner"),
        ("tp_worker", "sglang.srt.managers.tp_worker", "TpModelWorker"),
        ("scheduler", "sglang.srt.managers.scheduler", "Scheduler"),
        ("engine", "sglang.srt.entrypoints.engine", "Engine"),
        ("plugins", "sglang.srt.plugins", None),
        ("server_args", "sglang.srt.server_args", "ServerArgs"),
    ]:
        try:
            m = importlib.import_module(mod_path)
            entry = {"module_file": getattr(m, "__file__", None)}
            if sym and hasattr(m, sym):
                obj = getattr(m, sym)
                entry["symbol"] = sym
                entry["methods_sample"] = sorted(
                    k for k in dir(obj)
                    if any(
                        tok in k.lower()
                        for tok in ("graph", "capture", "forward", "weight", "layer", "rpc", "plugin", "reload", "flush", "cache")
                    )
                )[:60]
            else:
                entry["attrs_sample"] = sorted(k for k in dir(m) if not k.startswith("__"))[:40]
            sglang_info[probe_name] = entry
        except Exception as exc:
            sglang_info[probe_name] = {"error": f"{type(exc).__name__}: {exc}"}

    # Check ServerArgs fields relevant to layer truncation, graphs, plugins, ep/tp
    try:
        from sglang.srt.server_args import ServerArgs
        import dataclasses

        fields = [f.name for f in dataclasses.fields(ServerArgs)]
        sglang_info["server_args_relevant"] = [
            f
            for f in fields
            if any(
                k in f
                for k in (
                    "plugin",
                    "graph",
                    "layer",
                    "override",
                    "ep_",
                    "tp_",
                    "dp_",
                    "moe",
                    "mem_fraction",
                    "chunked",
                    "speculative",
                    "disable_cuda_graph",
                    "cuda_graph_bs",
                    "json_model",
                )
            )
        ]
    except Exception as exc:
        sglang_info["server_args_fields_error"] = f"{type(exc).__name__}: {exc}"

    report["sglang"] = sglang_info

    # Check dev machine reachability (basic TCP connect check to 10.233.109.170:22 or ICMP/route)
    report["ip_route"] = run_cmd(["ip", "route"])

    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Wrote Stage 0 probe report to {OUT_PATH}")
    print(json.dumps(
        {
            "gpu": report.get("torch_cuda"),
            "paths_ok": {k: v["exists"] for k, v in report["paths"].items()},
            "sglang_ver": report["packages"].get("sglang"),
            "has_qwen4": sglang_info.get("has_Qwen4MoeForConditionalGeneration"),
            "qwen_archs": sglang_info.get("qwen_archs"),
        },
        indent=2,
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
