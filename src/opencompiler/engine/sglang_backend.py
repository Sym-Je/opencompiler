"""Real SGLang persistent engine backend for B300 (SM103) Fast/Slow tiers.

Connects PersistentTierWorker to a resident SGLang Engine with:
- Zero upstream SGLang edits (uses opencompiler.engine.plugin hooks)
- Fast-tier layer subset truncation via OPENCOMPILER_FAST_LAYER_SUBSET
- Transactional direct A->B hot-reload with compact geometric BS CUDA graphs
- Prefix-cached real prompt cohorts + pure-GPU CUDA Event timing + CUPTI profiling
"""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

from .layer_subset import configure_fast_subset_env, default_fast_layer_ids
from .plugin import RPC_METHOD
from .shadow_graph import DEFAULT_COMPACT_BS_LADDER
from .worker_server import EngineBackendAdapter


class SGLangEngineBackend(EngineBackendAdapter):
    def __init__(
        self,
        *,
        model_path: str,
        tier: str,
        tp_size: int = 2,
        ep_size: int = 1,
        fast_num_layers: int = 12,
        mem_fraction_static: float = 0.80,
        bs_ladder: list[int] | None = None,
        extra_engine_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.model_path = str(model_path)
        self.tier = tier
        self.tp_size = int(tp_size)
        self.ep_size = int(ep_size)
        self.bs_ladder = list(bs_ladder or DEFAULT_COMPACT_BS_LADDER)
        self.subset_manifest: dict[str, Any] | None = None

        # Configure persistent compile caches on GPFS for cross-submission binary reuse (TKCC §4.2)
        cache_root = Path("/gpfs/users/jixinpeng/opencompiler/cache")
        for env_key, sub in (
            ("TRITON_CACHE_DIR", "triton"),
            ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
            ("SGLANG_CACHE_DIR", "sglang"),
            ("DG_JIT_CACHE_DIR", "deepgemm"),
        ):
            p = cache_root / sub
            p.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault(env_key, str(p))

        # Ensure opencompiler plugin hooks register inside SGLang workers
        existing_plugins = os.environ.get("SGLANG_PLUGINS", "").strip()
        if "opencompiler.engine.plugin" not in existing_plugins:
            os.environ["SGLANG_PLUGINS"] = (
                f"{existing_plugins},opencompiler.engine.plugin"
                if existing_plugins
                else "opencompiler.engine.plugin"
            )

        engine_kwargs: dict[str, Any] = {
            "model_path": self.model_path,
            "tp_size": self.tp_size,
            "trust_remote_code": True,
            "mem_fraction_static": mem_fraction_static,
            "cuda_graph_bs_decode": self.bs_ladder,
        }
        if self.ep_size > 1:
            engine_kwargs["ep_size"] = self.ep_size

        if tier == "fast":
            cfg = json.loads((Path(self.model_path) / "config.json").read_text(encoding="utf-8"))
            tc = cfg.get("text_config", cfg)
            total_layers = int(tc["num_hidden_layers"])
            if fast_num_layers < total_layers:
                block_sz = int(tc.get("full_attention_interval", 1) or 1)
                req_ids = list(tc.get("ple_layer_ids") or [])
                selected = default_fast_layer_ids(
                    total_layers, target_count=fast_num_layers, block_size=block_sz, required_ids=req_ids
                )
                self.subset_manifest = configure_fast_subset_env(self.model_path, selected)
                engine_kwargs["json_model_override_args"] = json.dumps(self.subset_manifest["overrides"])

        if extra_engine_kwargs:
            engine_kwargs.update(extra_engine_kwargs)

        import sglang as sgl

        self.started_at = time.time()
        t0 = time.monotonic()
        self.engine = sgl.Engine(**engine_kwargs)
        self.startup_s = round(time.monotonic() - t0, 3)

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        tm = getattr(self.engine, "tokenizer_manager", None)
        fn = getattr(tm, "send_rpc_request", None) or getattr(self.engine, "send_rpc_request", None)
        if fn is None:
            raise RuntimeError("SGLang Engine does not expose send_rpc_request")
        import asyncio

        coro = fn(RPC_METHOD, {"payload": json.dumps(payload)})
        if asyncio.iscoroutine(coro):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                    out = ex.submit(asyncio.run, coro).result()
            else:
                out = asyncio.run(coro)
        else:
            out = coro
        msg = getattr(out, "message", None)
        if isinstance(msg, str):
            return json.loads(msg)
        return {"ok": bool(getattr(out, "success", False)), "raw": str(out)}

    def info(self) -> dict[str, Any]:
        return {
            "backend": "sglang",
            "tier": self.tier,
            "model_path": self.model_path,
            "tp_size": self.tp_size,
            "ep_size": self.ep_size,
            "startup_s": self.startup_s,
            "fast_layer_subset": self.subset_manifest["original_layer_ids"] if self.subset_manifest else None,
        }

    def direct_swap(self, bundle_dir: Path, manifest_digest: str | None = None) -> dict[str, Any]:
        res = self._rpc(
            {
                "action": "direct_swap",
                "bundle_dir": str(bundle_dir.resolve()),
                "manifest_digest": manifest_digest,
                "bs_ladder": self.bs_ladder,
                "preserve_kv_cache": True,
            }
        )
        if not res.get("ok"):
            raise RuntimeError(f"direct_swap failed: {res.get('error')}")
        return res

    def restore_baseline(self) -> dict[str, Any]:
        res = self._rpc({"action": "restore_baseline", "bs_ladder": self.bs_ladder})
        if not res.get("ok"):
            raise RuntimeError(f"restore_baseline failed: {res.get('error')}")
        return res

    def reset_timing(self) -> None:
        self._rpc({"action": "reset_timing"})

    def timing_snapshot(self) -> dict[str, Any]:
        return self._rpc({"action": "status"})

    def run_workload_sample(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int = 32,
        collect_logits: bool = False,
    ) -> dict[str, Any]:
        sampling_params: dict[str, Any] = {
            "temperature": 0.0,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": True,
        }
        self.reset_timing()
        t0 = time.monotonic()
        outputs = self.engine.generate(
            prompts,
            sampling_params=sampling_params,
            return_logprob=collect_logits,
            top_logprobs_num=8 if collect_logits else 0,
        )
        wall_s = max(1e-6, time.monotonic() - t0)
        snap = self.timing_snapshot()
        timing = snap.get("timing") or {}
        buckets = timing.get("buckets") or {}

        # Prefer pure-GPU decode bucket timing over CPU wall clock!
        decode_ms = [
            float(b["mean_ms"])
            for k, b in buckets.items()
            if k.startswith("decode/") and int(b.get("n", 0)) >= 2
        ]
        if decode_ms:
            median_step_ms = statistics.median(decode_ms)
        else:
            median_step_ms = (wall_s / max(1, max_new_tokens)) * 1000.0

        logits: list[list[float]] = []
        if collect_logits and isinstance(outputs, list):
            for row in outputs:
                meta = row.get("meta_info") or {}
                top_lp = meta.get("output_top_logprobs") or []
                vec: list[float] = []
                for step_top in top_lp[:4]:
                    if isinstance(step_top, list):
                        for item in step_top[:4]:
                            if isinstance(item, (list, tuple)) and item:
                                vec.append(float(item[0]))
                if vec:
                    logits.append(vec)

        return {
            "median_step_ms": median_step_ms,
            "wall_s": round(wall_s, 4),
            "tokens_per_s": round((len(prompts) * max_new_tokens) / wall_s, 2),
            "gpu_buckets": buckets,
            "logits": logits,
        }

    def profile_cupti(self, prompts: list[str], *, max_new_tokens: int = 16) -> dict[str, Any]:
        import torch

        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities, record_shapes=False) as prof:
            self.run_workload_sample(prompts[: min(8, len(prompts))], max_new_tokens=max_new_tokens)

        avgs = prof.key_averages()
        cuda_rows = []
        total_cuda_us = 0.0
        for item in avgs:
            self_cuda = float(getattr(item, "self_device_time_total", getattr(item, "self_cuda_time_total", 0.0)))
            if self_cuda > 0:
                total_cuda_us += self_cuda
                cuda_rows.append((self_cuda, item.key, int(item.count)))
        cuda_rows.sort(reverse=True)
        top = [
            {
                "name": name,
                "pct": round(us / max(1e-9, total_cuda_us) * 100.0, 2),
                "total_ms": round(us / 1000.0, 4),
                "calls": calls,
            }
            for us, name, calls in cuda_rows[:20]
        ]
        return {
            "kind": "cupti_top_kernels_v1",
            "scored": False,
            "total_cuda_ms": round(total_cuda_us / 1000.0, 3),
            "kernels": top,
        }
