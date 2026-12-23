"""Real vLLM V1 persistent engine backend for OpenCompiler.

Connects PersistentTierWorker to a resident vLLM V1 LLM instance using vLLM's official
`worker_extension_cls` + `collective_rpc` (zero upstream vLLM source edits):
- Supports TP / EP / DP (`DEP2`, `DEP4`, `DEP8`, `TP4`, etc.) and arbitrary live MaaS engine kwargs
  (`all2all_backend`, `attention_config`, `kv_cache_dtype`, `speculative_config`, `engram_config`, etc.)
- Transactional direct A->B hot-reload preserving resident weights & KV Cache pools
- Multi-batch unaligned blind Prefill matrix + cold/cached KV preservation + CUPTI critical-path profiling
"""

from __future__ import annotations

import os
import statistics
import time
from pathlib import Path
from typing import Any

from .worker_server import EngineBackendAdapter

VLLM_WORKER_EXT_CLS = "opencompiler.engine.vllm_worker_ext.OpenCompilerVLLMWorkerExtension"


class VLLMEngineBackend(EngineBackendAdapter):
    def __init__(
        self,
        *,
        model_path: str,
        tier: str,
        tp_size: int = 1,
        ep_size: int = 1,
        dp_size: int = 1,
        enable_dp_attention: bool = False,
        mem_fraction_static: float = 0.90,
        cache_dir: Path | None = None,
        extra_engine_kwargs: dict[str, Any] | None = None,
        _llm_override: Any = None,
    ) -> None:
        self.model_path = str(model_path)
        self.tier = str(tier)
        self.tp_size = int(tp_size)
        self.ep_size = int(ep_size)
        self.dp_size = int(dp_size)
        self.enable_dp_attention = bool(enable_dp_attention or dp_size > 1)
        self._tokenized_doc_cache: dict[str, list[int]] = {}

        # Configure persistent compile caches for cross-submission binary reuse
        env_cache = os.environ.get("OPENCOMPILER_CACHE_DIR")
        if cache_dir is not None:
            cache_root = Path(cache_dir).resolve()
        elif env_cache:
            cache_root = Path(env_cache).expanduser().resolve()
        else:
            repo_root = Path(__file__).resolve().parents[3]
            cache_root = (repo_root / "cache") if (repo_root / "pyproject.toml").is_file() else (Path.cwd() / "cache")
        for env_key, sub in (
            ("TRITON_CACHE_DIR", "triton"),
            ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
            ("VLLM_CACHE_ROOT", "vllm"),
            ("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", "vllm_flashinfer"),
            ("VLLM_TRITON_AUTOTUNE_CACHE_DIR", "vllm_triton"),
        ):
            p = cache_root / sub
            p.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault(env_key, str(p))

        t0 = time.monotonic()
        if _llm_override is not None:
            self.llm = _llm_override
        else:
            from vllm import LLM

            llm_kwargs: dict[str, Any] = {
                "model": self.model_path,
                "trust_remote_code": True,
                "tensor_parallel_size": self.tp_size,
                "gpu_memory_utilization": float(mem_fraction_static),
                "worker_extension_cls": VLLM_WORKER_EXT_CLS,
            }
            if self.dp_size > 1:
                llm_kwargs["data_parallel_size"] = self.dp_size
            if self.ep_size > 1:
                llm_kwargs["enable_expert_parallel"] = True
            if extra_engine_kwargs:
                llm_kwargs.update(extra_engine_kwargs)
            self.llm = LLM(**llm_kwargs)
        self.startup_s = round(time.monotonic() - t0, 3)

    def _rpc(self, req: dict[str, Any]) -> dict[str, Any]:
        replies = self.llm.collective_rpc("oc_rpc", args=(req,))
        if isinstance(replies, list) and replies:
            # Verify every rank succeeded; return rank 0's payload
            for rep in replies:
                if isinstance(rep, dict) and rep.get("ok") is False:
                    return rep
            for rep in replies:
                if isinstance(rep, dict) and int(rep.get("rank", 0)) == 0:
                    return rep
            return replies[0] if isinstance(replies[0], dict) else {"ok": True, "reply": replies[0]}
        if isinstance(replies, dict):
            return replies
        return {"ok": True, "reply": replies}

    def info(self) -> dict[str, Any]:
        return {
            "backend": "vllm",
            "tier": self.tier,
            "model_path": self.model_path,
            "tp_size": self.tp_size,
            "ep_size": self.ep_size,
            "dp_size": self.dp_size,
            "startup_s": self.startup_s,
        }

    def direct_swap(self, bundle_dir: Path, manifest_digest: str | None = None) -> dict[str, Any]:
        res = self._rpc({
            "action": "direct_swap",
            "bundle_dir": str(Path(bundle_dir).resolve()),
            "manifest_digest": manifest_digest,
        })
        if not res.get("ok"):
            raise RuntimeError(f"vLLM direct_swap failed: {res.get('error')}")
        return res

    def restore_baseline(self) -> dict[str, Any]:
        res = self._rpc({"action": "restore_baseline"})
        if not res.get("ok"):
            raise RuntimeError(f"vLLM restore_baseline failed: {res.get('error')}")
        return res

    def reset_timing(self) -> None:
        self._rpc({"action": "reset_timing"})

    def set_token_lock(self, mode: str) -> dict[str, Any]:
        return self._rpc({"action": "set_token_lock", "mode": mode})

    def timing_snapshot(self) -> dict[str, Any]:
        return self._rpc({"action": "status"})

    def flush_cache(self) -> None:
        fn = getattr(self.llm, "reset_prefix_cache", None)
        if callable(fn):
            fn()

    def equalize_prefill_prompts(self, prompts: list[str], *, target_tokens: int = 4096) -> list[str]:
        return self.slice_prefill_prompts(prompts, target_tokens=target_tokens, offset_tokens=0)

    def slice_prefill_prompts(
        self, prompts: list[str], *, target_tokens: int = 4096, offset_tokens: int = 0
    ) -> list[str]:
        get_tok = getattr(self.llm, "get_tokenizer", None)
        tok = get_tok() if callable(get_tok) else None
        if tok is None or not prompts:
            return super().slice_prefill_prompts(prompts, target_tokens=target_tokens, offset_tokens=offset_tokens)
        try:
            tgt = max(64, int(target_tokens))
            off = max(0, int(offset_tokens))
            out: list[str] = []
            for p in prompts:
                ids = self._tokenized_doc_cache.get(p)
                if ids is None:
                    ids = tok.encode(p, add_special_tokens=False)
                    self._tokenized_doc_cache[p] = ids
                if not ids:
                    out.append(p)
                    continue
                if len(ids) >= off + tgt:
                    window = ids[off : off + tgt]
                else:
                    rep = ((off + tgt) // len(ids)) + 2
                    window = (ids * rep)[off : off + tgt]
                out.append(tok.decode(window, skip_special_tokens=True))
            return out
        except Exception:
            return super().slice_prefill_prompts(prompts, target_tokens=target_tokens, offset_tokens=offset_tokens)

    def _make_sampling_params(self, *, max_new_tokens: int, collect_logits: bool) -> Any:
        try:
            from vllm import SamplingParams

            return SamplingParams(
                temperature=0.0,
                max_tokens=max(1, int(max_new_tokens)),
                ignore_eos=True,
                logprobs=8 if collect_logits else None,
            )
        except Exception:
            return {
                "temperature": 0.0,
                "max_tokens": max(1, int(max_new_tokens)),
                "ignore_eos": True,
                "logprobs": 8 if collect_logits else None,
            }

    @staticmethod
    def _extract_step0_logits(outputs: list[Any]) -> list[dict[str, float]]:
        logits: list[dict[str, float]] = []
        for req_out in outputs or []:
            seqs = getattr(req_out, "outputs", None)
            if not seqs:
                continue
            lps = getattr(seqs[0], "logprobs", None)
            if not lps or not isinstance(lps[0], dict):
                continue
            step0: dict[str, float] = {}
            for tid, lp_obj in lps[0].items():
                val = getattr(lp_obj, "logprob", lp_obj)
                step0[str(int(tid))] = float(val)
            if step0:
                logits.append(step0)
        return logits

    def run_workload_sample(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int = 32,
        collect_logits: bool = False,
    ) -> dict[str, Any]:
        sp = self._make_sampling_params(max_new_tokens=max_new_tokens, collect_logits=collect_logits)
        self.reset_timing()
        t0 = time.monotonic()
        if collect_logits:
            outputs = []
            for p in prompts:
                out_one = self.llm.generate([p], sampling_params=sp, use_tqdm=False)
                outputs.extend(out_one if isinstance(out_one, list) else [out_one])
        else:
            outputs = self.llm.generate(prompts, sampling_params=sp, use_tqdm=False)
        wall_s = max(1e-6, time.monotonic() - t0)
        snap = self.timing_snapshot()
        buckets = (snap.get("timing") or {}).get("buckets") or {}
        decode_ms = [
            float(b.get("trimmed_mean_ms", b["mean_ms"]))
            for k, b in buckets.items()
            if k.startswith("decode/") and int(b.get("n", 0)) >= 2
        ]
        if decode_ms:
            median_step_ms = statistics.median(decode_ms)
            timing_source = "vllm_execute_model"
        else:
            median_step_ms = (wall_s / max(1, max_new_tokens)) * 1000.0
            timing_source = "wall_clock"
        return {
            "median_step_ms": median_step_ms,
            "timing_source": timing_source,
            "wall_s": round(wall_s, 4),
            "tokens_per_s": round((len(prompts) * max_new_tokens) / wall_s, 2),
            "gpu_buckets": buckets,
            "replay_buckets": {},
            "token_lock": "off",
            "forward_modes": {},
            "logits": self._extract_step0_logits(outputs) if collect_logits else [],
            "hidden_probes": [],
        }

    def profile_cupti(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int = 16,
        phase: str = "decode",
        batch_size: int | None = None,
    ) -> dict[str, Any]:
        phase = str(phase or "decode").lower()
        if batch_size is not None and int(batch_size) > 0 and prompts:
            seed = prompts[0]
            prof_prompts = [f"[prof-{i}] " + seed for i in range(int(batch_size))]
        else:
            prof_prompts = prompts[: min(8, len(prompts))]
        if phase == "prefill":
            self.flush_cache()
            capture_tokens = 1
        else:
            self.run_workload_sample(prof_prompts, max_new_tokens=4)
            capture_tokens = max(4, int(max_new_tokens))
        self._rpc({"action": "cupti_start"})
        try:
            self.run_workload_sample(prof_prompts, max_new_tokens=capture_tokens, collect_logits=False)
        finally:
            stop_res = self._rpc({"action": "cupti_stop"})
        prof = stop_res.get("profile") or {}
        prof["scored"] = False
        prof["phase"] = phase
        prof["batch_size"] = len(prof_prompts)
        return prof
