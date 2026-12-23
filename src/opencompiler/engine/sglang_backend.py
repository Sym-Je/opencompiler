"""Real SGLang persistent engine backend for single-GPU / multi-GPU Fast & Slow tiers.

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
        tp_size: int = 1,
        ep_size: int = 1,
        dp_size: int = 1,
        enable_dp_attention: bool = False,
        fast_num_layers: int = 12,
        mem_fraction_static: float = 0.80,
        bs_ladder: list[int] | None = None,
        cache_dir: Path | None = None,
        extra_engine_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.model_path = str(model_path)
        self.tier = tier
        self.tp_size = int(tp_size)
        self.ep_size = int(ep_size)
        self.dp_size = int(dp_size)
        self.enable_dp_attention = bool(enable_dp_attention)
        self.bs_ladder = list(bs_ladder or DEFAULT_COMPACT_BS_LADDER)
        self.subset_manifest: dict[str, Any] | None = None

        # Configure persistent compile caches for cross-submission binary reuse (TKCC §4.2)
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
            ("SGLANG_CACHE_DIR", "sglang"),
            ("DG_JIT_CACHE_DIR", "deepgemm"),
        ):
            p = cache_root / sub
            p.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault(env_key, str(p))

        # Ensure opencompiler plugin entry-point (`sglang.srt.plugins`) is whitelisted
        existing_plugins = os.environ.get("SGLANG_PLUGINS", "").strip()
        if "opencompiler" not in [x.strip() for x in existing_plugins.split(",") if x.strip()]:
            os.environ["SGLANG_PLUGINS"] = (
                f"{existing_plugins},opencompiler" if existing_plugins else "opencompiler"
            )

        engine_kwargs: dict[str, Any] = {
            "model_path": self.model_path,
            "tp_size": self.tp_size,
            "trust_remote_code": True,
            "mem_fraction_static": mem_fraction_static,
            "cuda_graph_bs_decode": self.bs_ladder,
            # Disable prefill CUDA graphs on persistent hot-reload tiers so prefill always
            # executes the live candidate forward and never collides with decode graph pool teardown.
            "disable_prefill_cuda_graph": True,
            "log_level": "info",
        }
        if self.ep_size > 1:
            engine_kwargs["ep_size"] = self.ep_size
        if self.enable_dp_attention:
            engine_kwargs["enable_dp_attention"] = True
            engine_kwargs["dp_size"] = self.dp_size if self.dp_size > 1 else self.tp_size
            # Synchronize batch arrivals across DP ranks via SGLang's SchedulerInputBlocker
            # (GLOBAL_UNBLOCK_BARRIER) so sequential tokenization never staggers DP0 vs DP1
            # into asymmetric `idle/0/0` bubbles on small-BS or long-context Prefill cohorts.
            os.environ.setdefault("SGLANG_ENABLE_COLOCATED_BATCH_GEN", "1")

        # Distinct internal ports so Fast (GPU 0..k-1) and Slow (GPU k..2k-1) can co-reside on one multi-GPU node
        engine_kwargs.setdefault("port", 30100 if tier == "fast" else 31100)

        if tier == "fast":
            cfg = json.loads((Path(self.model_path) / "config.json").read_text(encoding="utf-8"))
            tc = cfg.get("text_config", cfg)
            total_layers = int(tc.get("num_hidden_layers") or tc.get("num_layers") or tc.get("n_layer"))
            if fast_num_layers < total_layers:
                block_sz = int(tc.get("full_attention_interval", 1) or 1)
                req_ids: list[int] = []
                for k, v in tc.items():
                    if k.endswith("_layer_ids") and isinstance(v, list):
                        req_ids.extend(int(i) for i in v if isinstance(i, int))
                    elif k.endswith("_layer_id") and isinstance(v, int):
                        req_ids.append(int(v))
                selected = default_fast_layer_ids(
                    total_layers, target_count=fast_num_layers, block_size=block_sz, required_ids=req_ids
                )
                if len(selected) < total_layers:
                    self.subset_manifest = configure_fast_subset_env(self.model_path, selected)
                    engine_kwargs["json_model_override_args"] = json.dumps(self.subset_manifest["overrides"])

        if extra_engine_kwargs:
            engine_kwargs.update(extra_engine_kwargs)
            if "cuda_graph_bs_decode" in extra_engine_kwargs and extra_engine_kwargs["cuda_graph_bs_decode"]:
                self.bs_ladder = [int(x) for x in extra_engine_kwargs["cuda_graph_bs_decode"]]

        import sglang as sgl

        self.started_at = time.time()
        t0 = time.monotonic()
        self.engine = sgl.Engine(**engine_kwargs)
        self.startup_s = round(time.monotonic() - t0, 3)

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        import zmq
        from sglang.srt.managers.io_struct import RpcReqInput, RpcReqOutput, sock_recv, sock_send

        obj = RpcReqInput(method=RPC_METHOD, parameters={"payload": json.dumps(payload)})
        sock_send(self.engine.send_to_rpc, obj)
        recv_req = sock_recv(self.engine.send_to_rpc, flags=zmq.BLOCKY)
        if not isinstance(recv_req, RpcReqOutput):
            raise RuntimeError(f"Unexpected RPC response type: {type(recv_req)}")
        if isinstance(recv_req.message, str) and recv_req.message.strip().startswith("{"):
            res = json.loads(recv_req.message)
            exp_act = payload.get("action")
            got_act = res.get("action")
            if exp_act and got_act and got_act != exp_act:
                raise RuntimeError(f"RPC framing desync: expected action={exp_act!r}, got {got_act!r}")
            return res
        return {"ok": bool(recv_req.success), "message": recv_req.message}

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

    def set_token_lock(self, mode: str) -> dict[str, Any]:
        return self._rpc({"action": "set_token_lock", "mode": mode})

    def timing_snapshot(self) -> dict[str, Any]:
        return self._rpc({"action": "status"})

    def flush_cache(self) -> None:
        fn = getattr(self.engine, "flush_cache", None)
        if callable(fn):
            fn()

    def equalize_prefill_prompts(self, prompts: list[str], *, target_tokens: int = 4096) -> list[str]:
        """Truncate unique prompts to identical token count via the resident tokenizer so
        cold-cache Prefill arms have deterministic per-rank load under DP-Attention."""
        return self.slice_prefill_prompts(prompts, target_tokens=target_tokens, offset_tokens=0)

    def slice_prefill_prompts(
        self, prompts: list[str], *, target_tokens: int = 4096, offset_tokens: int = 0
    ) -> list[str]:
        """Slice unique prompts to an exact (possibly unaligned) token count from `offset_tokens`
        using cached tokenization for sub-millisecond multi-batch blind prefill generation."""
        tok = getattr(getattr(self.engine, "tokenizer_manager", None), "tokenizer", None)
        if tok is None or not prompts:
            return list(prompts)
        try:
            cache: dict[str, list[int]] = getattr(self, "_tokenized_doc_cache", {})
            if not hasattr(self, "_tokenized_doc_cache"):
                self._tokenized_doc_cache = cache
            tgt = max(64, int(target_tokens))
            off = max(0, int(offset_tokens))
            out: list[str] = []
            for p in prompts:
                ids = cache.get(p)
                if ids is None:
                    ids = tok.encode(p, add_special_tokens=False)
                    cache[p] = ids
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
            return list(prompts)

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
        capture_hidden = bool(collect_logits and self.tier == "fast")
        per_prompt_hidden: list[Any] = []
        t0 = time.monotonic()
        try:
            if collect_logits:
                # Evaluate each verification prompt deterministically at bs=1 to eliminate
                # dynamic batch-splitting Split-K non-determinism while still testing
                # exact cold-prefill and reused-prefix KV cache paths.
                outputs = []
                for p in prompts:
                    if capture_hidden:
                        try:
                            self._rpc({"action": "set_hidden_capture", "enabled": True, "clear": True})
                        except Exception:
                            capture_hidden = False
                    res_one = self.engine.generate(
                        [p],
                        sampling_params=sampling_params,
                        return_logprob=True,
                        top_logprobs_num=8,
                    )
                    if capture_hidden:
                        try:
                            snap_p = self.timing_snapshot()
                            hp = snap_p.get("hidden_probes") or []
                            if hp:
                                # Take ONLY the final chunk's last-token hidden state so chunked
                                # prefill always yields exact 1-to-1 prompt alignment (cases == len(prompts)).
                                per_prompt_hidden.append(hp[-1])
                        except Exception:
                            pass
                    if isinstance(res_one, list):
                        outputs.extend(res_one)
                    else:
                        outputs.append(res_one)
            else:
                outputs = self.engine.generate(
                    prompts,
                    sampling_params=sampling_params,
                    return_logprob=False,
                    top_logprobs_num=0,
                )
        finally:
            if capture_hidden:
                try:
                    self._rpc({"action": "set_hidden_capture", "enabled": False, "clear": False})
                except Exception:
                    pass
        wall_s = max(1e-6, time.monotonic() - t0)
        snap = self.timing_snapshot()
        timing = snap.get("timing") or {}
        buckets = timing.get("buckets") or {}
        replay_timing = snap.get("replay_timing") or {}
        replay_buckets = replay_timing.get("buckets") or {}
        slot_info = snap.get("slot") or {}
        hidden_probes = per_prompt_hidden if per_prompt_hidden else (snap.get("hidden_probes") or [])

        # Prefer pure-GPU CUDA Graph `.replay()` trimmed-mean timing (eliminates CPU metadata prep
        # and Python scheduler bubbles inside ModelRunner.forward!) when decode ran 100% on CUDA Graph.
        decode_modes = (slot_info.get("forward_modes") or {}).get("decode") or {}
        replay_ms = [
            float(b.get("trimmed_mean_ms", b["mean_ms"]))
            for k, b in replay_buckets.items()
            if k.startswith("decode_graph/") and int(b.get("n", 0)) >= 2
        ]
        decode_ms = [
            float(b.get("trimmed_mean_ms", b["mean_ms"]))
            for k, b in buckets.items()
            if k.startswith("decode/") and int(b.get("n", 0)) >= 2
        ]
        timing_source = "wall_clock"
        if replay_ms and int(decode_modes.get("eager", 0)) == 0:
            median_step_ms = statistics.median(replay_ms)
            timing_source = "pure_cuda_graph_replay"
        elif decode_ms:
            median_step_ms = statistics.median(decode_ms)
            timing_source = "model_runner_forward"
        else:
            median_step_ms = (wall_s / max(1, max_new_tokens)) * 1000.0

        # Collect teacher-forced step-0 token_id-aligned top-logprob maps (immune to
        # autoregressive tie-break divergence while strictly verifying next-token logits).
        logits: list[Any] = []
        if collect_logits and isinstance(outputs, list):
            for row in outputs:
                meta = row.get("meta_info") or {}
                top_lp = meta.get("output_top_logprobs") or []
                step0_map: dict[str, float] = {}
                if top_lp and isinstance(top_lp[0], list):
                    for item in top_lp[0]:
                        if isinstance(item, (list, tuple)) and len(item) >= 2:
                            step0_map[str(int(item[1]))] = float(item[0])
                if step0_map:
                    logits.append(step0_map)

        return {
            "median_step_ms": median_step_ms,
            "timing_source": timing_source,
            "wall_s": round(wall_s, 4),
            "tokens_per_s": round((len(prompts) * max_new_tokens) / wall_s, 2),
            "gpu_buckets": buckets,
            "replay_buckets": replay_buckets,
            "token_lock": snap.get("token_lock"),
            "forward_modes": slot_info.get("forward_modes"),
            "logits": logits,
            "hidden_probes": hidden_probes,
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
            bs = int(batch_size)
            seed = prompts[0]
            prof_prompts = [f"[prof-{i}] " + seed for i in range(bs)]
        else:
            prof_prompts = prompts[: min(8, len(prompts))]

        if phase == "prefill":
            # Cold cache + 1 output token isolates pure Prefill (`extend`) critical-path kernels
            self.flush_cache()
            capture_tokens = 1
        else:
            # Warm prefix cache first so CUPTI profiles steady-state Decode critical-path kernels
            self.run_workload_sample(prof_prompts, max_new_tokens=4)
            capture_tokens = max(4, int(max_new_tokens))

        start_res = self._rpc({"action": "start_cupti"})
        if not start_res.get("ok"):
            raise RuntimeError(f"start_cupti failed: {start_res}")
        try:
            self.run_workload_sample(prof_prompts, max_new_tokens=capture_tokens)
        finally:
            stop_res = self._rpc({"action": "stop_cupti"})
        if not stop_res.get("ok"):
            raise RuntimeError(f"stop_cupti failed: {stop_res}")
        prof = dict(stop_res["profile"])
        prof["phase"] = phase
        prof["batch_size"] = len(prof_prompts)
        return prof

    def collect_multistep_decode_probe(
        self, prompts: list[str], *, steps: int = 8
    ) -> list[dict[str, Any]]:
        """Run full-batch greedy multi-step decode inside the live Decode CUDA Graph."""
        sampling_params: dict[str, Any] = {
            "temperature": 0.0,
            "max_new_tokens": int(steps),
            "ignore_eos": True,
        }
        outputs = self.engine.generate(
            prompts,
            sampling_params=sampling_params,
            return_logprob=True,
            top_logprobs_num=5,
        )
        probe_rows: list[dict[str, Any]] = []
        if isinstance(outputs, list):
            for row in outputs:
                meta = row.get("meta_info") or {}
                out_ids = list(row.get("output_ids") or [])[:steps]
                top_lp = meta.get("output_top_logprobs") or []
                step_maps: list[dict[str, float]] = []
                for step_top in top_lp[:steps]:
                    m: dict[str, float] = {}
                    if isinstance(step_top, list):
                        for item in step_top:
                            if isinstance(item, (list, tuple)) and len(item) >= 2:
                                m[str(int(item[1]))] = float(item[0])
                    step_maps.append(m)
                probe_rows.append({"output_ids": [int(x) for x in out_ids], "step_top_logprobs": step_maps})
        return probe_rows

    def bench_kernel(self, script_source: str, *, gpu_lock_path: Path | None = None) -> dict[str, Any]:
        """Run an isolated cold-L2 ABBA kernel micro-benchmark in a crash-isolated GPU child process.

        Isolating `bench_kernel` in its own CUDA context guarantees that an experimental
        CUDA/PTX/DSMEM `cudaErrorIllegalAddress` or segfault NEVER poisons or restarts
        the resident SGLang Fast Tier engine, while `gpu_lock_path` decouples lock-free
        parallel CPU `nvcc` compilation from the ~2s exclusive GPU timing window.
        """
        from .kernel_bench import run_isolated_kernel_bench_subprocess

        return run_isolated_kernel_bench_subprocess(
            script_source,
            timeout_s=240.0,
            gpu_lock_path=gpu_lock_path,
        )
