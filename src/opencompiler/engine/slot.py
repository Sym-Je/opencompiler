"""Model-agnostic resident candidate slot and weight/KV pointer contract."""

from __future__ import annotations

import gc
import json
import sys
import types
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .artifacts import manifest_digest, read_bundle
from .jit_cas import compile_cuda_cas, compile_cuda_raw_cas
from .patches import CandidatePatches
from .scratch_arena import StaticScratchArena


class MemoryContract:
    """Verifies weights and KV pool tensors keep identical GPU addresses across reloads."""

    def __init__(self, model: Any, runner: Any | None = None) -> None:
        self.model = model
        self.runner = runner
        self.weights_fp = self._weight_fingerprint()
        self.kv_fp = self._kv_pool_fingerprint()

    def _weight_fingerprint(self) -> tuple[tuple[str, int, tuple[int, ...], str, int], ...]:
        out = []
        for name, param in self.model.named_parameters():
            out.append(
                (
                    name,
                    int(param.data_ptr()),
                    tuple(int(x) for x in param.shape),
                    str(param.dtype),
                    int(getattr(param, "_version", 0)),
                )
            )
        return tuple(out)

    _STABLE_KV_ATTRS = (
        "k_buffer",
        "v_buffer",
        "kv_buffer",
        "k_cache",
        "v_cache",
        "req_to_token",
        "conv_state",
        "ssm_state",
        "_raw",
    )

    def _kv_pool_fingerprint(self) -> tuple[tuple[str, int, tuple[int, ...]], ...]:
        if self.runner is None:
            return ()
        out: list[tuple[str, int, tuple[int, ...]]] = []
        for attr in ("token_to_kv_pool", "req_to_token_pool"):
            pool = getattr(self.runner, attr, None)
            if pool is None:
                continue
            for key in self._STABLE_KV_ATTRS:
                val = getattr(pool, key, None)
                if val is None:
                    continue
                if hasattr(val, "data_ptr") and hasattr(val, "shape"):
                    out.append((f"{attr}.{key}", int(val.data_ptr()), tuple(int(x) for x in val.shape)))
                elif isinstance(val, (list, tuple)):
                    for idx, item in enumerate(val):
                        if hasattr(item, "data_ptr") and hasattr(item, "shape"):
                            out.append(
                                (f"{attr}.{key}[{idx}]", int(item.data_ptr()), tuple(int(x) for x in item.shape))
                            )
            # Also inspect nested mamba/hybrid pools if present on token_to_kv_pool
            for sub_attr in ("full_kv_pool", "mamba_pool", "linear_pool"):
                sub = getattr(pool, sub_attr, None)
                if sub is None:
                    continue
                for key in self._STABLE_KV_ATTRS:
                    val = getattr(sub, key, None)
                    if val is None:
                        continue
                    if hasattr(val, "data_ptr") and hasattr(val, "shape"):
                        out.append(
                            (f"{attr}.{sub_attr}.{key}", int(val.data_ptr()), tuple(int(x) for x in val.shape))
                        )
                    elif isinstance(val, (list, tuple)):
                        for idx, item in enumerate(val):
                            if hasattr(item, "data_ptr") and hasattr(item, "shape"):
                                out.append(
                                    (
                                        f"{attr}.{sub_attr}.{key}[{idx}]",
                                        int(item.data_ptr()),
                                        tuple(int(x) for x in item.shape),
                                    )
                                )
        return tuple(sorted(set(out)))

    def verify(self) -> dict[str, Any]:
        cur_w = self._weight_fingerprint()
        cur_kv = self._kv_pool_fingerprint()
        weights_ok = cur_w == self.weights_fp
        kv_ok = cur_kv == self.kv_fp
        if not weights_ok:
            old_map = {x[0]: x[1:] for x in self.weights_fp}
            new_map = {x[0]: x[1:] for x in cur_w}
            changed = [k for k in sorted(set(old_map) | set(new_map)) if old_map.get(k) != new_map.get(k)][:8]
            raise RuntimeError(
                f"WEIGHT_IDENTITY_CHANGED: resident weights mutated ({changed}); retire engine"
            )
        if not kv_ok:
            old_map = {x[0]: x[1:] for x in self.kv_fp}
            new_map = {x[0]: x[1:] for x in cur_kv}
            changed = [k for k in sorted(set(old_map) | set(new_map)) if old_map.get(k) != new_map.get(k)][:8]
            raise RuntimeError(
                f"KV_POOL_IDENTITY_CHANGED: KV pool pointers mutated ({changed}); retire engine"
            )
        return {
            "weights_ok": weights_ok,
            "kv_pool_ok": kv_ok,
            "param_count": len(cur_w),
            "kv_tensor_count": len(cur_kv),
        }


class CandidateSlot:
    """Owns transactional prepare/commit/restore lifecycle for one rank's resident model."""

    def __init__(self, runner: Any, rank: int = 0) -> None:
        self.runner = runner
        self.model = runner.model
        self.baseline = self.model.forward
        self.rank = rank
        self.instance_id = uuid.uuid4().hex[:16]
        self.module_name: str | None = None
        self.handle: Any = None
        self.candidate_id = "baseline"
        self.candidate_digest = "baseline"
        self.epoch = 0
        self.graph_epoch = 0
        self.forward_count = 0
        self.graph_replay_count = 0
        self.forward_modes: dict[str, dict[str, int]] = {}
        self.patches = CandidatePatches()
        self.scratch_arena = StaticScratchArena(device=getattr(runner, "device", None))
        self.contract = MemoryContract(self.model, self.runner)

    def prepare(self, bundle_dir: Path, expected_digest: str | None = None) -> dict[str, Any]:
        if self.handle is not None:
            raise RuntimeError("Restore or discard active candidate before preparing another")
        manifest, payload = read_bundle(bundle_dir)
        actual_digest = manifest_digest(manifest)
        if expected_digest is not None and actual_digest != expected_digest:
            raise ValueError(f"Manifest digest mismatch: {actual_digest} != {expected_digest}")

        mod_name = f"_opencompiler_cand_{self.instance_id}_{self.epoch + 1}"
        module = types.ModuleType(mod_name)
        entry_path = str(bundle_dir / manifest["entrypoint"])
        module.__file__ = entry_path
        # Allow relative imports of sibling .py helper files inside the candidate bundle
        bundle_str = str(bundle_dir.resolve())
        added_sys_path = bundle_str not in sys.path
        if added_sys_path:
            sys.path.insert(0, bundle_str)
        sys.modules[mod_name] = module
        self.module_name = mod_name
        try:
            exec(compile(payload[manifest["entrypoint"]], entry_path, "exec"), module.__dict__)
            build_fn = getattr(module, "build", None)
            if not callable(build_fn):
                raise TypeError("Candidate entrypoint must define callable `build(context)`")
            ctx = SimpleNamespace(
                model=self.model,
                model_runner=self.runner,
                baseline_forward=self.baseline,
                rank=self.rank,
                replace_at_commit=self.patches.add,
                replace_dict_item=self.patches.add_dict_item,
                scratch_arena=self.scratch_arena,
                compile_cuda=compile_cuda_cas,
                compile_cuda_raw=compile_cuda_raw_cas,
                bundle_dir=bundle_dir,
            )
            handle = build_fn(ctx)
            if not callable(getattr(handle, "forward", None)):
                raise TypeError("build(context) must return an object with callable `forward(*args, **kwargs)`")
            self.handle = handle
            self.contract.verify()
            return {
                "candidate_id": manifest["id"],
                "manifest_digest": actual_digest,
                "patch_count": len(self.patches.intents),
            }
        except BaseException:
            self.discard_prepared()
            raise
        finally:
            if added_sys_path and bundle_str in sys.path:
                sys.path.remove(bundle_str)

    def commit(self, candidate_id: str, cand_digest: str = "") -> None:
        if self.handle is None:
            raise RuntimeError("No prepared candidate to commit")
        self.patches.commit()
        self.model.forward = self.handle.forward
        self.candidate_id = candidate_id
        self.candidate_digest = cand_digest or candidate_id
        self.epoch += 1

    def bind_baseline(self) -> None:
        self.patches.restore()
        self.scratch_arena.reset_cursor()
        self.model.forward = self.baseline
        self.candidate_id = "baseline"
        self.candidate_digest = "baseline"
        self.epoch += 1

    def discard_prepared(self) -> None:
        handle, self.handle = self.handle, None
        try:
            if handle is not None and callable(getattr(handle, "close", None)):
                handle.close()
        finally:
            if self.module_name:
                sys.modules.pop(self.module_name, None)
                self.module_name = None
            gc.collect()
            self.patches.clear()

    def snapshot(self) -> dict[str, Any]:
        diag = {}
        if self.handle is not None and callable(getattr(self.handle, "diagnostics", None)):
            diag = self.handle.diagnostics()
        mem = self.contract.verify()
        return {
            "instance_id": self.instance_id,
            "rank": self.rank,
            "candidate_id": self.candidate_id,
            "candidate_digest": self.candidate_digest,
            "epoch": self.epoch,
            "graph_epoch": self.graph_epoch,
            "forward_count": self.forward_count,
            "graph_replay_count": self.graph_replay_count,
            "forward_modes": {k: dict(v) for k, v in self.forward_modes.items()},
            "memory_contract": mem,
            "diagnostics": diag,
        }
