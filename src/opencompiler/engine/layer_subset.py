"""Model-agnostic layer-subset adapter for the Fast Tier persistent engine.

Supports any Transformer / MoE HuggingFace checkpoint (e.g. Qwen4-35B-A3B,
Qwen3, Llama, DeepSeek) by overriding `num_hidden_layers` and remapping
checkpoint weight keys `...layers.<old_idx>....` -> `...layers.<new_idx>....`
on load. Fast-tier scores are high-throughput screening signals only; final
promotion always requires Slow-tier full-model validation.
"""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Iterator

ENV_LAYER_SUBSET = "OPENCOMPILER_FAST_LAYER_SUBSET"

# Matches `model.layers.12.mlp...`, `language_model.model.layers.12...`, `transformer.h.12...`, `layers.12...`
_LAYER_RE = re.compile(r"^((?:[a-zA-Z0-9_]+\.)*(?:layers|h)\.)(\d+)(\..*)$")


def default_fast_layer_ids(
    num_layers: int,
    target_count: int = 12,
    *,
    block_size: int = 1,
    required_ids: Iterable[int] = (),
) -> list[int]:
    """Select representative original layers preserving endpoints, required IDs, and block periodicity."""
    if num_layers <= target_count:
        return list(range(num_layers))
    if target_count < 2:
        raise ValueError("target_count must be >= 2")

    if block_size > 1 and num_layers % block_size == 0 and target_count % block_size == 0:
        num_blocks = num_layers // block_size
        keep_blocks = target_count // block_size
        req_blocks = {int(i) // block_size for i in required_ids}
        chosen_blocks = {0, num_blocks - 1} | req_blocks
        if len(chosen_blocks) < keep_blocks:
            step = (num_blocks - 1) / max(1, keep_blocks - 1)
            for k in range(keep_blocks):
                if len(chosen_blocks) >= keep_blocks:
                    break
                chosen_blocks.add(round(k * step))
            for b in range(num_blocks):
                if len(chosen_blocks) >= keep_blocks:
                    break
                chosen_blocks.add(b)
        selected = []
        for b in sorted(chosen_blocks)[:keep_blocks]:
            selected.extend(range(b * block_size, (b + 1) * block_size))
        return selected

    step = (num_layers - 1) / (target_count - 1)
    selected_set = {round(i * step) for i in range(target_count)} | {0, num_layers - 1} | {int(i) for i in required_ids}
    return sorted(selected_set)


def build_subset_manifest(config: dict[str, Any], selected: list[int]) -> dict[str, Any]:
    text = config.get("text_config", config)
    layer_key = next((k for k in ("num_hidden_layers", "num_layers", "n_layer") if k in text), "num_hidden_layers")
    count = int(text[layer_key])
    if (
        not selected
        or any(type(i) is not int or not 0 <= i < count for i in selected)
        or selected != sorted(set(selected))
        or len(selected) >= count
    ):
        raise ValueError(
            f"selected must be a sorted, unique proper subset of 0..{count - 1}; got {selected}"
        )

    mapping = {old: new for new, old in enumerate(selected)}
    required_ple = list(text.get("ple_layer_ids") or [])
    missing_ple = [i for i in required_ple if i not in mapping]
    if missing_ple:
        raise ValueError(f"Subset omits required ple_layer_ids: {missing_ple}")

    def _remap_text_block(src: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {layer_key: len(selected)}
        if isinstance(src.get("layer_types"), list) and len(src["layer_types"]) == count:
            out["layer_types"] = [src["layer_types"][i] for i in selected]
        for list_field in ("mlp_only_layers", "ple_layer_ids"):
            if isinstance(src.get(list_field), list):
                out[list_field] = [mapping[i] for i in src[list_field] if i in mapping]
        return out

    if "text_config" in config and isinstance(config["text_config"], dict):
        tc = copy.deepcopy(config["text_config"])
        tc.update(_remap_text_block(tc))
        overrides: dict[str, Any] = {"text_config": tc}
    else:
        overrides = _remap_text_block(text)

    return {
        "schema": 1,
        "quality_scope": "fast-tier layer-subset screening; full-model slow-tier validation required",
        "model_type": config.get("model_type"),
        "original_num_layers": count,
        "original_layer_ids": list(selected),
        "overrides": overrides,
    }


def configure_fast_subset_env(model_path: str | Path, selected_layers: list[int]) -> dict[str, Any]:
    cfg = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
    manifest = build_subset_manifest(cfg, selected_layers)
    os.environ[ENV_LAYER_SUBSET] = json.dumps(manifest)
    return manifest


def remap_weight_stream(
    weights: Iterable[tuple[str, Any]],
    manifest: dict[str, Any],
) -> Iterator[tuple[str, Any]]:
    mapping = {int(old): new for new, old in enumerate(manifest["original_layer_ids"])}
    for name, tensor in weights:
        m = _LAYER_RE.match(name)
        if m:
            old_idx = int(m.group(2))
            if old_idx not in mapping:
                continue
            name = f"{m.group(1)}{mapping[old_idx]}{m.group(3)}"
        yield name, tensor


def register_sglang_layer_subset_hook(hook_registry: Any, hook_type: Any) -> bool:
    if ENV_LAYER_SUBSET not in os.environ:
        return False

    def _load_weights(original: Any, loader: Any, model_config: Any, model: Any) -> Iterator[tuple[str, Any]]:
        manifest = json.loads(os.environ[ENV_LAYER_SUBSET])
        yield from remap_weight_stream(original(loader, model_config, model), manifest)

    hook_registry.register(
        "sglang.srt.model_loader.loader.DefaultModelLoader._get_all_weights",
        _load_weights,
        hook_type.AROUND,
    )
    return True
