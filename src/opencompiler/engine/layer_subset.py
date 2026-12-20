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

# Matches `model.layers.12.mlp...`, `language_model.model.layers.12...`, `layers.12...`
_LAYER_RE = re.compile(r"^((?:[a-zA-Z0-9_]+\.)*layers\.)(\d+)(\..*)$")


def default_fast_layer_ids(num_layers: int, target_count: int = 12) -> list[int]:
    """Select evenly strided original layers preserving layer 0 and the final layer."""
    if num_layers <= target_count:
        return list(range(num_layers))
    if target_count < 2:
        raise ValueError("target_count must be >= 2")
    # Uniformly span [0, num_layers - 1] including both endpoints.
    step = (num_layers - 1) / (target_count - 1)
    selected = sorted({round(i * step) for i in range(target_count)})
    selected[0] = 0
    selected[-1] = num_layers - 1
    return selected


def build_subset_manifest(config: dict[str, Any], selected: list[int]) -> dict[str, Any]:
    text = config.get("text_config", config)
    count = int(text["num_hidden_layers"])
    if (
        not selected
        or any(type(i) is not int or not 0 <= i < count for i in selected)
        or selected != sorted(set(selected))
        or len(selected) >= count
    ):
        raise ValueError(
            f"selected must be a sorted, unique proper subset of 0..{count - 1}; got {selected}"
        )

    overrides: dict[str, Any] = {
        "num_hidden_layers": len(selected),
    }

    # Handle nested text_config (e.g. Qwen4MoeForConditionalGeneration) vs flat config.
    if "text_config" in config and isinstance(config["text_config"], dict):
        tc = copy.deepcopy(config["text_config"])
        tc["num_hidden_layers"] = len(selected)
        if isinstance(tc.get("layer_types"), list) and len(tc["layer_types"]) == count:
            tc["layer_types"] = [tc["layer_types"][i] for i in selected]
        if isinstance(tc.get("mlp_only_layers"), list):
            mapping = {old: new for new, old in enumerate(selected)}
            tc["mlp_only_layers"] = [mapping[i] for i in tc["mlp_only_layers"] if i in mapping]
        overrides = {"text_config": tc}
    else:
        if isinstance(text.get("layer_types"), list) and len(text["layer_types"]) == count:
            overrides["layer_types"] = [text["layer_types"][i] for i in selected]
        if isinstance(text.get("mlp_only_layers"), list):
            mapping = {old: new for new, old in enumerate(selected)}
            overrides["mlp_only_layers"] = [mapping[i] for i in text["mlp_only_layers"] if i in mapping]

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
