#!/usr/bin/env python3
"""Create a zero-copy symlink overlay of Qwen4-35B-A3B mapped to SGLang's Qwen4ExpConfig.

SGLang `sglang-k31` (commit 4e07ca94) implements the exact Qwen4-35B-A3B
architecture (3:1 GDN+QSA, 256-expert MoE, layer-2 PLE table, 4-branch mHC, MTP)
under the pre-rename identifiers `qwen4_exp` / `Qwen4ExpForConditionalGeneration`.
This script symlinks all checkpoint shards & tokenizers (0 bytes copied) and
writes an adapted `config.json` so SGLang loads it natively with zero edits.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path


def build_sglang_qwen4_overlay(src_dir: Path, dst_dir: Path) -> Path:
    src_dir = src_dir.resolve()
    dst_dir = dst_dir.resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)

    for item in src_dir.iterdir():
        if item.name == "config.json":
            continue
        link = dst_dir / item.name
        if link.is_symlink() or link.exists():
            if link.is_symlink() and link.resolve() == item.resolve():
                continue
            link.unlink()
        os.symlink(item, link)

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    adapted = copy.deepcopy(cfg)
    adapted["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    adapted["model_type"] = "qwen4_exp"
    if isinstance(adapted.get("text_config"), dict):
        adapted["text_config"]["model_type"] = "qwen4_exp_text"
    if isinstance(adapted.get("vision_config"), dict):
        adapted["vision_config"]["model_type"] = "qwen4_exp"

    (dst_dir / "config.json").write_text(json.dumps(adapted, indent=2) + "\n", encoding="utf-8")
    return dst_dir


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=Path("/gpfs/share_weaver-data/models/Qwen/Qwen4-35B-A3B"))
    p.add_argument(
        "--dst",
        type=Path,
        default=Path("/gpfs/users/jixinpeng/opencompiler/runtime/models/Qwen4-35B-A3B-sglang"),
    )
    a = p.parse_args()
    out = build_sglang_qwen4_overlay(a.src, a.dst)
    print(f"Prepared zero-copy SGLang Qwen4 overlay at {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
