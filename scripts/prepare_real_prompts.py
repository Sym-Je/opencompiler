#!/usr/bin/env python3
"""Build a deterministic real-traffic prompt cohort from MaaS replay traces.

Extracts a balanced multi-tier prompt cohort (preserving shared-prefix hits and
realistic token distributions) into a local runtime file (gitignored, never
committed) for high-fidelity Fast/Slow persistent engine evaluation.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any


def extract_messages_text(req_obj: dict[str, Any], max_chars: int = 24000) -> str:
    msgs = req_obj.get("messages") or []
    parts: list[str] = []
    for m in msgs:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            text_chunks = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
            content = "\n".join(text_chunks)
        if isinstance(content, str) and content:
            parts.append(f"[{role}]\n{content}")
    joined = "\n\n".join(parts)
    if len(joined) > max_chars:
        # Keep system prefix + tail user turn so prefix sharing & recent query stay realistic
        head = max_chars // 2
        tail = max_chars - head
        joined = joined[:head] + "\n...\n" + joined[-tail:]
    return joined


def build_cohort(dataset_dir: Path, out_path: Path, count: int = 8, max_chars: int = 24000) -> dict[str, Any]:
    index_path = dataset_dir / "index.jsonl"
    rows = [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Filter text-only ok requests and pick a mix of cold + high-prefix-hit samples
    candidates = [r for r in rows if r.get("fetch_status") == "ok" and not r.get("has_media")]
    by_hash: dict[str, list[dict[str, Any]]] = {}
    for r in candidates:
        by_hash.setdefault(r.get("first_64_hash", ""), []).append(r)

    chosen: list[dict[str, Any]] = []
    # Pick paired shared-prefix groups first to preserve real KV cache hit behavior
    multi_groups = sorted((g for g in by_hash.values() if len(g) >= 2), key=len, reverse=True)
    for grp in multi_groups:
        for item in grp[:2]:
            if len(chosen) < count:
                chosen.append(item)
        if len(chosen) >= count:
            break
    for r in candidates:
        if len(chosen) >= count:
            break
        if r not in chosen:
            chosen.append(r)

    prompts: list[str] = []
    meta: list[dict[str, Any]] = []
    for r in chosen:
        gz_path = dataset_dir / r["payload_path"]
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
            req_obj = json.load(f)
        text = extract_messages_text(req_obj, max_chars=max_chars)
        prompts.append(text)
        meta.append(
            {
                "request_id": r["request_id"],
                "orig_prompt_tokens": r.get("prompt_tokens"),
                "theo_hit_ratio": r.get("theo_hit_ratio"),
                "prompt_tier": r.get("prompt_tier"),
                "chars": len(text),
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(prompts, ensure_ascii=False), encoding="utf-8")
    summary = {"dataset": str(dataset_dir), "count": len(prompts), "items": meta}
    out_path.with_suffix(".meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dataset",
        type=Path,
        default=Path("/gpfs/shared_data/maas/replay-datasets/k31-20261216-1100-1130"),
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("/gpfs/users/jixinpeng/opencompiler/runtime/real_cohort_prompts.json"),
    )
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--max-chars", type=int, default=24000)
    a = p.parse_args()
    summary = build_cohort(a.dataset, a.out, count=a.count, max_chars=a.max_chars)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
