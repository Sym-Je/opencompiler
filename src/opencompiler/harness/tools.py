"""Minimal, high-throughput MCP toolset for Antigravity + Gemini Neon workers.

Follows TKCC Bitter Lesson (§4.4):
- Zero expert knowledge base, zero prescribed strategy DAG, zero heavy CLI logging.
- L0 CPU preflight & content-hash deduplication prevent wasting B300 GPU time.
- Exposes live queue depth & median job time for both fast and slow tiers so
  parallel agents self-load-balance and pipeline submissions asynchronously.
"""

from __future__ import annotations

import fcntl
import json
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from ..engine.artifacts import atomic_json, checked_id, publish_bundle, read_bundle
from ..engine.queue_transport import DualChannelClient, TierRegistry
from .board import SharedBoard


def _inside(root: Path, rel: str) -> Path:
    p = (root / rel).resolve()
    p.relative_to(root.resolve())
    if p == root.resolve():
        raise ValueError("Path must be a child inside workspace")
    return p


class CompilerTools:
    def __init__(self, run_dir: Path, runtime_dir: Path, workspace: Path, worker: str, config: dict[str, Any]) -> None:
        self.run_dir = run_dir.resolve()
        self.runtime_dir = runtime_dir.resolve()
        self.workspace = workspace.resolve()
        self.worker = checked_id(worker)
        self.config = dict(config)
        self.published_dir = self.run_dir / "published"
        self.measurements_dir = self.run_dir / "measurements"
        self.dedup_index_path = self.run_dir / "content_dedup.json"
        for d in (self.run_dir, self.published_dir, self.measurements_dir, self.workspace):
            d.mkdir(parents=True, exist_ok=True)
        self.board = SharedBoard(self.run_dir / "board.jsonl")
        self.registry = TierRegistry(self.runtime_dir)
        self.clients = {
            tier: DualChannelClient(self.runtime_dir, tier)
            for tier in self.config.get("tiers", ("fast", "slow"))
        }

    def _read_dedup(self) -> dict[str, Any]:
        if not self.dedup_index_path.is_file():
            return {}
        return json.loads(self.dedup_index_path.read_text(encoding="utf-8"))

    def _update_dedup(self, content_sha256: str, entry: dict[str, Any]) -> None:
        lock_path = self.dedup_index_path.with_suffix(".lock")
        with lock_path.open("a+") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            data = self._read_dedup()
            data.setdefault(content_sha256, entry)
            atomic_json(self.dedup_index_path, data)

    def _champions_summary(self) -> dict[str, Any]:
        champions: dict[str, Any] = {}
        for tier in self.clients:
            best_speedup = 1.0
            best_cid = "baseline"
            best_job = None
            tdir = self.measurements_dir / tier
            if tdir.is_dir():
                for p in tdir.glob("*.json"):
                    row = json.loads(p.read_text(encoding="utf-8"))
                    res = row.get("result") or {}
                    sp = res.get("speedup")
                    if row.get("ok") and res.get("valid") and isinstance(sp, (int, float)) and sp > best_speedup:
                        best_speedup = float(sp)
                        best_cid = res.get("candidate_id", "unknown")
                        best_job = row.get("job_id")
            champions[tier] = {
                "best_speedup": round(best_speedup, 4),
                "candidate_id": best_cid,
                "job_id": best_job,
            }
        return champions

    def call(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        args = args or {}

        if name == "protocol_status":
            return {
                "worker": self.worker,
                "target": self.config.get("target"),
                "hardware": self.config.get("hardware", "4xB300 (2 Fast + 2 Slow)"),
                "tiers": {t: c.tier_status() for t, c in self.clients.items()},
                "champions": self._champions_summary(),
                "sglang_source_root": self.config.get("sglang_source_root"),
            }

        if name == "board_post":
            return self.board.post(self.worker, args["message"], candidate_id=args.get("candidate_id"))

        if name == "board_read":
            return self.board.read(limit=args.get("limit", 20), before_id=args.get("before_id"))

        if name == "publish_candidate":
            src = _inside(self.workspace, args["directory"])
            cid = f"c-{uuid.uuid4().hex[:12]}"
            info = publish_bundle(
                src,
                self.published_dir,
                cid,
                extra_meta={
                    "worker": self.worker,
                    "published_at": round(time.time(), 3),
                    "parents": args.get("parent_candidate_ids", []),
                },
            )
            c_sha = info["content_sha256"]
            existing = self._read_dedup().get(c_sha)
            if existing is not None:
                info["duplicate_of"] = existing["candidate_id"]
            else:
                self._update_dedup(c_sha, {"candidate_id": cid, "worker": self.worker})
            return info

        if name == "checkout_candidate":
            cid = checked_id(args["candidate_id"])
            src = self.published_dir / cid
            manifest, payload = read_bundle(src)
            dest = _inside(self.workspace, args["target_directory"])
            if dest.exists():
                raise ValueError(f"Target directory already exists: {dest}")
            dest.mkdir(parents=True, exist_ok=False)
            for rel, data in payload.items():
                p = dest / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
            return {"candidate_id": cid, "checked_out_to": str(dest), "files": sorted(manifest["files"])}

        if name == "submit_candidate":
            tier = args.get("tier", "fast")
            if tier not in self.clients:
                raise ValueError(f"Unknown tier {tier!r}; available: {sorted(self.clients)}")
            cid = checked_id(args["candidate_id"])
            bundle_dir = self.published_dir / cid
            manifest, _ = read_bundle(bundle_dir)
            from ..engine.artifacts import manifest_digest

            payload = {
                "action": "evaluate_candidate",
                "candidate_id": cid,
                "bundle_dir": str(bundle_dir),
                "manifest_digest": manifest_digest(manifest),
                "worker": self.worker,
            }
            res = self.clients[tier].submit(payload)
            res["tier"] = tier
            res["candidate_id"] = cid
            return res

        if name == "profile_candidate":
            tier = args.get("tier", "fast")
            if tier not in self.clients:
                raise ValueError(f"Unknown tier {tier!r}")
            payload: dict[str, Any] = {"action": "profile_cupti", "worker": self.worker}
            if args.get("candidate_id"):
                cid = checked_id(args["candidate_id"])
                bundle_dir = self.published_dir / cid
                manifest, _ = read_bundle(bundle_dir)
                from ..engine.artifacts import manifest_digest

                payload.update(
                    candidate_id=cid,
                    bundle_dir=str(bundle_dir),
                    manifest_digest=manifest_digest(manifest),
                )
            res = self.clients[tier].submit(payload)
            res["tier"] = tier
            res["scored"] = False
            return res

        if name == "experiment_result":
            tier = args.get("tier", "fast")
            if tier not in self.clients:
                raise ValueError(f"Unknown tier {tier!r}")
            jid = checked_id(args["job_id"])
            raw = self.clients[tier].get_result(jid)
            if raw.get("kind") in ("finished", "failed"):
                tdir = self.measurements_dir / tier
                tdir.mkdir(parents=True, exist_ok=True)
                rpath = tdir / f"{jid}.json"
                if not rpath.exists():
                    atomic_json(rpath, raw)
            return raw

        raise ValueError(f"Unknown MCP tool: {name!r}")


def tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "protocol_status",
            "description": "Inspect target model, live Fast/Slow tier queue depths, median job times, and current champion speedups.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "publish_candidate",
            "description": "Validate (L0 syntax/AST/CUDA-graph preflight), deduplicate, and freeze a candidate directory containing forward.py.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "directory": {"type": "string", "description": "Relative directory inside your workspace containing forward.py"},
                    "parent_candidate_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["directory"],
            },
        },
        {
            "name": "checkout_candidate",
            "description": "Copy a hash-verified peer candidate into a new workspace directory to inspect or ensemble.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "string"},
                    "target_directory": {"type": "string"},
                },
                "required": ["candidate_id", "target_directory"],
            },
        },
        {
            "name": "submit_candidate",
            "description": "Asynchronously submit a published candidate to 'fast' (truncated layers, ~15s) or 'slow' (full model, high-fidelity) persistent engine.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "string"},
                    "tier": {"type": "string", "enum": ["fast", "slow"]},
                },
                "required": ["candidate_id", "tier"],
            },
        },
        {
            "name": "profile_candidate",
            "description": "Run an unscored CUPTI kernel breakdown on real inputs (omit candidate_id to profile stock baseline).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "string"},
                    "tier": {"type": "string", "enum": ["fast", "slow"]},
                },
            },
        },
        {
            "name": "experiment_result",
            "description": "Poll or fetch the durable measurement receipt for a submitted job_id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "string"},
                    "tier": {"type": "string", "enum": ["fast", "slow"]},
                },
                "required": ["job_id", "tier"],
            },
        },
        {
            "name": "board_post",
            "description": "Broadcast a concise finding, speedup, or dead-end to sibling parallel agents.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "message": {"type": "string"},
                    "candidate_id": {"type": "string"},
                },
                "required": ["message"],
            },
        },
        {
            "name": "board_read",
            "description": "Read recent findings from sibling parallel agents to avoid redundant work and combine wins.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer"},
                    "before_id": {"type": "string"},
                },
            },
        },
    ]
