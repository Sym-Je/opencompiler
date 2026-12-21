"""Minimal, high-throughput toolset for Antigravity + Gemini Neon workers.

Follows TKCC Bitter Lesson (§4.4):
- Zero expert knowledge base, zero prescribed strategy DAG, zero heavy CLI logging.
- L0 CPU preflight & content-hash deduplication prevent wasting GPU time.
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
from ..engine.cupti_critical_path import diff_critical_path_profiles
from ..engine.queue_transport import TierClient, TierRegistry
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
            tier: TierClient(self.runtime_dir, tier)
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

    def _candidate_one_liner(self, cid: str) -> str:
        fp = self.published_dir / cid / "forward.py"
        if not fp.is_file():
            return ""
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")[:600]
            for line in text.splitlines():
                s = line.strip().strip('"\'').strip()
                if s and not s.startswith("#") and not s.startswith("from ") and not s.startswith("import "):
                    return s[:120]
        except Exception:
            pass
        return ""

    def _champions_summary(self) -> dict[str, Any]:
        champions: dict[str, Any] = {}
        for tier in self.clients:
            best_speedup = 1.0
            best_cid = "baseline"
            best_job = None
            tdir = self.measurements_dir / tier
            if tdir.is_dir():
                for p in tdir.glob("*.json"):
                    try:
                        row = json.loads(p.read_text(encoding="utf-8"))
                    except Exception:
                        continue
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

    def _leaderboard_and_rejections(self, top_k: int = 5) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
        boards: dict[str, list[dict[str, Any]]] = {}
        slow_rejects: list[tuple[float, dict[str, Any]]] = []
        for tier in self.clients:
            best_by_cid: dict[str, dict[str, Any]] = {}
            tdir = self.measurements_dir / tier
            if tdir.is_dir():
                for p in tdir.glob("*.json"):
                    try:
                        row = json.loads(p.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    res = row.get("result") or {}
                    if res.get("action") != "evaluate_candidate":
                        continue
                    cid = str(res.get("candidate_id") or "")
                    sp = res.get("speedup")
                    aba = res.get("paired_aba") or {}
                    if row.get("ok") and res.get("valid") and isinstance(sp, (int, float)):
                        prev = best_by_cid.get(cid)
                        if prev is None or float(sp) > prev["speedup"]:
                            pf = res.get("prefill") or {}
                            mbs = res.get("multi_bs") or {}
                            entry: dict[str, Any] = {
                                "candidate_id": cid,
                                "speedup": round(float(sp), 4),
                                "baseline_ms": round(float(aba.get("baseline_median_ms", 0.0)), 4),
                                "candidate_ms": round(float(aba.get("candidate_median_ms", 0.0)), 4),
                                "summary": self._candidate_one_liner(cid),
                            }
                            if isinstance(pf.get("speedup"), (int, float)):
                                entry["prefill_speedup"] = round(float(pf["speedup"]), 4)
                            if mbs.get("speedups"):
                                entry["multi_bs"] = mbs["speedups"]
                                entry["multi_bs_geomean"] = mbs.get("geomean")
                            best_by_cid[cid] = entry
                    elif tier == "slow":
                        kv = res.get("kv_verification") or {}
                        pf = res.get("prefill") or {}
                        reason = str(res.get("error") or "")
                        if not reason:
                            if kv.get("passed") is False:
                                c_cos = (kv.get("cold_check") or {}).get("min_cosine")
                                k_cos = (kv.get("cached_prefix_check") or {}).get("min_cosine")
                                reason = f"KV_FAIL(cold_cos={c_cos}, cached_cos={k_cos})"
                            elif pf.get("passed") is False:
                                reason = f"PREFILL_REGRESSION(prefill_sp={pf.get('speedup')}x < 0.95x)"
                            elif aba.get("valid") is False:
                                reason = f"ABA_NOISE(cv={aba.get('max_cv_pct')}, drift={aba.get('drift_pct')})"
                        slow_rejects.append(
                            (
                                float(row.get("ended_at") or p.stat().st_mtime),
                                {
                                    "candidate_id": cid,
                                    "raw_speedup": round(float(aba["speedup"]), 4) if aba.get("speedup") else None,
                                    "reason": reason[:140],
                                },
                            )
                        )
            boards[tier] = sorted(best_by_cid.values(), key=lambda x: x["speedup"], reverse=True)[:top_k]
        slow_rejects.sort(key=lambda x: x[0], reverse=True)
        return boards, [x[1] for x in slow_rejects[:5]]

    def call(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        args = args or {}

        if name == "protocol_status":
            leaderboard, slow_rejects = self._leaderboard_and_rejections(top_k=5)
            return {
                "worker": self.worker,
                "target": self.config.get("target"),
                "hardware": self.config.get("hardware", "single-GPU (Fast + Slow tiers)"),
                "objective": self.config.get("objective") or {"mode": "decode"},
                "tiers": {t: c.tier_status() for t, c in self.clients.items()},
                "champions": self._champions_summary(),
                "leaderboard": leaderboard,
                "recent_slow_rejections": slow_rejects,
                "pinned_board_notes": self.board.pinned(limit=8),
                "sglang_source_root": self.config.get("sglang_source_root"),
            }

        if name == "board_post":
            return self.board.post(
                self.worker,
                args["message"],
                candidate_id=args.get("candidate_id"),
                pin=bool(args.get("pin", False)),
            )

        if name == "board_read":
            return self.board.read(
                limit=args.get("limit", 20),
                before_id=args.get("before_id"),
                query=args.get("query"),
            )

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
            default_tier = "fast" if "fast" in self.clients else next(iter(self.clients))
            tier = args.get("tier", default_tier)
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
            default_tier = "fast" if "fast" in self.clients else next(iter(self.clients))
            tier = args.get("tier", default_tier)
            if tier not in self.clients:
                raise ValueError(f"Unknown tier {tier!r}")
            phase = str(args.get("phase", "decode")).lower()
            if phase not in ("decode", "prefill"):
                raise ValueError(f"Unsupported profile phase {phase!r}; expected 'decode' or 'prefill'")
            payload: dict[str, Any] = {"action": "profile_cupti", "worker": self.worker, "phase": phase}
            if "fast" not in self.clients:
                payload["allow_slow_cupti"] = True
            if args.get("batch_size") is not None:
                payload["batch_size"] = int(args["batch_size"])
            if args.get("compare_to_candidate_id"):
                payload["compare_to_candidate_id"] = checked_id(args["compare_to_candidate_id"])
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
            res["phase"] = phase
            res["scored"] = False
            return res

        if name == "bench_kernel":
            default_tier = "fast" if "fast" in self.clients else next(iter(self.clients))
            tier = args.get("tier", default_tier)
            if "fast" in self.clients and tier != "fast":
                raise ValueError("bench_kernel runs exclusively on 'fast' tier when dual-tier is active")
            if tier not in self.clients:
                raise ValueError(f"Unknown tier {tier!r}")
            script_path = _inside(self.workspace, args["script_path"])
            if not script_path.is_file():
                raise FileNotFoundError(f"Kernel benchmark script not found: {script_path}")
            src = script_path.read_text(encoding="utf-8")
            if len(src) > 256_000:
                raise ValueError("Kernel benchmark script exceeds 256 KB limit")
            res = self.clients[tier].submit(
                {"action": "bench_kernel", "script_source": src, "worker": self.worker}
            )
            res["tier"] = tier
            res["scored"] = False
            return res

        if name == "experiment_result":
            tier = args.get("tier", "fast" if "fast" in self.clients else next(iter(self.clients)))
            if tier not in self.clients:
                raise ValueError(f"Unknown tier {tier!r}")
            jid = checked_id(args["job_id"])
            raw = self.clients[tier].get_result(jid)
            if raw.get("kind") in ("finished", "failed"):
                # Contrastive Critical-Path CUPTI Attribution: cache profiles keyed by (candidate, phase, bs)
                # and automatically compute operator-level `delta_critical_ms` vs Slow Champion or Baseline!
                res_obj = raw.get("result") or {}
                if raw.get("ok") and res_obj.get("action") == "profile_cupti" and isinstance(res_obj.get("profile"), dict):
                    prof_dir = self.measurements_dir / "profiles"
                    prof_dir.mkdir(parents=True, exist_ok=True)
                    pl = raw.get("payload") or {}
                    cid_key = str(pl.get("candidate_id") or "baseline")
                    p_phase = str(pl.get("phase") or "decode").lower()
                    p_bs = pl.get("batch_size")
                    suffix = "" if (p_phase == "decode" and p_bs is None) else f"__{p_phase}__b{p_bs or 'default'}"
                    atomic_json(prof_dir / f"{cid_key}{suffix}.json", res_obj["profile"])
                    ref_cid = pl.get("compare_to_candidate_id")
                    if not ref_cid:
                        champ_cid = (self._champions_summary().get("slow") or {}).get("candidate_id")
                        if champ_cid and champ_cid != cid_key and (prof_dir / f"{champ_cid}{suffix}.json").is_file():
                            ref_cid = champ_cid
                        elif cid_key != "baseline" and (prof_dir / f"baseline{suffix}.json").is_file():
                            ref_cid = "baseline"
                    if ref_cid and ref_cid != cid_key and (prof_dir / f"{ref_cid}{suffix}.json").is_file():
                        try:
                            ref_prof = json.loads((prof_dir / f"{ref_cid}{suffix}.json").read_text(encoding="utf-8"))
                            res_obj["diff_vs_ref"] = {
                                "ref_candidate_id": ref_cid,
                                **diff_critical_path_profiles(ref_prof, res_obj["profile"]),
                            }
                        except Exception:
                            pass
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
            "description": "Run an unscored Frontier-Sweep Critical-Path CUPTI breakdown on real inputs (use tier='fast'; optionally set phase='prefill'|'decode' and batch_size). Auto-computes contrastive diff vs Slow Champion/Baseline.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "string"},
                    "tier": {"type": "string", "enum": ["fast", "slow"]},
                    "phase": {"type": "string", "enum": ["decode", "prefill"]},
                    "batch_size": {"type": "integer", "minimum": 1},
                    "compare_to_candidate_id": {"type": "string"},
                },
            },
        },
        {
            "name": "bench_kernel",
            "description": "Run a ~1-2s isolated cold-L2 ABBA micro-benchmark + PyTorch reference accuracy check + Zero-Priv Hardware Microscope for a single CUDA/CuTeDSL/Triton kernel without reloading the model. Script must define `def build_benchmark(context):` returning `{ref_fn, cand_fn, ...}`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "script_path": {"type": "string", "description": "Relative path inside workspace to Python kernel benchmark script"},
                    "tier": {"type": "string", "enum": ["fast", "slow"]},
                },
                "required": ["script_path"],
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
            "description": "Broadcast a concise finding, speedup, or dead-end to sibling parallel agents (set pin=true for permanent hardware/bug rules).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "message": {"type": "string"},
                    "candidate_id": {"type": "string"},
                    "pin": {"type": "boolean"},
                },
                "required": ["message"],
            },
        },
        {
            "name": "board_read",
            "description": "Read recent findings (and pinned notes) from sibling parallel agents; optional substring query filter.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer"},
                    "before_id": {"type": "string"},
                    "query": {"type": "string"},
                },
            },
        },
    ]
