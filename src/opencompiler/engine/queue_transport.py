"""Crash-safe atomic filesystem FIFO queue and tier heartbeat registry.

Works identically on a single local GPU host or across a shared filesystem (e.g. GPFS/NFS)
connecting a 0-GPU CPU control host to persistent GPU tier workers — zero TCP/HTTP sockets,
zero proxy timeouts, and zero cluster-orchestrator dependencies.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from .artifacts import atomic_json, checked_id


class FileQueueTransport:
    """Crash-safe, atomic FIFO job queue with durable receipts."""

    def __init__(self, tier_dir: Path) -> None:
        self.tier_dir = tier_dir.resolve()
        self.pending_dir = self.tier_dir / "pending"
        self.running_dir = self.tier_dir / "running"
        self.done_dir = self.tier_dir / "done"
        for d in (self.pending_dir, self.running_dir, self.done_dir):
            d.mkdir(parents=True, exist_ok=True)

    def enqueue(self, payload: dict[str, Any], job_id: str | None = None) -> dict[str, Any]:
        jid = checked_id(job_id or f"job-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}")
        record = {
            "job_id": jid,
            "kind": "queued",
            "enqueued_at": time.time(),
            "payload": payload,
        }
        fname = f"{int(time.time() * 1_000_000):020d}_{jid}.json"
        atomic_json(self.pending_dir / fname, record)
        return {"job_id": jid, "kind": "queued", "queue_depth": self.queue_depth()}

    def claim_next(self) -> tuple[Path, dict[str, Any]] | None:
        for path in sorted(self.pending_dir.glob("*.json")):
            target = self.running_dir / path.name
            try:
                os.replace(path, target)
            except FileNotFoundError:
                continue
            data = json.loads(target.read_text(encoding="utf-8"))
            data["kind"] = "running"
            data["started_at"] = time.time()
            atomic_json(target, data)
            return target, data
        return None

    def complete(self, running_path: Path, result: dict[str, Any], *, ok: bool = True) -> dict[str, Any]:
        data = json.loads(running_path.read_text(encoding="utf-8"))
        jid = data["job_id"]
        receipt = {
            "job_id": jid,
            "kind": "finished" if ok else "failed",
            "enqueued_at": data.get("enqueued_at"),
            "started_at": data.get("started_at"),
            "ended_at": time.time(),
            "payload": data.get("payload"),
            "ok": ok,
            "result": result,
        }
        atomic_json(self.done_dir / f"{jid}.json", receipt)
        try:
            running_path.unlink()
        except FileNotFoundError:
            pass
        return receipt

    def get_status(self, job_id: str) -> dict[str, Any]:
        checked_id(job_id)
        done_path = self.done_dir / f"{job_id}.json"
        if done_path.is_file():
            return json.loads(done_path.read_text(encoding="utf-8"))
        for p in self.running_dir.glob(f"*_{job_id}.json"):
            return json.loads(p.read_text(encoding="utf-8"))
        for p in self.pending_dir.glob(f"*_{job_id}.json"):
            return json.loads(p.read_text(encoding="utf-8"))
        return {"job_id": job_id, "kind": "unknown"}

    def queue_depth(self) -> int:
        return sum(1 for _ in self.pending_dir.glob("*.json")) + sum(1 for _ in self.running_dir.glob("*.json"))

    def recover_orphaned_running(self, reason: str = "GPU_WORKER_CRASHED_DURING_EVAL") -> list[str]:
        """Fail any leftover running/*.json files after a worker crash so callers receive immediate receipts."""
        recovered: list[str] = []
        for rp in sorted(self.running_dir.glob("*.json")):
            try:
                data = json.loads(rp.read_text(encoding="utf-8"))
                jid = data.get("job_id")
                self.complete(rp, {"ok": False, "error": reason, "recovered_after_crash": True}, ok=False)
                if jid:
                    recovered.append(str(jid))
            except Exception:
                try:
                    rp.unlink()
                except FileNotFoundError:
                    pass
        return recovered


class TierRegistry:
    """Tracks live persistent tier endpoints (fast / slow) via atomic heartbeat files."""

    def __init__(self, runtime_dir: Path) -> None:
        self.runtime_dir = runtime_dir.resolve()
        self.endpoints_dir = self.runtime_dir / "endpoints"
        self.endpoints_dir.mkdir(parents=True, exist_ok=True)

    def publish_heartbeat(self, tier: str, info: dict[str, Any]) -> None:
        checked_id(tier)
        payload = {**info, "tier": tier, "heartbeat_at": time.time()}
        atomic_json(self.endpoints_dir / f"{tier}.json", payload)

    def read_tier(self, tier: str) -> dict[str, Any] | None:
        checked_id(tier)
        path = self.endpoints_dir / f"{tier}.json"
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        data["stale_seconds"] = round(max(0.0, time.time() - float(data.get("heartbeat_at", 0.0))), 2)
        return data

    def all_tiers(self) -> dict[str, dict[str, Any]]:
        out = {}
        for p in sorted(self.endpoints_dir.glob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            data["stale_seconds"] = round(max(0.0, time.time() - float(data.get("heartbeat_at", 0.0))), 2)
            out[p.stem] = data
        return out


class TierClient:
    """Submits jobs to a persistent tier and polls durable receipts via FileQueueTransport."""

    def __init__(self, runtime_dir: Path, tier: str) -> None:
        self.runtime_dir = runtime_dir.resolve()
        self.tier = checked_id(tier)
        self.registry = TierRegistry(self.runtime_dir)
        self.file_queue = FileQueueTransport(self.runtime_dir / "queues" / self.tier)

    def tier_status(self) -> dict[str, Any]:
        info = self.registry.read_tier(self.tier) or {"tier": self.tier, "status": "offline"}
        info["queue_depth"] = self.file_queue.queue_depth()
        return info

    def submit(self, payload: dict[str, Any], job_id: str | None = None) -> dict[str, Any]:
        return self.file_queue.enqueue(payload, job_id=job_id)

    def get_result(self, job_id: str) -> dict[str, Any]:
        return self.file_queue.get_status(job_id)


# Backward-compatible alias
DualChannelClient = TierClient
