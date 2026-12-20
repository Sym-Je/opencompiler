"""Zero-kubectl dual-channel transport (HTTP + GPFS durable FIFO queue) between
CPU dev machine (control plane + Antigravity workers) and B300 Volcano Jobs.

Every persistent tier (fast / slow) registers a heartbeat file under
`<runtime_dir>/endpoints/<tier>.json` containing its pod IP, HTTP port, queue
depth, and median job duration. Clients automatically use HTTP when reachable
and transparently fall back to atomic GPFS queue files when isolated.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from .artifacts import atomic_json, checked_id


class FileQueueTransport:
    """Crash-safe, atomic GPFS FIFO job queue with durable receipts."""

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
        # Timestamp prefix preserves FIFO ordering across concurrent submissions.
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
    """Tracks live B300 tier endpoints (fast / slow) on shared GPFS."""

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


class DualChannelClient:
    """Submits jobs to a tier via direct HTTP (if reachable) or GPFS FileQueueTransport."""

    def __init__(self, runtime_dir: Path, tier: str, http_timeout_s: float = 5.0) -> None:
        self.runtime_dir = runtime_dir.resolve()
        self.tier = checked_id(tier)
        self.http_timeout_s = http_timeout_s
        self.registry = TierRegistry(self.runtime_dir)
        self.file_queue = FileQueueTransport(self.runtime_dir / "queues" / self.tier)

    def _http_base(self) -> str | None:
        info = self.registry.read_tier(self.tier)
        if not info or info.get("stale_seconds", 9999) > 120:
            return None
        return info.get("http_url")

    def _http_json(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any] | None:
        base = self._http_base()
        if not base:
            return None
        url = base.rstrip("/") + path
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        # Bypass corporate HTTP proxy for cluster-internal pod IPs
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=self.http_timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError):
            return None

    def tier_status(self) -> dict[str, Any]:
        info = self.registry.read_tier(self.tier) or {"tier": self.tier, "status": "offline"}
        info["queue_depth"] = self.file_queue.queue_depth()
        return info

    def submit(self, payload: dict[str, Any], job_id: str | None = None) -> dict[str, Any]:
        http_res = self._http_json("POST", "/v1/jobs", {"job_id": job_id, "payload": payload})
        if http_res is not None:
            return http_res
        return self.file_queue.enqueue(payload, job_id=job_id)

    def get_result(self, job_id: str) -> dict[str, Any]:
        http_res = self._http_json("GET", f"/v1/jobs/{job_id}")
        if http_res is not None and http_res.get("kind") != "unknown":
            return http_res
        return self.file_queue.get_status(job_id)
