"""High-frequency shared message board for parallel agents (TKCC Fig. 5c)."""

from __future__ import annotations

import fcntl
import json
import time
import uuid
from pathlib import Path
from typing import Any

MAX_RESPONSE_BYTES = 32_000
MESSAGE_BUDGET = 30_000


def _encoded_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


class SharedBoard:
    def __init__(self, board_path: Path) -> None:
        self.path = board_path.resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def post(
        self,
        worker: str,
        message: str,
        *,
        candidate_id: str | None = None,
        pin: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(message, str) or not 1 <= len(message) <= 8000:
            raise ValueError("Board message must be 1..8000 characters")
        row: dict[str, Any] = {
            "id": uuid.uuid4().hex[:16],
            "worker": worker,
            "time": round(time.time(), 3),
            "message": message,
        }
        if candidate_id:
            row["candidate_id"] = candidate_id
        if pin:
            row["pinned"] = True
        with self.path.open("a+", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        return row

    def _load_all(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if self.path.is_file():
            with self.path.open("r", encoding="utf-8") as f:
                fcntl.flock(f, fcntl.LOCK_SH)
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        return rows

    def pinned(self, *, limit: int = 10) -> list[dict[str, Any]]:
        rows = [r for r in self._load_all() if r.get("pinned")]
        return rows[-limit:]

    def read(
        self,
        *,
        limit: int = 20,
        before_id: str | None = None,
        query: str | None = None,
    ) -> dict[str, Any]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be an int in 1..100")
        all_rows = self._load_all()
        pinned_rows = [r for r in all_rows if r.get("pinned")][-8:]
        rows = all_rows
        if query:
            q = query.lower().strip()
            rows = [r for r in rows if q in str(r.get("message", "")).lower() or q in str(r.get("candidate_id", "")).lower()]
        if before_id is not None:
            idxs = [i for i, r in enumerate(rows) if r["id"] == before_id]
            if len(idxs) != 1:
                raise ValueError(f"Unknown before_id cursor: {before_id}")
            rows = rows[: idxs[0]]

        selected: list[dict[str, Any]] = []
        used = 2
        for row in reversed(rows):
            sz = _encoded_size(row) + 2
            if len(selected) >= limit or used + sz > MESSAGE_BUDGET:
                break
            selected.append(row)
            used += sz
        selected.reverse()
        omitted = len(rows) - len(selected)
        out: dict[str, Any] = {
            "messages": selected,
            "next_before_id": selected[0]["id"] if (omitted and selected) else None,
            "older_messages_omitted": omitted,
        }
        if pinned_rows and before_id is None and not query:
            out["pinned_messages"] = pinned_rows
        return out
