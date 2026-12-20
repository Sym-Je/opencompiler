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

    def post(self, worker: str, message: str, *, candidate_id: str | None = None) -> dict[str, Any]:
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
        with self.path.open("a+", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        return row

    def read(self, *, limit: int = 20, before_id: str | None = None) -> dict[str, Any]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be an int in 1..100")
        rows: list[dict[str, Any]] = []
        if self.path.is_file():
            with self.path.open("r", encoding="utf-8") as f:
                fcntl.flock(f, fcntl.LOCK_SH)
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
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
        return {
            "messages": selected,
            "next_before_id": selected[0]["id"] if (omitted and selected) else None,
            "older_messages_omitted": omitted,
        }
