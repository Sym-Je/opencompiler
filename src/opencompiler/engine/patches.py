"""Transactional host/module patch table for safe hot-reloading and rollback.

Declared patches are applied atomically at commit time and restored in strict
reverse order upon restore/rollback. Not an optimization IR: candidates remain
free to write arbitrary Triton/CUDA/Python optimizations.
"""

from __future__ import annotations

import inspect
from typing import Any


class CandidatePatches:
    def __init__(self) -> None:
        self.intents: list[tuple[Any, str, Any, Any, bool, Any]] = []
        self.applied: list[tuple[Any, str, Any, Any, bool, Any]] = []

    def add(self, owner: Any, name: str, value: Any) -> None:
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("Patch attribute must be a valid Python identifier")
        if any(item[0] is owner and item[1] == name for item in self.intents):
            raise ValueError(f"Duplicate replacement for {owner!r}.{name}")
        original = inspect.getattr_static(owner, name)
        own = name in vars(owner)
        previous = vars(owner).get(name)
        self.intents.append((owner, name, value, original, own, previous))

    def commit(self) -> int:
        if self.applied:
            raise RuntimeError("Host patches are already committed")
        try:
            for item in self.intents:
                owner, name, value, original, _, _ = item
                if inspect.getattr_static(owner, name) is not original:
                    raise RuntimeError(f"Patch target {owner!r}.{name} changed after preparation")
                self.applied.append(item)
                setattr(owner, name, value)
            return len(self.applied)
        except BaseException:
            self.restore()
            raise

    def restore(self) -> None:
        while self.applied:
            owner, name, _, _, own, previous = self.applied[-1]
            if own:
                setattr(owner, name, previous)
            else:
                delattr(owner, name)
            self.applied.pop()

    def clear(self) -> None:
        if self.applied:
            raise RuntimeError("Restore committed patches before clearing")
        self.intents.clear()
