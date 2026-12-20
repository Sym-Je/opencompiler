"""Transactional host/module patch table for safe hot-reloading and rollback.

Declared patches are applied atomically at commit time and restored in strict
reverse order upon restore/rollback. Not an optimization IR: candidates remain
free to write arbitrary Triton/CUDA/Python optimizations.
"""

from __future__ import annotations

import inspect
from typing import Any


_MISSING = object()


class CandidatePatches:
    def __init__(self) -> None:
        # Attribute patches: ("attr", owner, name, value, original, own, previous)
        # Dict item patches: ("dict", target_dict, key, value, existed, previous, None)
        self.intents: list[tuple[Any, ...]] = []
        self.applied: list[tuple[Any, ...]] = []

    def add(self, owner: Any, name: str, value: Any) -> None:
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("Patch attribute must be a valid Python identifier")
        if any(item[0] == "attr" and item[1] is owner and item[2] == name for item in self.intents):
            raise ValueError(f"Duplicate replacement for {owner!r}.{name}")
        original = inspect.getattr_static(owner, name)
        own = name in vars(owner)
        previous = vars(owner).get(name)
        self.intents.append(("attr", owner, name, value, original, own, previous))

    def add_dict_item(self, target_dict: dict[Any, Any], key: Any, value: Any) -> None:
        """Atomically patch or insert a key inside a module-level dict (e.g. GEMM tactic tables)."""
        if not isinstance(target_dict, dict):
            raise TypeError("replace_dict_item target must be a dict")
        if any(item[0] == "dict" and item[1] is target_dict and item[2] == key for item in self.intents):
            raise ValueError(f"Duplicate dict replacement for key {key!r}")
        existed = key in target_dict
        previous = target_dict.get(key, _MISSING)
        self.intents.append(("dict", target_dict, key, value, existed, previous, None))

    def commit(self) -> int:
        if self.applied:
            raise RuntimeError("Host patches are already committed")
        try:
            for item in self.intents:
                kind = item[0]
                if kind == "attr":
                    _, owner, name, value, original, _, _ = item
                    if inspect.getattr_static(owner, name) is not original:
                        raise RuntimeError(f"Patch target {owner!r}.{name} changed after preparation")
                    self.applied.append(item)
                    setattr(owner, name, value)
                elif kind == "dict":
                    _, target_dict, key, value, existed, previous, _ = item
                    cur = target_dict.get(key, _MISSING)
                    if (key in target_dict) != existed or (existed and cur is not previous):
                        raise RuntimeError(f"Dict patch key {key!r} changed after preparation")
                    self.applied.append(item)
                    target_dict[key] = value
                else:
                    raise RuntimeError(f"Unknown patch kind: {kind!r}")
            return len(self.applied)
        except BaseException:
            self.restore()
            raise

    def restore(self) -> None:
        while self.applied:
            item = self.applied[-1]
            kind = item[0]
            if kind == "attr":
                _, owner, name, _, _, own, previous = item
                if own:
                    setattr(owner, name, previous)
                else:
                    delattr(owner, name)
            elif kind == "dict":
                _, target_dict, key, _, existed, previous, _ = item
                if existed:
                    target_dict[key] = previous
                else:
                    target_dict.pop(key, None)
            self.applied.pop()

    def clear(self) -> None:
        if self.applied:
            raise RuntimeError("Restore committed patches before clearing")
        self.intents.clear()
