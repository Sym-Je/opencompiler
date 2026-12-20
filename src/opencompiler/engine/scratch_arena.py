"""256-byte-aligned pre-allocated StaticScratchArena for CUDA-Graph-safe intermediate buffers.

Allows candidates to allocate custom intermediate tensors inside captured CUDA graphs
without triggering `cudaMalloc` or PyTorch caching-allocator fragmentation across swaps.
"""

from __future__ import annotations

import math
from typing import Any, Sequence


class StaticScratchArena:
    """Deterministic 256-byte-aligned bump allocator over a fixed resident GPU buffer."""

    def __init__(self, device: Any = None, capacity_bytes: int = 64 * 1024 * 1024) -> None:
        if capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be positive")
        self.device = device
        self.capacity_bytes = int(capacity_bytes)
        self._buf: Any = None
        self._cursor: int = 0
        self._high_water_bytes: int = 0
        self._named_views: dict[str, Any] = {}
        self._named_meta: dict[str, dict[str, Any]] = {}

    def _ensure_buffer(self) -> Any:
        if self._buf is None:
            import torch

            dev = self.device if self.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
            self._buf = torch.zeros((self.capacity_bytes,), dtype=torch.uint8, device=dev)
        return self._buf

    def reset_cursor(self) -> None:
        """Reset bump pointer before graph capture or candidate rollback (0 GPU ops)."""
        self._cursor = 0
        self._named_views.clear()
        self._named_meta.clear()

    @property
    def used_bytes(self) -> int:
        return self._cursor

    @property
    def high_water_bytes(self) -> int:
        return self._high_water_bytes

    def allocation_table(self) -> dict[str, dict[str, Any]]:
        return dict(self._named_meta)

    def alloc_view(
        self,
        name: str,
        shape: Sequence[int],
        dtype: Any = None,
        *,
        align_bytes: int = 256,
    ) -> Any:
        """Return a deterministic aligned tensor view backed by the static arena.

        Re-requesting the same `name` returns the exact same underlying address, guaranteeing
        warmup runs and CUDA Graph capture share identical tensor pointers.
        """
        import torch

        dt = dtype if dtype is not None else torch.bfloat16
        shape_t = tuple(int(d) for d in shape)
        if name in self._named_views:
            existing = self._named_views[name]
            if tuple(existing.shape) != shape_t or existing.dtype != dt:
                raise ValueError(
                    f"Scratch view {name!r} re-requested with mismatched shape/dtype: "
                    f"{(tuple(existing.shape), existing.dtype)} vs {(shape_t, dt)}"
                )
            return existing

        buf = self._ensure_buffer()
        elem_size = int(torch.empty((), dtype=dt).element_size())
        numel = int(math.prod(shape_t)) if shape_t else 1
        nbytes = numel * elem_size
        aligned_off = ((self._cursor + align_bytes - 1) // align_bytes) * align_bytes
        end_off = aligned_off + nbytes
        if end_off > self.capacity_bytes:
            raise MemoryError(
                f"StaticScratchArena exhausted: requested {nbytes}B for {name!r} "
                f"(offset {aligned_off}B > capacity {self.capacity_bytes}B)"
            )
        view = buf[aligned_off:end_off].view(dt).reshape(shape_t)
        self._cursor = end_off
        if end_off > self._high_water_bytes:
            self._high_water_bytes = end_off
        self._named_views[name] = view
        self._named_meta[name] = {
            "shape": list(shape_t),
            "dtype": str(dt),
            "offset_bytes": aligned_off,
            "size_bytes": nbytes,
        }
        return view
