# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Managed inference caches: shape classification, state replacement and row writes."""

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
from iree.runtime import DeviceArray, HalCommandBuffer


def cache_rows_axes(out_shapes, cache_shapes) -> tuple[list[int | None], int | None]:
    """Return each output's rows axis (None means replacement) and global capacity.

    Example shapes with one KV head and D=64::

        Model / cache       Input shape          Output shape         Axis
        Legacy full-cache   [1, 2, 1024, 64]  ->  [1, 2, 1024, 64]    None
        Time-major KV       [1, 1024, 2, 64]  ->  [1, T, 2, 64]       1
        Head-major KV       [1, 2, 1024, 64]  ->  [1, 2, T, 64]       2
        Full-size conv      [1, 1024, 3]      ->  [1, 1024, 3]        None

    Legacy-only: no shorter outputs -> capacity=None, replace all caches.
    Read-only: shorter outputs identify the rows axis; largest KV input gives
    global capacity=1024. Matching KV inputs with fewer rows are rings (511).

    A chunk can fill a ring, so equal input/output shapes are ambiguous alone::

        Global: [1, 1024, 2, 64] -> [1, 511, 2, 64]  axis=1, capacity=1024
        Ring:   [1, 511, 2, 64]  -> [1, 511, 2, 64]  matches KV; 511 < 1024

    Supported read-only exports share one KV layout and rows axis, with at least
    one global output shorter than its input. A shorter non-KV state must differ
    from KV tensors in rank or at least one non-row dimension.
    """
    axes = [
        next((a for a, (o, c) in enumerate(zip(out, cache)) if o is None or isinstance(o, str) or o < c), None)
        for out, cache in zip(out_shapes, cache_shapes)
    ]
    kv = [tuple(cache) for axis, cache in zip(axes, cache_shapes) if axis is not None]
    if not kv:
        return axes, None
    seq = next(a for a in axes if a is not None)
    capacity = max(cache[seq] for cache in kv)
    kv_shape = kv[0][:seq] + kv[0][seq + 1:]
    is_ring = lambda c: len(c) == len(kv[0]) and c[:seq] + c[seq + 1:] == kv_shape and c[seq] < capacity
    return [seq if axis is None and is_ring(tuple(cache)) else axis for axis, cache in zip(axes, cache_shapes)], capacity


class CacheBase(ABC):
    """One cache's host initializer and live device tensor.

    Prefill and decode share these objects, so replacement, reset and restore
    change the tensor seen by both runners. Subclasses define update behavior.
    """

    __slots__ = ("initial", "_allocate", "tensor")

    def __init__(self, initial: np.ndarray, allocate: Callable):
        self.initial = initial
        self._allocate = allocate
        self.reset()

    def reset(self) -> None:
        self.tensor = self._allocate(self.initial)

    def snapshot(self) -> np.ndarray:
        return self.tensor.to_host().copy()

    def validate_output(self, shape, position: int = 0) -> None:
        """Check an output before any cache is changed or copies are submitted."""
        if tuple(shape) != self.initial.shape:
            raise ValueError(f"Cache output shape {tuple(shape)} does not match {self.initial.shape}")

    @abstractmethod
    def update(self, out: DeviceArray, position: int, cb: HalCommandBuffer | None) -> None:
        """Apply a validated output, recording device copies in cb if needed."""
        ...


class FullStateCache(CacheBase):
    """Full-state replacement, also used for non-KV states such as conv caches::

        [1, 2*H, 1024, D] -> [1, 2*H, 1024, D]
        cache.tensor = output
    """

    __slots__ = ()

    def update(self, out: DeviceArray, position: int, cb: HalCommandBuffer | None) -> None:
        self.tensor = out


class ReadOnlyKVCache(CacheBase):
    """Copy new rows into the cache along the axis that holds token positions.

    With capacity L, T new tokens, H KV heads and head dimension D::

        Layout       Cache input         New rows output     Rows axis
        Time-major   [1, L, 2*H, D]  <-  [1, T, 2*H, D]      1
        Head-major   [1, 2*H, L, D]  <-  [1, 2*H, T, D]      2

        Output row j -> global slot position + j
                     -> ring slot   (position + j) % L

    Rings retain the final L rows of an oversized chunk. The attention graph
    must use the same slot order.
    """

    __slots__ = ("rows_axis", "ring", "capacity")

    def __init__(self, initial: np.ndarray, allocate: Callable, rows_axis: int, *, ring: bool = False):
        self.rows_axis = rows_axis
        self.ring = ring
        self.capacity = initial.shape[rows_axis]
        if self.capacity <= 0:
            raise ValueError("KV cache capacity must be positive")
        super().__init__(initial, allocate)

    def validate_output(self, shape, position: int = 0) -> None:
        axis = self.rows_axis
        expected = list(self.initial.shape)
        if len(shape) != len(expected):
            raise ValueError("KV cache output rank does not match cache")
        n = shape[axis]
        expected[axis] = n
        if tuple(shape) != tuple(expected):
            raise ValueError("KV cache output non-row dimensions do not match cache")
        if position < 0 or (n <= 0 or (not self.ring and n > self.capacity)) or (not self.ring and position + n > self.capacity):
            raise ValueError(f"KV cache write exceeds capacity: {n} new rows, capacity {self.capacity}, position {position}")

    def update(self, out: DeviceArray, position: int, cb: HalCommandBuffer | None) -> None:
        """Record a validated write, splitting a wrapped chunk into two copies.

        Example: position=1021, chunk=[A, B, C], global capacity=1024,
        ring capacity=511 (W=512); other tensor axes omitted::

            Global slots:   ...  1020  1021  1022  1023
            Write:                        A     B     C

            Ring slots:       0    1  ...   509   510
            Write:            B    C                A  (1021 % 511 = 510)

            Copy 1: update[0:1] -> ring[510:511]
            Copy 2: update[1:3] -> ring[0:2]

        One contiguous block is copied per leading-axis index; byte strides
        preserve all trailing dimensions. The runner submits the command buffer.
        """
        axis, length = self.rows_axis, self.capacity
        source_rows = out.shape[axis]
        skipped = max(0, source_rows - length) if self.ring else 0
        n = source_rows - skipped
        offset = (position + skipped) % length if self.ring else position
        first = min(n, length - offset)
        cache = self.tensor
        inner = int(np.prod(cache.shape[axis + 1:])) * np.dtype(cache.dtype).itemsize
        src, dst = out._buffer_view.get_buffer(), cache._buffer_view.get_buffer()
        for b in range(int(np.prod(cache.shape[:axis]))):
            cb.copy(src, dst, (b * source_rows + skipped) * inner, (b * length + offset) * inner, first * inner)
            if first < n:
                cb.copy(src, dst, (b * source_rows + skipped + first) * inner, b * length * inner, (n - first) * inner)
