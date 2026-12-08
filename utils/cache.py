# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Device-resident KV caches shared by models with the same cache layout.

``KVCache`` owns the trailing cache inputs of one or more models (a decode
body plus its batched prefill body). It zero-initialises each slot from the
model's input metadata and hands out a mutable ``inputs`` list, which callers
append after the model's own inputs; updated slots are swapped in place
(:meth:`KVCache.update`), so every model sharing the cache sees the very same
on-device buffers.

Two kinds of slots:

* updated slots — the model returns them as outputs (``[n_outputs:]``); each
  output either replaces its slot's buffer or, for read-only KV cache models,
  holds only the step's new rows, written back at the step position in one
  HAL command-buffer submission;
* fixed slots (``fixed=``) — external state such as encoder-decoder
  cross-attention KV: staged via :meth:`KVCache.set_fixed`, untouched by
  :meth:`KVCache.update` and :meth:`KVCache.reset`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from iree.runtime import HalCommandBuffer

from utils.runtime import Model, to_host


@dataclass(frozen=True)
class Layout:
    """How one model's outputs map onto a shared KVCache (``KVCache.attach``).

    ``rows_axis`` has one entry per updated slot, in slot order: ``None``
    means the output replaces the slot's buffer; an int means the output
    holds only the new rows, written at the step position (modulo capacity
    for sliding rings).
    """

    rows_axis: tuple[int | None, ...]


def _rows_axes(outputs: Sequence, caches: Sequence) -> tuple[int | None, ...]:
    """Find the rows axis of read-only KV slots, including full-ring outputs.

    A full-size output is a ring write when a larger read-only cache has
    the same rank and non-row dimensions. Other full-size outputs replace
    the state, such as LFM2.5 convolution states.
    """
    axes = [
        next((axis for axis, (out, cap) in enumerate(zip(output.shape, cache.shape))
              if out < cap), None)
        for output, cache in zip(outputs, caches)
    ]
    read_only = [(axis, cache.shape) for axis, cache in zip(axes, caches) if axis is not None]
    for index, (axis, cache) in enumerate(zip(axes, caches)):
        if axis is None:
            shape = cache.shape
            axes[index] = next(
                (row for row, other in read_only
                 if len(shape) == len(other) and shape[row] < other[row]
                 and shape[:row] == other[:row] and shape[row + 1:] == other[row + 1:]),
                None,
            )
    return tuple(axes)


class KVCache:
    """The trailing cache inputs of one or more models that share a layout.

    *model* defines the layout: the trailing cache inputs are the last
    ``len(outputs_info) - n_outputs + n_fixed`` inputs, where outputs
    ``[n_outputs:]`` are the updated caches in input order of the non-fixed
    slots. ``fixed[i]`` marks cache-input slot *i* as fixed (encoder-decoder
    cross-attention; moonshine passes ``[i % 4 >= 2 for i in range(4 *
    n_layers)]``). Slots are zero-initialised on device from the input
    metadata.
    """

    def __init__(
        self,
        model: Model,
        *,
        n_outputs: int = 1,
        fixed: Sequence[bool] | None = None,
    ):
        if model.inputs_info is None or model.outputs_info is None:
            raise ValueError(
                f"Model '{model.path}' is missing input/output metadata "
                "required for KV cache management."
            )
        self._model = model
        self._device = model.device
        self._n_outputs = n_outputs

        n_updated = len(model.outputs_info) - n_outputs
        if fixed is None:
            fixed = [False] * n_updated
        else:
            fixed = list(fixed)
        if n_updated < 0 or sum(1 for f in fixed if not f) != n_updated:
            raise ValueError(
                f"Model '{model.path}' updates {n_updated} cache slots, but "
                f"the fixed pattern marks {sum(1 for f in fixed if not f)} "
                "non-fixed slots."
            )
        self._fixed = fixed
        self._n_fixed = sum(fixed)
        self._updated_slots = [i for i, f in enumerate(fixed) if not f]

        in_info = model.inputs_info
        n_slots = len(fixed)
        if len(in_info) < n_slots:
            raise ValueError(
                f"Model '{model.path}' has {len(in_info)} inputs, but the "
                f"cache layout needs {n_slots} trailing cache inputs."
            )
        cache_info = in_info[len(in_info) - n_slots:]
        self._init = [np.zeros(info.shape, dtype=np.dtype(info.dtype)) for info in cache_info]
        # Caches stay device-resident even in host I/O mode (to_device is a
        # no-op there): row writes need device buffers, and sharing is by buffer.
        self.inputs = [model.allocate_device_array(z) for z in self._init]

        self._rows_axis = self._slot_rows_axes(model)
        self._row_capacities = tuple(
            self._init[slot].shape[axis]
            for slot, axis in zip(self._updated_slots, self._rows_axis)
            if axis is not None
        )
        self._seq_len = max(self._row_capacities, default=None)
        if self._seq_len is None:
            self._seq_len = next((c.shape[2] for c in self._init if len(c.shape) == 4), None)
        if self._row_capacities:
            self._copy_semaphore = self._device.create_semaphore(0)
            self._copies = 0

    def _slot_rows_axes(self, model: Model) -> tuple[int | None, ...]:
        return _rows_axes(
            model.outputs_info[self._n_outputs:],
            [self._init[slot] for slot in self._updated_slots],
        )

    def validate_prefill_size(self, size: int, path) -> None:
        if self._seq_len is not None and size >= self._seq_len:
            raise ValueError(
                f"Batched prefill size {size} from '{path}' meets or exceeds "
                f"the model max sequence length {self._seq_len}."
            )
        if self._row_capacities and size > min(self._row_capacities):
            raise ValueError(
                f"Batched prefill size {size} from '{path}' exceeds the "
                f"smallest KV cache capacity {min(self._row_capacities)}."
            )

    @property
    def seq_len(self) -> int | None:
        """Occupied-cache length along the sequence axis, when it can be
        determined from the cache inputs."""
        return self._seq_len

    def attach(self, model: Model) -> Layout:
        """Map *model*'s outputs onto this cache; returns a :class:`Layout`.

        A batched prefill model has the same per-layer cache layout as the
        decode model, so both run against one set of on-device cache
        buffers: a prefill chunk extends the context in place and the next
        decode step continues from the very same buffers with no host
        round-trip between them.
        """
        if model.inputs_info is None or model.outputs_info is None:
            raise ValueError(
                f"Model '{model.path}' is missing input/output metadata "
                "required for KV cache management."
            )
        n_slots = len(model.outputs_info) - self._n_outputs + self._n_fixed
        if n_slots != len(self._fixed) or len(model.inputs_info) < n_slots:
            raise ValueError(
                f"Cannot share KV cache: model has {n_slots} cache tensors, "
                f"owner has {len(self._fixed)}."
            )
        trailing = model.inputs_info[len(model.inputs_info) - n_slots:]
        for mine, theirs in zip(trailing, self._init):
            if tuple(mine.shape) != tuple(theirs.shape) or np.dtype(mine.dtype) != theirs.dtype:
                raise ValueError(
                    "Cannot share KV cache: tensor mismatch "
                    f"({tuple(mine.shape)}/{mine.dtype} vs "
                    f"{tuple(theirs.shape)}/{theirs.dtype})."
                )
        axes = self._slot_rows_axes(model)
        if axes != self._rows_axis:
            raise ValueError("Cannot share KV cache: cache update layouts differ.")
        for slot, axis, output in zip(self._updated_slots, axes, model.outputs_info[self._n_outputs:]):
            self._validate_output(self._init[slot].shape, tuple(output.shape), axis, 0)
        return Layout(rows_axis=axes)

    def _validate_output(self, expected, shape, axis, position: int) -> None:
        if axis is None:
            if shape != expected:
                raise ValueError(f"Cache output shape {shape} does not match {expected}.")
            return
        if len(shape) != len(expected) or shape[:axis] != expected[:axis] or shape[axis + 1:] != expected[axis + 1:]:
            raise ValueError(f"KV cache output shape {shape} does not match {expected} outside the rows axis.")
        count, capacity = shape[axis], expected[axis]
        if position < 0 or not 0 < count <= capacity or (
            capacity == self._seq_len and position + count > capacity
        ):
            raise ValueError(
                f"KV cache write exceeds capacity: {count} new rows, "
                f"capacity {capacity}, position {position}."
            )

    def update(self, layout: Layout, outputs: Sequence, position: int) -> None:
        """Fold a model call's *outputs* into the cache using *layout*.

        Replaced slots take the output buffer; rows slots copy their new rows
        at *position* in one command-buffer submission.
        """
        if len(outputs) != self._n_outputs + len(self._updated_slots):
            raise ValueError("Unexpected number of cache outputs.")
        rows = []
        replacements = []
        for j, slot in enumerate(self._updated_slots):
            out = outputs[self._n_outputs + j]
            axis = layout.rows_axis[j]
            self._validate_output(self._init[slot].shape, tuple(out.shape), axis, position)
            if axis is None:
                replacements.append((slot, out))
            else:
                rows.append((slot, axis, out))
        if rows:
            self._write_rows(rows, position)
        for slot, out in replacements:
            self.inputs[slot] = out

    def _write_rows(self, rows: list[tuple[int, int, object]], position: int) -> None:
        """Copy each rows slot's new rows into it at *position*, in one submission."""
        cb = HalCommandBuffer(self._device)
        for slot, axis, out in rows:
            cache = self.inputs[slot]
            n, length = out.shape[axis], cache.shape[axis]
            offset = position % length if length < self._seq_len else position
            first = min(n, length - offset)
            inner = int(np.prod(cache.shape[axis + 1:])) * np.dtype(cache.dtype).itemsize
            src, dst = out._buffer_view.get_buffer(), cache._buffer_view.get_buffer()
            # One contiguous block per index of the leading axes (one for a time-major cache).
            for b in range(int(np.prod(cache.shape[:axis]))):
                cb.copy(src, dst, b * n * inner, (b * length + offset) * inner, first * inner)
                if first < n:
                    cb.copy(src, dst, (b * n + first) * inner, b * length * inner, (n - first) * inner)
        cb.end()
        self._copies += 1
        self._device.queue_execute(
            cb, [(self._copy_semaphore, self._copies - 1)], [(self._copy_semaphore, self._copies)]
        )
        self._copy_semaphore.wait(self._copies)

    def reset(self) -> None:
        """Zero the updated slots (in place); fixed slots are untouched."""
        for slot in self._updated_slots:
            self.inputs[slot] = self._model.allocate_device_array(self._init[slot])

    def snapshot(self) -> list[np.ndarray]:
        """Host copies of every slot, in slot order."""
        return [to_host(kv).copy() for kv in self.inputs]

    def restore(self, state: Sequence[np.ndarray]) -> None:
        """Restore every slot from a :meth:`snapshot`."""
        if len(state) != len(self._init) or any(
            arr.shape != initial.shape or arr.dtype != initial.dtype
            for arr, initial in zip(state, self._init)
        ):
            raise ValueError("Snapshot cache shapes and dtypes must match the live cache.")
        self.inputs[:] = [self._model.allocate_device_array(arr) for arr in state]

    def set_fixed(self, tensors: Sequence) -> None:
        """Stage the fixed slots from encoder outputs (cross-attention)."""
        if len(tensors) != self._n_fixed:
            raise ValueError(
                f"Expected {self._n_fixed} fixed cache tensors, got {len(tensors)}."
            )
        for slot, c in zip((i for i, f in enumerate(self._fixed) if f), tensors):
            # Encoder outputs may already be device arrays; upload only host arrays.
            if isinstance(c, np.ndarray):
                c = self._model.allocate_device_array(c)
            self.inputs[slot] = c
