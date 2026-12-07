# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Managed cache policies with host buffers standing in for device memory."""

from types import SimpleNamespace

import numpy as np
import pytest

from utils import inference
from utils.inference_cache import FullStateCache, ReadOnlyKVCache

pytestmark = pytest.mark.skipif(not hasattr(np, "zeros"), reason="Requires real numpy")


@pytest.fixture
def runtime(monkeypatch):
    class Array:
        def __init__(self, data):
            self.data = np.array(data, copy=True, order="C")
            self.shape, self.dtype = self.data.shape, self.data.dtype
            self._buffer_view = SimpleNamespace(get_buffer=lambda: self.data.view(np.uint8).reshape(-1))

        def to_host(self):
            return self.data

    class CommandBuffer:
        def __init__(self, device):
            self.copies = []

        def copy(self, *args):
            self.copies.append(args)

        def end(self):
            pass

    submitted = []

    def execute(cb, wait, signal):
        submitted.append(cb)
        for src, dst, source, dest, size in cb.copies:
            dst[dest:dest + size] = src[source:source + size]

    device = SimpleNamespace(create_semaphore=lambda value: SimpleNamespace(wait=lambda value: None), queue_execute=execute)
    cls = inference.ManagedSelfAttnCacheRunner
    monkeypatch.setattr(inference, "HalCommandBuffer", CommandBuffer)
    monkeypatch.setattr(inference.VMFBInferenceRunner, "__init__", lambda *args, **kwargs: None, raising=False)
    monkeypatch.setattr(cls, "inputs_info", property(lambda self: self._test_inputs), raising=False)
    monkeypatch.setattr(cls, "outputs_info", property(lambda self: self._test_outputs), raising=False)
    monkeypatch.setattr(cls, "device", property(lambda self: device), raising=False)
    monkeypatch.setattr(cls, "allocate_device_array", lambda self, data: Array(data), raising=False)

    def make(cache_shapes, out_shapes, dtype="float32"):
        info = lambda shape: SimpleNamespace(shape=shape, dtype=dtype)
        runner = object.__new__(cls)
        runner._test_inputs = [info((1, 1)), info((1, 1)), *map(info, cache_shapes)]
        runner._test_outputs = [info((1,)), *map(info, out_shapes)]
        cls.__init__(runner, "test.vmfb")
        return runner

    return SimpleNamespace(make=make, array=Array, submitted=submitted)


@pytest.mark.parametrize("chunk", [1, 511])
def test_cache_detection_distinguishes_rings_from_full_size_states(runtime, chunk):
    shapes = [(1, 1024, 3), (1, 1024, 2, 64), (1, 511, 2, 64), (1, 7, 3, 64)]
    outputs = [shapes[0], (1, chunk, 2, 64), (1, chunk, 2, 64), shapes[3]]
    runner = runtime.make(shapes, outputs)
    conv, global_cache, ring, rank_four_state = runner._caches
    assert isinstance(conv, FullStateCache)
    assert isinstance(rank_four_state, FullStateCache)
    assert isinstance(global_cache, ReadOnlyKVCache) and not global_cache.ring
    assert isinstance(ring, ReadOnlyKVCache) and ring.ring
    assert (runner.kv_seq_len, global_cache.capacity, ring.capacity) == (1024, 1024, 511)


def test_legacy_inference_replaces_full_caches_without_copy_submission(runtime, monkeypatch):
    shapes = [(1, 2, 1024, 4), (1, 16, 3)]
    runner = runtime.make(shapes, shapes)
    previous = [cache.tensor for cache in runner._caches]
    outputs = [runtime.array(np.ones(shape, np.float32)) for shape in shapes]
    logits = object()

    def infer(self, inputs):
        assert all(tensor is old for tensor, old in zip(inputs[1:], previous))
        return [logits, *outputs]

    monkeypatch.setattr(inference.VMFBInferenceRunner, "_infer", infer, raising=False)
    assert runner._infer([np.zeros((1, 1))]) == [logits]
    assert runner.kv_seq_len is None
    assert all(isinstance(cache, FullStateCache) and cache.tensor is out
               for cache, out in zip(runner._caches, outputs))
    assert not runtime.submitted


@pytest.mark.parametrize("axis", [1, 2])
@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("count,position,ring_rows", [
    (1, 1, [0, 1, 0]), (1, 5, [0, 0, 1]), (2, 2, [2, 0, 1]),
    (3, 2, [2, 3, 1]), (3, 0, [1, 2, 3]),
])
def test_row_copy_contents(runtime, axis, dtype, count, position, ring_rows):
    # Distinct values in every output element expose incorrect byte strides.
    shape = [1, 1, 4, 2] if axis == 1 else [2, 4, 1, 2]
    shape[axis] = count
    output = np.arange(1, np.prod(shape) + 1, dtype=dtype).reshape(shape)
    ring_shape, global_shape = list(shape), list(shape)
    ring_shape[axis], global_shape[axis] = 3, 8
    runner = runtime.make([ring_shape, global_shape], [shape, shape], dtype)
    original_tensors = [cache.tensor for cache in runner._caches]
    runner._update_caches([runtime.array(output), runtime.array(output)], position)

    expected_ring = np.zeros(ring_shape, dtype=dtype)
    for slot, row in enumerate(ring_rows):
        if row:
            index = [slice(None)] * len(shape)
            index[axis] = slot
            expected_ring[tuple(index)] = np.take(output, row - 1, axis=axis)
    expected_global = np.zeros(global_shape, dtype=dtype)
    index = [slice(None)] * len(shape)
    index[axis] = slice(position, position + count)
    expected_global[tuple(index)] = output
    np.testing.assert_array_equal(runner._caches[0].tensor.data, expected_ring)
    np.testing.assert_array_equal(runner._caches[1].tensor.data, expected_global)
    assert all(cache.tensor is old for cache, old in zip(runner._caches, original_tensors))
    assert len(runtime.submitted) == 1


@pytest.mark.parametrize("index,count,position", [(1, 9, 0), (1, 2, 7), (0, 1, -1)])
def test_invalid_update_leaves_every_cache_unchanged(runtime, index, count, position):
    shapes = [(1, 7, 3), (1, 3, 2, 4), (1, 8, 2, 4)]
    outputs = [shapes[0], (1, 1, 2, 4), (1, 1, 2, 4)]
    runner = runtime.make(shapes, outputs)
    original = [cache.tensor for cache in runner._caches]
    outputs[index + 1] = (1, count, 2, 4)
    with pytest.raises(ValueError, match="KV cache write exceeds capacity"):
        runner._update_caches([runtime.array(np.ones(shape, np.float32)) for shape in outputs], position)
    assert all(cache.tensor is old for cache, old in zip(runner._caches, original))
    assert not runtime.submitted


@pytest.mark.parametrize("shapes", [[], [(1, 1, 2)], [(1, 1, 3, 4)], [(1, 0, 2, 4)]])
def test_malformed_outputs_are_rejected_before_submission(runtime, shapes):
    runner = runtime.make([(1, 8, 2, 4)], [(1, 1, 2, 4)])
    original = runner._caches[0].tensor
    with pytest.raises(ValueError, match="[Cc]ache"):
        runner._update_caches([runtime.array(np.zeros(shape, np.float32)) for shape in shapes], 0)
    assert runner._caches[0].tensor is original
    assert not runtime.submitted


def test_shared_prefill_decode_reset_and_restore(runtime):
    shapes = [(1, 7, 3), (1, 3, 2, 4), (1, 8, 2, 4)]
    decode = runtime.make(shapes, [shapes[0], (1, 1, 2, 4), (1, 1, 2, 4)])
    prefill_shapes = [shapes[0], (1, 3, 2, 4), (1, 3, 2, 4)]
    prefill = runtime.make(shapes, prefill_shapes)
    prefill.share_kv_cache(decode)
    assert all(mine is theirs for mine, theirs in zip(prefill._caches, decode._caches))

    prefill._update_caches([runtime.array(np.ones(shape, np.float32)) for shape in prefill_shapes], 2)
    state = decode.save_kv_state()
    assert all(np.any(array) for array in state)
    # Snapshot edits must not modify the live cache.
    state[0][:] = 5
    assert np.all(decode._caches[0].tensor.data == 1)
    decode._update_caches([runtime.array(np.full(shape, 2, np.float32))
                           for shape in [shapes[0], (1, 1, 2, 4), (1, 1, 2, 4)]], 5)
    assert np.all(prefill._caches[0].tensor.data == 2)

    prefill.reset_kv()
    assert all(not np.any(cache.tensor.data) for cache in decode._caches)
    decode.restore_kv_state(state)
    for cache, expected in zip(prefill._caches, state):
        np.testing.assert_array_equal(cache.tensor.data, expected)
    # Restore/reset never mutate the zero initializers.
    decode.reset_kv()
    assert all(not np.any(cache.tensor.data) for cache in prefill._caches)


@pytest.mark.parametrize("mismatch", ["count", "shape", "dtype", "policy", "rows", "ring", "oversized"])
def test_sharing_rejects_incompatible_caches_without_changing_owner(runtime, mismatch):
    shapes = [(1, 3, 2, 4), (1, 8, 2, 4)]
    outputs = [(1, 1, 2, 4)] * 2
    owner = runtime.make(shapes, outputs)
    mine = runtime.make(shapes, outputs)
    if mismatch == "count":
        mine._caches.pop()
    elif mismatch == "shape":
        mine._caches[0].initial = np.zeros((1, 4, 2, 4), np.float32)
    elif mismatch == "dtype":
        mine._caches[0].initial = mine._caches[0].initial.astype(np.float16)
    elif mismatch == "policy":
        mine = runtime.make(shapes, shapes)
    elif mismatch == "rows":
        mine._caches[0].rows_axis = 2
    elif mismatch == "ring":
        mine._caches[0].ring = False
    else:
        mine = runtime.make(shapes, [(1, 9, 2, 4)] * 2)
    original = mine._caches
    with pytest.raises(ValueError, match="Cannot share KV cache"):
        mine.share_kv_cache(owner)
    assert mine._caches is original
    assert mine._caches is not owner._caches
    assert all(not np.any(cache.tensor.data) for cache in owner._caches)


@pytest.mark.parametrize("mismatch", ["count", "shape", "dtype"])
def test_restore_rejects_incompatible_snapshot(runtime, mismatch):
    runner = runtime.make([(1, 8)], [(1, 8)])
    original = runner._caches[0].tensor
    bad_state = [] if mismatch == "count" else [
        np.zeros((1, 9) if mismatch == "shape" else (1, 8),
                 dtype="float16" if mismatch == "dtype" else "float32")
    ]
    with pytest.raises(ValueError, match="Snapshot cache"):
        runner.restore_kv_state(bad_state)
    assert runner._caches[0].tensor is original


def test_restore_allocation_failure_keeps_all_shared_tensors(runtime, monkeypatch):
    shapes = [(1, 7, 3), (1, 8, 2, 4)]
    runner = runtime.make(shapes, [shapes[0], (1, 1, 2, 4)])
    original = [cache.tensor for cache in runner._caches]

    def allocate(data):
        if data.ndim == 4:
            raise RuntimeError("allocation failed")
        return runtime.array(data)

    monkeypatch.setattr(runner, "allocate_device_array", allocate)
    with pytest.raises(RuntimeError, match="allocation failed"):
        runner.restore_kv_state([np.ones(shape, np.float32) for shape in shapes])
    assert all(cache.tensor is old for cache, old in zip(runner._caches, original))


def test_symbolic_rows_and_chunks_larger_than_ring(runtime):
    runner = runtime.make([(1, 3, 2, 4), (1, 16, 2, 4)], [(1, None, 2, 4)] * 2)
    values = np.arange(8 * 2 * 4, dtype=np.float32).reshape(1, 8, 2, 4)
    runner._update_caches([runtime.array(values), runtime.array(values)], 2)
    expected = np.zeros((1, 3, 2, 4), np.float32)
    for j in range(8):
        expected[:, (2 + j) % 3] = values[:, j]
    np.testing.assert_array_equal(runner._caches[0].tensor.data, expected)
    np.testing.assert_array_equal(runner._caches[1].tensor.data[:, 2:10], values)
