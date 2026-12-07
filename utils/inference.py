# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.


import argparse
import os
import signal
import sys
from abc import abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping
from time import perf_counter_ns

import numpy as np
import numpy.typing as npt

from torq.runtime import VMFBInferenceRunner
from iree.runtime import DeviceArray, HalCommandBuffer

from utils.inference_cache import CacheBase, FullStateCache, ReadOnlyKVCache, cache_rows_axes
from utils.log import add_logging_args
from utils.terminal import InferenceStopInput

StopCheck = Callable[[], bool]


class InferenceInterrupted(Exception):
    """Raised when interactive inference is cancelled by the user."""


def _raise_if_stopped(should_stop: StopCheck | None) -> None:
    if should_stop is not None and should_stop():
        raise InferenceInterrupted


class SimpleVMFBInferenceRunner:
    """Wrapper for simple VMFB models with optional device I/O."""

    def __init__(
        self,
        model_path: str | os.PathLike,
        *,
        device_uri: str = "torq",
        function: str = "main",
        runtime_flags: list[str] | None = None,
        device_io: bool = False,
        device_outputs: bool = False,
        load_model_to_mem: bool = True,
    ):
        runner_kwargs = {
            "device_uri": device_uri,
            "function": function,
            "load_model_to_mem": load_model_to_mem,
            "device_outputs": device_outputs or device_io,
        }
        if runtime_flags:
            runner_kwargs["runtime_flags"] = runtime_flags

        self.runner = VMFBInferenceRunner(model_path, **runner_kwargs)
        self.device_io = device_io

    @property
    def infer_time_ms(self):
        return self.runner.infer_time_ms

    def prepare_input(self, input_data):
        if not self.device_io:
            return input_data
        return self.runner.allocate_device_array(input_data)

    @staticmethod
    def prepare_output(output):
        if hasattr(output, "to_host"):
            return output.to_host()
        return output

    def infer(self, input_data):
        runner_input = self.prepare_input(input_data)
        outputs = self.runner.infer([runner_input])

        if isinstance(outputs, (list, tuple)):
            if len(outputs) != 1:
                raise RuntimeError(
                    f"Expected a single output tensor from the model, but got {len(outputs)} outputs. "
                    "This runner currently supports only single-output models. "
                    "Please update the code to select the desired output tensor."
                )
            outputs = outputs[0]

        return self.prepare_output(outputs)


class BaseManagedCacheRunner(VMFBInferenceRunner):
    """Abstract base for inference runners with managed KV caches.
    """

    def __init__(
        self,
        model_path: str | os.PathLike,
        cache_start_idx: int = 1,
        **kwargs,
    ) -> None:
        kwargs["device_outputs"] = True
        super().__init__(model_path, **kwargs)

        if self.inputs_info is None or self.outputs_info is None:
            raise ValueError(
                f"Model '{model_path}' is missing input/output metadata "
                "required for KV cache management."
            )

        self._cache_start_idx = cache_start_idx

    @abstractmethod
    def reset_kv(self) -> None:
        """Reset mutable KV caches to their initial state."""
        ...

    @abstractmethod
    def save_kv_state(self):
        """Snapshot the current KV-cache state to host NumPy arrays."""
        ...

    @abstractmethod
    def restore_kv_state(self, state) -> None:
        """Restore KV caches from a previously saved snapshot."""
        ...


class ManagedSelfAttnCacheRunner(BaseManagedCacheRunner):
    """VMFBInferenceRunner with managed self-attention KV cache.

    For decoder-only architectures (e.g. Gemma, LLaMA).

    One object owns each cache's tensor and update behavior::

        CacheBase
        +-- FullStateCache         full-state replacement (also conv states)
        +-- ReadOnlyKVCache       new-row writes, ring=True for modulo slots

    Cache inputs are trailing inputs; updates start at ``cache_start_idx`` in
    outputs and follow the same cache order::

        inputs:  [tokens, position, ..., cache_0, cache_1, ...]
        outputs: [logits,           ..., update_0, update_1, ...]

    With H KV heads, D head size, global capacity 1024 and chunk size T::

        Cache layout          Input                  Output
        Legacy full-cache     [1, 2*H, 1024, D]  ->   [1, 2*H, 1024, D]
        Read-only global      [1, 1024, 2*H, D]  ->   [1, T, 2*H, D]
        Read-only ring        [1, 511, 2*H, D]   ->   [1, T, 2*H, D]

    The caller supplies absolute start position p via input ``position_idx``;
    this runner reads it, rather than maintaining its own token counter. For
    each new row j=0..T-1, writes are equivalent to (other axes omitted)::

        Legacy:  cache = update
        Global:  cache[p + j] = update[j]
        Ring:    cache[(p + j) % capacity] = update[j]

    Decode uses T=1; batched prefill uses T>1. Ring capacity W-1 comes from the
    input shape, not config. Exported attention masks must use the same modulo
    slot order. Chunks larger than a ring retain their final capacity rows. Other
    full-size states, such as conv states, replace their inputs. See
    ``utils.inference_cache`` for the shape-based classification.

    Args:
        model_path: Path to the ``.vmfb`` file.
        cache_start_idx: Index of the first cache output in the model's
            output list. Defaults to 1 ([logits, self_v0, ...]).
        position_idx: Index of the step's start position in the inputs.
    """

    def __init__(
        self,
        model_path: str | os.PathLike,
        cache_start_idx: int = 1,
        device_io: bool = False,
        position_idx: int = 1,
        **kwargs,
    ) -> None:
        self._device_io = device_io
        self._position_idx = position_idx
        super().__init__(model_path, cache_start_idx=cache_start_idx, **kwargs)

        self._n_kv = len(self.outputs_info) - self._cache_start_idx

        in_info = self.inputs_info
        cache_info = in_info[len(in_info) - self._n_kv:]
        rows_axes, self._kv_seq_len = cache_rows_axes(
            [out.shape for out in self.outputs_info[self._cache_start_idx:]],
            [cache.shape for cache in cache_info],
        )
        self._caches: list[CacheBase] = []
        for info, axis in zip(cache_info, rows_axes):
            initial = np.zeros(info.shape, dtype=np.dtype(info.dtype))
            if axis is None:
                cache = FullStateCache(initial, self.allocate_device_array)
            else:
                cache = ReadOnlyKVCache(
                    initial, self.allocate_device_array, axis,
                    ring=initial.shape[axis] < self._kv_seq_len,
                )
            self._caches.append(cache)
        if self._kv_seq_len is not None:
            self._copy_semaphore = self.device.create_semaphore(0)
            self._copies = 0

    @property
    def kv_seq_len(self) -> int | None:
        """Global context capacity for read-only KV caches, or None for full-cache outputs."""
        return self._kv_seq_len

    def _update_caches(self, outputs: list[DeviceArray], position: int) -> None:
        """Validate all outputs, apply each cache policy, then submit one copy batch."""
        if len(outputs) != len(self._caches):
            raise ValueError("Cache output count does not match managed caches")
        for cache, out in zip(self._caches, outputs):
            cache.validate_output(out.shape, position)
        cb = HalCommandBuffer(self.device) if self._kv_seq_len is not None else None
        for cache, out in zip(self._caches, outputs):
            cache.update(out, position, cb)
        if cb is not None:
            cb.end()
            self._copies += 1
            self.device.queue_execute(
                cb, [(self._copy_semaphore, self._copies - 1)], [(self._copy_semaphore, self._copies)]
            )
            self._copy_semaphore.wait(self._copies)

    @property
    def n_cache_inputs(self) -> int:
        """Number of trailing inputs that are managed caches."""
        return self._n_kv

    def _infer(self, inputs: Iterable[npt.NDArray] | Mapping[str, npt.NDArray]) -> list:
        if isinstance(inputs, Mapping):
            user_inputs = list(inputs.values())
        else:
            user_inputs = list(inputs)

        if self._device_io:
            user_inputs = [
                self.allocate_device_array(x) if isinstance(x, np.ndarray) else x
                for x in user_inputs
            ]

        position = 0
        if self._kv_seq_len is not None:
            position = int(np.asarray(user_inputs[self._position_idx]).reshape(-1)[0])
        full_inputs = user_inputs + [cache.tensor for cache in self._caches]

        results = super()._infer(full_inputs)

        self._update_caches(results[self._cache_start_idx:], position)

        return results[:self._cache_start_idx]

    def reset_kv(self) -> None:
        """Reset shared cache objects so every runner sees the new tensors."""
        for cache in self._caches:
            cache.reset()

    def save_kv_state(self) -> list[np.ndarray]:
        """Snapshot the current KV-cache state to host NumPy arrays."""
        return [cache.snapshot() for cache in self._caches]

    def restore_kv_state(self, state: list[np.ndarray]) -> None:
        """Validate and allocate a snapshot before replacing any shared tensors."""
        if len(state) != len(self._caches):
            raise ValueError("Snapshot cache count does not match managed caches")
        for cache, arr in zip(self._caches, state):
            if arr.shape != cache.initial.shape or arr.dtype != cache.initial.dtype:
                raise ValueError("Snapshot cache shape or dtype does not match managed cache")
        tensors = [self.allocate_device_array(arr) for arr in state]
        for cache, tensor in zip(self._caches, tensors):
            cache.tensor = tensor

    def share_kv_cache(self, owner: "ManagedSelfAttnCacheRunner") -> None:
        """Read/write the same cache tensors as *owner*.

        Decode and prefill have matching per-layer cache shapes and dtypes::

            prefill._caches ----+
                                +--> [cache objects] --> live device tensors
            owner._caches ------+

            prefill at p, T rows -> writes positions p .. p+T-1
            decode at p+T        -> continues from the same buffers

        The cache objects are shared, so replacing a tensor or resetting is visible to
        both runners. No host round-trip is needed between prefill and decode.
        Reject new-row outputs larger than a cache before sharing, using the
        decode model's cache policy.
        """
        if len(self._caches) != len(owner._caches):
            raise ValueError(
                f"Cannot share KV cache: model has {len(self._caches)} cache tensors, "
                f"owner has {len(owner._caches)}."
            )
        for i, (mine, theirs) in enumerate(zip(self._caches, owner._caches)):
            if mine.initial.shape != theirs.initial.shape or mine.initial.dtype != theirs.initial.dtype:
                raise ValueError("Cannot share KV cache: tensor shape or dtype mismatch")
            if type(mine) is not type(theirs) or (
                isinstance(mine, ReadOnlyKVCache)
                and (mine.rows_axis != theirs.rows_axis or mine.ring != theirs.ring)
            ):
                raise ValueError("Cannot share KV cache: update policy mismatch")
            shape = self.outputs_info[self._cache_start_idx + i].shape
            try:
                theirs.validate_output(shape)
                # Static companions were not built to mask a window inside a chunk.
                if isinstance(theirs, ReadOnlyKVCache) and theirs.ring and shape[theirs.rows_axis] > theirs.capacity:
                    raise ValueError(f"{shape[theirs.rows_axis]} new rows, capacity {theirs.capacity}")
            except ValueError as exc:
                raise ValueError(f"Cannot share KV cache: output {i}: {exc}") from exc
        self._caches = owner._caches


class ManagedEncDecCacheRunner(BaseManagedCacheRunner):
    """VMFBInferenceRunner with managed self + cross attention KV cache.

    For encoder-decoder architectures (e.g. Moonshine, Opus-MT).

    Assumes model inputs layout: [..., self_v0, self_k0, cross_v0, cross_k0, ..., cross_vN, cross_kN].

    Assumes model outputs layout: [..., self_v0, self_k0, self_v1, self_k1, ..., self_vN, self_kN].

    Args:
        model_path: Path to the ``.vmfb`` file.
        initial_cache: Cross-attn and initial self-attn cache values.
            When ``None`` (the default), caches are zero-initialised from
            the model's input metadata.
        cache_start_idx: Index of the first cache output in the model's
            output list. Defaults to 1 ([logits, self_v0, ...]).
        input_cache_start_idx: Index of the first cache input in the
            model's input list.  Defaults to *cache_start_idx*.
    """

    def __init__(
        self,
        model_path: str | os.PathLike,
        initial_cache: list[npt.NDArray | DeviceArray] | None = None,
        cache_start_idx: int = 1,
        input_cache_start_idx: int | None = None,
        device_io: bool = False,
        **kwargs,
    ) -> None:
        self._device_io = device_io
        super().__init__(model_path, cache_start_idx=cache_start_idx, **kwargs)

        self._input_cache_start: int = (
            input_cache_start_idx if input_cache_start_idx is not None
            else cache_start_idx
        )

        n_self_cache_outputs = len(self.outputs_info) - self._cache_start_idx
        if n_self_cache_outputs <= 0 or n_self_cache_outputs % 2 != 0:
            raise ValueError(
                f"Expected self-attn cache outputs (from index {cache_start_idx}) "
                f"to be a multiple of 2 (v, k per layer), "
                f"got {n_self_cache_outputs}."
            )
        self._n_layers = n_self_cache_outputs // 2

        n_cache_inputs = len(self.inputs_info) - self._input_cache_start
        if n_cache_inputs != 4 * self._n_layers:
            raise ValueError(
                f"Expected {4 * self._n_layers} interleaved cache inputs "
                f"({self._n_layers} layers * 4), got {n_cache_inputs}."
            )

        if initial_cache is not None:
            expected = 4 * self._n_layers
            if len(initial_cache) != expected:
                raise ValueError(
                    f"Expected {expected} cache tensors "
                    f"({self._n_layers} layers * 4), got {len(initial_cache)}."
                )
            initial_cache = [
                self.allocate_device_array(c) if isinstance(c, np.ndarray) else c
                for c in initial_cache
            ]
        else:
            in_info = self.inputs_info
            initial_cache = [
                self.allocate_device_array(
                    np.zeros(
                        in_info[self._input_cache_start + i].shape,
                        dtype=np.dtype(in_info[self._input_cache_start + i].dtype),
                    )
                )
                for i in range(4 * self._n_layers)
            ]
        self._self_cache: list = [None] * (2 * self._n_layers)
        self._cross_cache: list = [None] * (2 * self._n_layers)
        for layer in range(self._n_layers):
            base = layer * 4
            self._self_cache[2 * layer] = initial_cache[base]
            self._self_cache[2 * layer + 1] = initial_cache[base + 1]
            self._cross_cache[2 * layer] = initial_cache[base + 2]
            self._cross_cache[2 * layer + 1] = initial_cache[base + 3]

    def set_cache(
        self,
        interleaved_cache: list[npt.NDArray | DeviceArray],
        *,
        pad_axis: int = 2,
    ) -> None:
        """Set self and cross caches from an interleaved list.

        Self-attention caches are zero-padded along *pad_axis* when their
        shape is smaller than the model expects (e.g. a first decoder step
        producing ``[B, H, 1, D]`` while the model needs ``[B, H, L, D]``).
        """
        expected = 4 * self._n_layers
        if len(interleaved_cache) != expected:
            raise ValueError(
                f"Expected {expected} cache tensors "
                f"({self._n_layers} layers * 4), got {len(interleaved_cache)}."
            )

        in_info = self.inputs_info
        for layer in range(self._n_layers):
            base = layer * 4
            for j in range(2):  # self v, k
                c = interleaved_cache[base + j]
                if isinstance(c, DeviceArray):
                    c = c.to_host()
                else:
                    c = np.asarray(c)
                target = tuple(in_info[self._input_cache_start + base + j].shape)
                if c.shape != target:
                    padded = np.zeros(target, dtype=c.dtype)
                    slices = [slice(None)] * c.ndim
                    slices[pad_axis] = slice(0, c.shape[pad_axis])
                    padded[tuple(slices)] = c
                    c = padded
                self._self_cache[2 * layer + j] = self.allocate_device_array(c)

            for j in range(2):  # cross v, k
                c = interleaved_cache[base + 2 + j]
                if isinstance(c, DeviceArray):
                    c = c.to_host()
                else:
                    c = np.asarray(c)
                self._cross_cache[2 * layer + j] = self.allocate_device_array(c)

    def _infer(self, inputs: Iterable[npt.NDArray] | Mapping[str, npt.NDArray]) -> list:
        if isinstance(inputs, Mapping):
            user_inputs = list(inputs.values())
        else:
            user_inputs = list(inputs)
        if self._device_io:
            user_inputs = [
                self.allocate_device_array(x) if isinstance(x, np.ndarray) else x
                for x in user_inputs
            ]

        # Rebuild interleaved cache: self_v, self_k, cross_v, cross_k per layer.
        interleaved = []
        for layer in range(self._n_layers):
            interleaved.append(self._self_cache[2 * layer])
            interleaved.append(self._self_cache[2 * layer + 1])
            interleaved.append(self._cross_cache[2 * layer])
            interleaved.append(self._cross_cache[2 * layer + 1])

        full_inputs = user_inputs + interleaved

        results = super()._infer(full_inputs)

        # Outputs from cache_start_idx onward are self-attn only (2 per layer).
        n_self_outputs = 2 * self._n_layers
        for i in range(n_self_outputs):
            self._self_cache[i] = results[self._cache_start_idx + i]

        return results[:self._cache_start_idx]

    def reset_kv(self) -> None:
        """Reset self-attention caches to zeros; cross-attention is unchanged."""
        in_info = self.inputs_info
        for layer in range(self._n_layers):
            for j in range(2):  # v, k
                idx = self._input_cache_start + layer * 4 + j
                info = in_info[idx]
                z = np.zeros(info.shape, dtype=np.dtype(info.dtype))
                self._self_cache[2 * layer + j] = self.allocate_device_array(z)

    def set_cross_cache(self, cross_tensors: list[npt.NDArray | DeviceArray]) -> None:
        """Set cross-attention caches from a flat list (2 per layer: key, value).

        Typically called with encoder outputs that produce the cross-attn
        KV caches directly.
        """
        expected = 2 * self._n_layers
        if len(cross_tensors) != expected:
            raise ValueError(
                f"Expected {expected} cross-attn cache tensors "
                f"({self._n_layers} layers * 2), got {len(cross_tensors)}."
            )
        for i, c in enumerate(cross_tensors):
            if isinstance(c, np.ndarray):
                c = self.allocate_device_array(c)
            self._cross_cache[i] = c

    def save_kv_state(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Snapshot self and cross caches to host."""
        self_state = [c.to_host().copy() for c in self._self_cache]
        cross_state = [c.to_host().copy() for c in self._cross_cache]
        return self_state, cross_state

    def restore_kv_state(
        self, state: tuple[list[np.ndarray], list[np.ndarray]]
    ) -> None:
        """Restore both cache types from a previously saved snapshot."""
        self_state, cross_state = state
        self._self_cache = [self.allocate_device_array(a) for a in self_state]
        self._cross_cache = [self.allocate_device_array(a) for a in cross_state]


def _canonical_dtype(dtype):
    try:
        return np.dtype(dtype)
    except (AttributeError, TypeError, ValueError):
        return str(dtype)


def _tensor_info_summary(info) -> str:
    return f"shape={getattr(info, 'shape', None)}, dtype={getattr(info, 'dtype', None)}"


class SplitLMHeadRunner:
    """
    Adapter for split body + lm_head inference.

    *lm_head* may be a path to a ``.vmfb`` or an already-constructed
    :class:`~torq.runtime.VMFBInferenceRunner` to reuse (e.g. so a batched
    prefill body and the decode body share one compiled LM head instead of
    each loading the head module twice).
    """

    def __init__(
        self,
        body: BaseManagedCacheRunner,
        lm_head: str | os.PathLike | VMFBInferenceRunner,
        **kwargs,
    ) -> None:
        self._body = body
        self._infer_time_ms = 0.0
        if isinstance(lm_head, VMFBInferenceRunner):
            self._lm_head = lm_head
        else:
            lm_head_kwargs = {
                k: kwargs[k] for k in ("n_threads", "runtime_flags") if k in kwargs
            }
            self._lm_head = VMFBInferenceRunner(
                lm_head,
                device_outputs=True,
                **lm_head_kwargs,
            )
        self._validate_lm_head_io(
            lm_head.model_path if isinstance(lm_head, VMFBInferenceRunner) else lm_head
        )

    def _validate_lm_head_io(self, lm_head_path: str | os.PathLike) -> None:
        body_outputs = self._body.outputs_info
        lm_head_inputs = self._lm_head.inputs_info
        if not body_outputs:
            raise ValueError(
                f"Body model '{self._body.model_path}' is missing output metadata "
                "required to validate split LM head compatibility."
            )
        if not lm_head_inputs:
            raise ValueError(
                f"LM head model '{lm_head_path}' is missing input metadata "
                "required to validate split LM head compatibility."
            )

        body_hidden = body_outputs[0]
        lm_head_input = lm_head_inputs[0]
        body_shape = tuple(body_hidden.shape)
        lm_head_shape = tuple(lm_head_input.shape)
        if body_shape != lm_head_shape:
            raise ValueError(
                "Split LM head input shape does not match body output shape: "
                f"body output[0] {_tensor_info_summary(body_hidden)}, "
                f"LM head input[0] {_tensor_info_summary(lm_head_input)}."
            )

        body_dtype = _canonical_dtype(body_hidden.dtype)
        lm_head_dtype = _canonical_dtype(lm_head_input.dtype)
        if body_dtype != lm_head_dtype:
            raise ValueError(
                "Split LM head input dtype does not match body output dtype: "
                f"body output[0] {_tensor_info_summary(body_hidden)}, "
                f"LM head input[0] {_tensor_info_summary(lm_head_input)}."
            )

    @property
    def model_path(self) -> str | os.PathLike:
        return self._body.model_path

    @property
    def infer_time_ms(self) -> float:
        return self._infer_time_ms

    @property
    def inputs_info(self):
        return self._body.inputs_info

    @property
    def outputs_info(self):
        body_outputs = self._body.outputs_info
        lm_head_outputs = self._lm_head.outputs_info
        if not body_outputs or not lm_head_outputs:
            return body_outputs
        return [lm_head_outputs[0], *body_outputs[1:]]

    @property
    def device(self):
        return self._body.device

    @property
    def n_cache_inputs(self) -> int:
        return self._body.n_cache_inputs

    @property
    def kv_seq_len(self) -> int | None:
        return self._body.kv_seq_len

    def infer(
        self,
        inputs: Iterable[npt.NDArray] | Mapping[str, npt.NDArray],
        *,
        skip_lm_head: bool = False,
    ) -> list:
        start = perf_counter_ns()
        results = self._body.infer(inputs)
        if skip_lm_head:
            self._infer_time_ms = (perf_counter_ns() - start) / 1e6
            return results
        lm_out = self._lm_head.infer([results[0]])
        self._infer_time_ms = (perf_counter_ns() - start) / 1e6
        return [lm_out[0], *results[1:]]

    def allocate_device_array(self, array: npt.NDArray) -> DeviceArray:
        return self._body.allocate_device_array(array)

    def reset_kv(self) -> None:
        self._body.reset_kv()

    def save_kv_state(self):
        return self._body.save_kv_state()

    def restore_kv_state(self, state) -> None:
        self._body.restore_kv_state(state)


# ── Shared inference CLI ─────────────────────────────────────────────────────


_LLM_MODEL_HELP: str = "Path to VMFB model (default: the one setup_demo.py downloaded)"
_NO_REFRESH_HELP: str = (
    "Skip the Hugging Face check for updated models (offline/airgapped runs)"
)
_RUNTIME_FLAGS_HELP: str = (
    "[Advanced] Extra flags for the Torq runtime. "
    "Must be specified last; all remaining arguments are forwarded."
)


def add_common_inference_args(
    parser: argparse.ArgumentParser,
    *,
    with_threads: bool = True,
    with_no_refresh: bool = True,
    with_allocator: bool = True,
    tda_default: str = "dmabuf",
    device_io_default: bool = True,
    device_io_help: str | None = None,
) -> None:
    """Flags shared by the demos' inference scripts.

    Adds ``-j/--threads`` (unless *with_threads*), ``--no-refresh`` (unless
    *with_no_refresh*), a "runtime" group with ``--tda`` (default
    *tda_default*), ``--device-io`` (unless *with_allocator*) and
    ``--runtime-flags``, and the logging args.
    """
    if with_threads:
        parser.add_argument(
            "-j", "--threads", type=int,
            help="Number of cores to use for CPU execution (default: all)",
        )
    if with_no_refresh:
        parser.add_argument(
            "--no-refresh", action="store_true", default=False,
            help=_NO_REFRESH_HELP,
        )
    runtime_group = parser.add_argument_group("runtime")
    if with_allocator:
        runtime_group.add_argument(
            "--tda",
            type=str,
            choices=["cpu", "dmabuf"],
            default=tda_default,
            help="Allocator backing Torq device buffers (default: %(default)s)",
        )
        runtime_group.add_argument(
            "--device-io",
            action=argparse.BooleanOptionalAction,
            default=device_io_default,
            help=device_io_help or (
                "Preallocate inputs and keep cache outputs as device arrays "
                f"(default: {'enabled' if device_io_default else 'disabled'})"
            ),
        )
    runtime_group.add_argument(
        "--runtime-flags",
        nargs=argparse.REMAINDER,
        default=None,
        metavar="FLAG",
        help=_RUNTIME_FLAGS_HELP,
    )
    add_logging_args(parser)


def add_llm_inference_args(
    parser: argparse.ArgumentParser,
    *,
    model_help: str | None = None,
    with_lm_head: bool = True,
    with_prefill: bool = True,
    with_max_inp_len: bool = True,
    with_max_gen_tokens: bool = True,
    with_instruct: bool = True,
    with_kv_window: bool = True,
    with_sampling: bool = True,
    with_allocator: bool = True,
    with_no_refresh: bool = True,
    device_io_default: bool = True,
) -> None:
    """The standard LLM inference flag set, shared by the LLM demos.

    Adds ``-m/--model`` (optional; the demo defaults it to the model its setup
    downloaded), the LM-head and batched-prefill selection pairs, the
    sequence/generation limits, the sampling options, and
    :func:`add_common_inference_args` (threads, no-refresh, allocator, runtime
    flags, logging). Demo-specific flags are added by the caller.
    """
    add_common_inference_args(
        parser,
        with_allocator=with_allocator,
        with_no_refresh=with_no_refresh,
        device_io_default=device_io_default,
    )
    parser.add_argument(
        "-m", "--model", type=str, default=None,
        help=model_help or _LLM_MODEL_HELP,
    )
    if with_lm_head:
        lm_head_group = parser.add_mutually_exclusive_group()
        lm_head_group.add_argument(
            "--lm-head", type=str, default=None, metavar="PATH",
            help=(
                "Path to a separately compiled LM head .vmfb. "
                "Overrides sibling LM head auto-discovery."
            ),
        )
        lm_head_group.add_argument(
            "--no-lm-head", action="store_true", default=False,
            help="Disable sibling LM head auto-discovery and run only --model.",
        )
    if with_prefill:
        prefill_group = parser.add_mutually_exclusive_group()
        prefill_group.add_argument(
            "--batch-prefill-model", type=str, default=None, metavar="PATH",
            help=(
                "Path to a batched prefill .vmfb that runs complete fixed-size "
                "prompt chunks. Overrides sibling prefill model auto-discovery. "
                "Requires a split LM head (--lm-head or sibling lm_head)."
            ),
        )
        prefill_group.add_argument(
            "--no-batch-prefill-model", action="store_true", default=False,
            help=(
                "Disable sibling batched prefill model auto-discovery and prefill "
                "the prompt with single-token decode steps only."
            ),
        )
    parser.add_argument(
        "--max-seq-len", type=int, default=None,
        help="Maximum sequence length (prompt + generation); auto-detected from model if omitted",
    )
    if with_max_inp_len:
        parser.add_argument(
            "--max-inp-len", type=int,
            help="Maximum input (prompt) length in tokens; longer prompts are "
                 "truncated, shorter ones pass through unchanged",
        )
    if with_max_gen_tokens:
        parser.add_argument(
            "--max-gen-tokens", type=int, default=None,
            help="Maximum number of generated tokens per answer (default: the model's maximum sequence length)",
        )
    if with_instruct:
        parser.add_argument(
            "--instruct-model", action="store_true", default=False,
            help="Is instruct model",
        )
    inference_group = (
        parser.add_argument_group("inference")
        if with_kv_window or with_sampling
        else parser
    )
    if with_kv_window:
        inference_group.add_argument(
            "--kv-cache-window",
            type=int,
            default=2,
            metavar="N",
            help=(
                "Enable sliding-window KV cache: when the cache is full, keep the most "
                "recent N entries and discard older ones before continuing generation "
                "(default: %(default)s)"
            ),
        )
        inference_group.add_argument(
            "--no-kv-cache-window",
            action="store_true",
            default=False,
            help=(
                "Disable sliding-window KV cache behavior. "
                "Once the KV cache reaches its maximum length, no further tokens can be generated."
            ),
        )
    if with_sampling:
        inference_group.add_argument(
            "--temperature", type=float, default=0.0,
            help="Sampling temperature (0.0 = greedy) (default: %(default)s)",
        )
        inference_group.add_argument(
            "--top-p", type=float, default=1.0,
            help="Top-p (nucleus) sampling threshold (default: %(default)s)",
        )
        inference_group.add_argument(
            "--top-k", type=int, default=64,
            help="Top-k pre-filter size for sampling (default: %(default)s)",
        )


# ── Shared chat loop ─────────────────────────────────────────────────────────


YELLOW = "\033[33m"
RESET = "\033[0m"


def finish_interrupted_output(started_output: bool) -> None:
    """Print the [Interrupt] marker after a cancelled answer.

    *started_output* says whether any answer text was already printed on the
    line: a fresh ``\\r``-based clear is only safe before the first chunk.
    """
    marker = f"{YELLOW}[Interrupt]{RESET}"
    if started_output:
        sys.stdout.write(f" {marker} \n")
    else:
        sys.stdout.write("\r" + " " * 80 + f"\r{marker} \n")
    sys.stdout.flush()


def print_llm_stats(runner) -> None:
    """Print the per-answer stats line for a LLM runner.

    Uses the runner's ``last_infer_time`` (total ms), ``time_to_first_token``
    (ms) and ``generated_tokens`` — the same fields every LLM demo reports.
    """
    decode_ms = runner.last_infer_time - runner.time_to_first_token
    tps = runner.generated_tokens / decode_ms * 1000 if decode_ms > 0 else 0
    print(
        f"  ({runner.last_infer_time:.0f} ms, "
        f"TTFT: {runner.time_to_first_token:.0f} ms, "
        f"{tps:.1f} tok/s)\n"
    )


def run_chat_loop(
    run_fn: Callable[[str, StopCheck | None], str],
    stream_fn: Callable[[str, StopCheck | None], Iterator[str]],
    stats_fn: Callable[[], None],
    *,
    prompt: str = "You (type 'exit' or 'quit' to stop): ",
    thinking: str = "\033[2m[thinking...]\033[0m",
    erase_width: int = 40,
    debug: bool = False,
) -> None:
    """The interactive answer loop shared by the LLM demos.

    Prompts until EOF or 'exit'/'quit'. Each input runs one answer: streamed
    chunk-by-chunk via *stream_fn* (with the *thinking* spinner) or fully
    buffered via *run_fn* in *debug* mode. Ctrl+C/D during an answer is caught
    by :class:`InferenceStopInput` (typed while inference runs) or a plain
    KeyboardInterrupt; either way the [Interrupt] marker and *stats_fn* are
    printed and the loop continues. *stats_fn* is printed after every answer.
    """
    try:
        while True:
            try:
                inp = input(prompt).strip()
            except EOFError:
                break
            if not inp:
                continue
            if inp.lower() in ("exit", "quit"):
                break

            if debug:
                started_output = False
                try:
                    with InferenceStopInput(sys.stdin) as should_stop:
                        answer = run_fn(inp, should_stop)
                    sys.stdout.write(f"Agent: {answer}")
                    started_output = True
                except (InferenceInterrupted, KeyboardInterrupt):
                    finish_interrupted_output(started_output)
                    stats_fn()
                    continue
            else:
                sys.stdout.write(thinking)
                sys.stdout.flush()
                first = True
                started_output = False
                try:
                    with InferenceStopInput(sys.stdin) as should_stop:
                        for chunk in stream_fn(inp, should_stop):
                            if first:
                                sys.stdout.write("\r" + " " * erase_width + "\rAgent: ")
                                first = False
                                started_output = True
                            sys.stdout.write(chunk)
                            sys.stdout.flush()
                except (InferenceInterrupted, KeyboardInterrupt):
                    finish_interrupted_output(started_output)
                    stats_fn()
                    continue
            stats_fn()
    except KeyboardInterrupt:
        # A second Ctrl+C must not interrupt runtime/interpreter cleanup.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        print()
