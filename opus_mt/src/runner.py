# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter_ns
from typing import Final

import numpy as np

CONFIG_FILE: Final[str] = "opus_mt.json"
NPU_FILES: Final[tuple[str, ...]] = ("encoder.vmfb", "decoder.vmfb")
CPU_FILES: Final[tuple[str, ...]] = ("encoder.onnx", "decoder.onnx")

# Decoder inputs: [token_embedding, current_len, position_embedding, encoder_attention_bias, *cache]
_DECODER_CACHE_INPUT_START: Final[int] = 4


def _load_table(path: Path) -> np.ndarray:
    """Load an embedding table stored as bf16 (numpy saves it as 2-byte void)."""
    arr = np.load(path)
    if arr.dtype.kind == "V":
        import ml_dtypes

        arr = arr.view(ml_dtypes.bfloat16)
    return arr


def _to_host(value) -> np.ndarray:
    arr = np.asarray(value.to_host() if hasattr(value, "to_host") else value)
    if arr.dtype.kind == "V":
        import ml_dtypes

        arr = arr.view(ml_dtypes.bfloat16)
    return arr


class _NpuModels:
    """encoder.vmfb + decoder.vmfb on the Torq NPU; the decoder caches stay on the device."""

    def __init__(self, model_dir: Path, *, n_threads, runtime_flags, device_io: bool):
        from torq.runtime import VMFBInferenceRunner

        from utils.inference import ManagedEncDecCacheRunner

        rk: dict = dict(n_threads=n_threads, runtime_flags=runtime_flags)
        self._device_io = device_io
        self._encoder = VMFBInferenceRunner(
            model_dir / "encoder.vmfb", device_outputs=device_io, **rk
        )
        self._decoder = ManagedEncDecCacheRunner(
            model_dir / "decoder.vmfb",
            input_cache_start_idx=_DECODER_CACHE_INPUT_START,
            cache_start_idx=1,  # [logits, *self_cache]
            device_io=device_io,
            **rk,
        )
        dec_info = self._decoder.inputs_info
        self.float_dtype = np.dtype(dec_info[0].dtype)
        self.int_dtype = np.dtype(dec_info[1].dtype)
        self._cross_dtype = np.dtype(dec_info[_DECODER_CACHE_INPUT_START + 2].dtype)
        self._bias = None

    def start(self, token_embeddings: np.ndarray, attention_bias: np.ndarray) -> None:
        inputs = [token_embeddings, attention_bias]
        if self._device_io:
            inputs = [self._encoder.allocate_device_array(x) for x in inputs]
        cross = [
            c if hasattr(c, "to_host") else np.asarray(c).astype(self._cross_dtype, copy=False)
            for c in self._encoder.infer(inputs)
        ]
        self._decoder.reset_kv()
        self._decoder.set_cross_cache(cross)
        self._bias = attention_bias

    def step(
        self, token_embedding: np.ndarray, current_len: np.ndarray, position_embedding: np.ndarray
    ) -> np.ndarray:
        [logits] = self._decoder.infer(
            [token_embedding, current_len, position_embedding, self._bias]
        )
        return _to_host(logits)


class _CpuModels:
    """The same two graphs (encoder.onnx + decoder.onnx) in ONNX Runtime on the CPU."""

    float_dtype = np.dtype(np.float32)
    int_dtype = np.dtype(np.int64)

    def __init__(self, model_dir: Path, *, n_threads):
        import onnxruntime as ort

        options = ort.SessionOptions()
        if n_threads:
            options.intra_op_num_threads = n_threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        providers = ["CPUExecutionProvider"]
        self._encoder = ort.InferenceSession(str(model_dir / "encoder.onnx"), options, providers=providers)
        self._decoder = ort.InferenceSession(str(model_dir / "decoder.onnx"), options, providers=providers)
        self._encoder_inputs = [i.name for i in self._encoder.get_inputs()]
        self._decoder_inputs = [(i.name, tuple(i.shape)) for i in self._decoder.get_inputs()]
        encoder_outputs = [o.name for o in self._encoder.get_outputs()]
        decoder_outputs = [o.name for o in self._decoder.get_outputs()]
        # outputs are named present.*; the decoder reads them back as past_key_values.*
        self._cross_names = [n.replace("present", "past_key_values") for n in encoder_outputs]
        self._self_names = [n.replace("present", "past_key_values") for n in decoder_outputs[1:]]
        self._state: dict[str, np.ndarray] = {}

    def start(self, token_embeddings: np.ndarray, attention_bias: np.ndarray) -> None:
        cross = self._encoder.run(None, dict(zip(self._encoder_inputs, [token_embeddings, attention_bias])))
        self._state = dict(zip(self._cross_names, cross))
        for name, shape in self._decoder_inputs:
            if name in self._self_names:
                self._state[name] = np.zeros(shape, np.float32)
        self._state[self._decoder_inputs[3][0]] = attention_bias

    def step(
        self, token_embedding: np.ndarray, current_len: np.ndarray, position_embedding: np.ndarray
    ) -> np.ndarray:
        for (name, _), value in zip(self._decoder_inputs[:3], (token_embedding, current_len, position_embedding)):
            self._state[name] = value
        out = self._decoder.run(None, {name: self._state[name] for name, _ in self._decoder_inputs})
        self._state.update(zip(self._self_names, out[1:]))
        return out[0]


class OpusMTRunner:
    """OPUS-MT (MarianMT) translation: a static encoder and a cached decoder step, greedy decoding.

    ``device="npu"`` runs ``encoder.vmfb`` / ``decoder.vmfb`` on the Torq NPU, ``device="cpu"``
    runs ``encoder.onnx`` / ``decoder.onnx`` (the same graphs) in ONNX Runtime. The model
    directory also holds ``token_embeddings.npy``, ``position_embeddings.npy`` and
    ``opus_mt.json``; the embedding lookups and the token pick run on the host. A model that
    translates into several languages names its target in ``opus_mt.json``
    (``target_prefix_token_id``); that token is put in front of every sentence.
    """

    def __init__(
        self,
        model_dir: str | os.PathLike,
        device: str = "npu",
        *,
        n_threads: int | None = None,
        runtime_flags: list[str] | None = None,
        device_io: bool = False,
    ):
        if device not in ("npu", "cpu"):
            raise ValueError(f"device must be 'npu' or 'cpu', got '{device}'")
        self._logger = logging.getLogger(self.__class__.__name__)
        model_dir = Path(model_dir)
        for name in (CONFIG_FILE, *(NPU_FILES if device == "npu" else CPU_FILES)):
            if not (model_dir / name).is_file():
                raise ValueError(f"Missing required file '{name}' in {model_dir}")
        self.device = device
        self.config: dict = json.loads((model_dir / CONFIG_FILE).read_text())
        if device == "npu":
            self._models = _NpuModels(
                model_dir, n_threads=n_threads, runtime_flags=runtime_flags, device_io=device_io
            )
        else:
            self._models = _CpuModels(model_dir, n_threads=n_threads)
        float_dtype = self._models.float_dtype
        self._token_embeddings = _load_table(model_dir / "token_embeddings.npy").astype(float_dtype, copy=False)
        self._position_embeddings = _load_table(model_dir / "position_embeddings.npy").astype(float_dtype, copy=False)
        self._prefix: list[int] = self._language_prefix(self.config)
        self._n_tokens_gen: int = 0
        self._output_cut: bool = False
        self._last_infer_ns: int = 0
        self._time_to_first_token_ns: int = 0
        self._logger.info("Loaded OPUS-MT models from '%s' (%s)", model_dir, device)

    @staticmethod
    def _language_prefix(config: dict) -> list[int]:
        """Multi-target models (e.g. English to Chinese) expect a target-language token first."""
        token_id = config.get("target_prefix_token_id")
        return [] if token_id is None else [int(token_id)]

    @property
    def max_src_tokens(self) -> int:
        return int(self.config["max_src_tokens"])

    @property
    def eos_token_id(self) -> int:
        return int(self.config["eos_token_id"])

    @property
    def last_infer_time(self) -> float:
        """Total time of the last translation, in milliseconds."""
        return self._last_infer_ns / 1e6

    @property
    def time_to_first_token(self) -> float:
        """Encoder + first decoder step of the last translation, in milliseconds."""
        return self._time_to_first_token_ns / 1e6

    @property
    def generated_tokens(self) -> int:
        """Decoder steps of the last translation (the end-of-sentence step included)."""
        return self._n_tokens_gen

    @property
    def source_room(self) -> int:
        """Source tokens (end-of-sentence included) that fit in one encoder pass."""
        return self.max_src_tokens - len(self._prefix)

    @property
    def output_cut(self) -> bool:
        """True when the last translation reached the decoder length before the end of the sentence."""
        return self._output_cut

    def fit(self, token_ids: list[int]) -> list[int]:
        """Truncate a tokenized sentence to the encoder length, keeping the end-of-sentence token."""
        limit = self.source_room
        if len(token_ids) > limit:
            self._logger.debug("Truncating input from %d to %d tokens", len(token_ids), limit)
            token_ids = token_ids[: limit - 1] + [self.eos_token_id]
        return token_ids

    def stream(self, token_ids: list[int], *, max_tokens: int | None = None) -> Iterator[int]:
        """Translate one tokenized sentence; yield each target token id as it is decoded."""
        cfg, models = self.config, self._models
        pad, eos = int(cfg["pad_token_id"]), self.eos_token_id
        limit = self.max_src_tokens
        max_tokens = min(max_tokens or int(cfg["max_tgt_tokens"]), int(cfg["max_tgt_tokens"]))
        self._n_tokens_gen = 0
        self._output_cut = False
        start_ns = perf_counter_ns()

        token_ids = self._prefix + self.fit(list(token_ids))
        n = len(token_ids)
        bias = np.full((1, 1, 1, limit), cfg["attention_bias_block"], np.float32)
        bias[..., :n] = 0
        bias = bias.astype(models.float_dtype)
        models.start(self._token_embeddings[token_ids + [pad] * (limit - n)][None], bias)

        token = int(cfg["decoder_start_token_id"])
        for i in range(max_tokens):
            logits = models.step(
                self._token_embeddings[token].reshape(1, 1, -1),
                np.array([[i]], models.int_dtype),
                self._position_embeddings[i].reshape(1, -1),
            )
            logits = np.asarray(logits, np.float32).reshape(-1)
            logits[pad] = -np.inf
            token = int(logits.argmax())
            self._n_tokens_gen += 1
            if i == 0:
                self._time_to_first_token_ns = perf_counter_ns() - start_ns
            self._last_infer_ns = perf_counter_ns() - start_ns
            if token == eos:
                break
            yield token
        else:
            self._output_cut = True
        self._last_infer_ns = perf_counter_ns() - start_ns
