# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import logging
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LIQUID_SRC = _REPO_ROOT / "LiquidAI" / "LiquidAI-LFM2.5" / "src"
if str(_LIQUID_SRC) not in sys.path:
    sys.path.insert(0, str(_LIQUID_SRC))

from runner import LiquidStatic  # noqa: E402

# The stub numpy installed by tests/conftest.py has no array APIs; the buffer
# tests below exercise real numpy semantics and are skipped where numpy is
# only stubbed (they run for real once tests/requirements.txt is installed).
REAL_NUMPY = hasattr(np, "zeros")

F32 = "float32"
I64 = "int64"
HIDDEN = 8
KV = ((1, 2, 16, 4), F32)  # one rank-4 KV cache per layer, 2 layers
CONV = ((1, 4, 3), F32)  # one rank-3 conv state per layer, 2 layers
MASK = ((1, 16), I64)  # fixed attention mask, compiled KV window = 16


class TensorInfo:
    def __init__(self, shape, dtype):
        self.shape = list(shape)
        self.dtype = dtype


def _decode_inputs(token_shape=((1, 1, HIDDEN), F32), mask=MASK):
    return [
        TensorInfo(*token_shape),
        TensorInfo((1, 1), I64),
        *([TensorInfo(*mask)] if mask else []),
        TensorInfo(*CONV),
        TensorInfo(*KV),
        TensorInfo(*CONV),
        TensorInfo(*KV),
    ]


def _decode_outputs(primary=((1, 1, HIDDEN), F32)):
    return [
        TensorInfo(*primary),
        TensorInfo(*CONV),
        TensorInfo(*KV),
        TensorInfo(*CONV),
        TensorInfo(*KV),
    ]


class FakeBody:
    """Stands in for ManagedSelfAttnCacheRunner (decode or prefill model)."""

    model_path = "transformer.vmfb"

    def __init__(self, inputs_info, outputs_info):
        self.inputs_info = inputs_info
        self.outputs_info = outputs_info
        self.n_cache_inputs = 4
        self.infer_calls = []

    @property
    def infer_time_ms(self):
        return 0.0

    def infer(self, inputs, **kwargs):
        self.infer_calls.append((inputs, kwargs))
        return ["primary"]


def _liquid():
    runner = LiquidStatic.__new__(LiquidStatic)
    runner._batch_prefill_sizes = ()
    runner._logger = logging.getLogger("test_liquid_prefill")
    runner._cache_tokens = []
    return runner


@pytest.mark.skipif(not REAL_NUMPY, reason="requires real numpy, not the conftest stub")
class TestStepBuffers:
    def test_metadata_driven_position_dtype_and_mask_input(self):
        runner = _liquid()
        body = FakeBody(_decode_inputs(), _decode_outputs())
        runner._model = body
        runner._token_embeddings = np.zeros((4, HIDDEN), dtype=F32)
        runner._init_step_buffers()

        assert runner._pos_buf.dtype == np.dtype(I64)
        assert runner._pos_buf.shape == (1, 1)
        assert runner._emb_buf.dtype == np.dtype(F32)
        assert runner._id_buf is None
        # The fixed attention mask is built from metadata: all-ones.
        assert len(runner._extra_step_inputs) == 1
        mask = runner._extra_step_inputs[0]
        assert mask.dtype == np.dtype(I64)
        assert mask.shape == (1, 16)
        assert np.all(mask == 1)

    def test_two_input_legacy_models_get_no_extra_inputs(self):
        runner = _liquid()
        body = FakeBody(_decode_inputs(mask=None), _decode_outputs())
        runner._model = body
        runner._token_embeddings = None
        runner._init_step_buffers()

        assert runner._extra_step_inputs == []
        # No embedding LUT: the token id buffer follows input 0's metadata.
        assert runner._id_buf.dtype == np.dtype(F32)
        assert runner._id_buf.shape == (1, 1, HIDDEN)

    def test_chunk_step_feeds_token_position_and_mask(self):
        runner = _liquid()
        body = FakeBody(_decode_inputs(), _decode_outputs())
        runner._model = body
        runner._token_embeddings = np.zeros((64, HIDDEN), dtype=F32)
        runner._init_step_buffers()

        runner._batch_prefill_sizes = (1, 4)
        runner._llm_tokens_step(body, [1, 2, 3, 4], 8, compute_logits=False, sample_next=False)

        inputs, kwargs = body.infer_calls[0]
        assert kwargs == {}
        token_in, pos_in, mask_in = inputs
        assert token_in.shape == (1, 4, HIDDEN)
        assert np.array_equal(token_in[0], runner._token_embeddings[[1, 2, 3, 4]])
        assert pos_in[0, 0] == 8
        assert mask_in is runner._extra_step_inputs[0]

    def test_single_token_step_feeds_token_position_and_mask(self):
        runner = _liquid()
        body = FakeBody(_decode_inputs(), _decode_outputs())
        runner._model = body
        runner._token_embeddings = np.zeros((64, HIDDEN), dtype=F32)
        runner._init_step_buffers()
        runner._batch_prefill_sizes = ()

        runner._llm_tokens_step(body, [7], 3, compute_logits=False, sample_next=False)

        inputs, kwargs = body.infer_calls[0]
        assert len(inputs) == 3
        assert np.array_equal(inputs[0][0, 0], runner._token_embeddings[7])
        assert inputs[1][0, 0] == 3
        assert inputs[2] is runner._extra_step_inputs[0]
