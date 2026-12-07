# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import json

import pytest

from utils.llm import DecoderOnlyLLMRunner


class RecordingRunner(DecoderOnlyLLMRunner):
    def __init__(self):
        self._batch_prefill_sizes = (1, 3, 8)
        self._max_seq_len = 64
        self._model = object()
        self.calls = []

    def tokenize(self, text):
        return []

    def _llm_tokens_step(self, model, tokens, position, **kwargs):
        self.calls.append((list(tokens), position, kwargs))
        return 123


def test_one_function_chunks_largest_first_and_only_samples_last_call():
    runner = RecordingRunner()
    token, position = runner._prefill(list(range(15)), start=2)
    assert (token, position) == (123, 17)
    assert [(len(tokens), pos) for tokens, pos, _ in runner.calls] == [(8, 2), (3, 10), (3, 13), (1, 16)]
    assert [kw['sample_next'] for _, _, kw in runner.calls] == [False, False, False, True]
    assert [kw['compute_logits'] for _, _, kw in runner.calls] == [False, False, False, True]


def test_context_failure_happens_before_execution():
    runner = RecordingRunner()
    with pytest.raises(ValueError, match='capacity'):
        runner._prefill([1, 2], start=63)
    assert runner.calls == []


@pytest.mark.parametrize("sizes", ["8", [3, 8], [1, 1, 8], [1, 0]])
def test_malformed_config_sizes_fail_before_loading(tmp_path, sizes):
    (tmp_path / "config.json").write_text(json.dumps({"batch_prefill_sizes": sizes}))
    with pytest.raises(ValueError, match="batch_prefill_sizes"):
        DecoderOnlyLLMRunner.__init__(RecordingRunner.__new__(RecordingRunner), tmp_path / "model.vmfb")
