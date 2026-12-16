# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import argparse
import json
from types import SimpleNamespace

import pytest

from utils.inference import add_llm_inference_args
from utils.llm import DecoderOnlyLLMRunner
from utils.llm import _batch_prefill_sizes_from_model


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


@pytest.mark.parametrize("sizes", [(), (1,), (1, 3, 8)])
def test_context_failure_happens_before_execution(sizes):
    runner = RecordingRunner()
    runner._batch_prefill_sizes = sizes
    with pytest.raises(ValueError, match='capacity'):
        runner._prefill([1, 2], start=63)
    assert runner.calls == []


def test_dynamic_decoder_requires_batch_size_reflection():
    runner = RecordingRunner()
    runner._model = SimpleNamespace(
        model_path="transformer.vmfb",
        inputs_info=[SimpleNamespace(shape=(1, None, 8))],
    )
    runner._batch_prefill_sizes = ()
    with pytest.raises(ValueError, match="missing torq.batch_sizes"):
        runner._validate_decode_model()


@pytest.mark.parametrize("sizes", ["8", [3, 8], [1, 1, 8], [1, 0]])
def test_malformed_reflection_sizes_fail(sizes):
    invoker = SimpleNamespace(vm_function=SimpleNamespace(reflection={"torq.batch_sizes": sizes}))
    with pytest.raises(ValueError, match="torq.batch_sizes"):
        _batch_prefill_sizes_from_model(SimpleNamespace(_invoker=invoker), False)


@pytest.mark.parametrize("flag", [None, "--no-batch-prefill"])
def test_reflection_batch_sizes_without_reloading(tmp_path, monkeypatch, flag):
    parser = argparse.ArgumentParser()
    add_llm_inference_args(parser)
    args = parser.parse_args([flag] if flag else [])
    model_path = tmp_path / "model.vmfb"
    (tmp_path / "config.json").write_text(json.dumps({
        "batch_prefill_sizes": [1, 8],
        "bos_token_id": 1,
        "eos_token_id": 2,
    }))
    assert _batch_prefill_sizes_from_model(SimpleNamespace(), False) == ()
    (tmp_path / "transformer_prefill.vmfb").touch()
    loads = []

    class FakeManagedRunner:
        def __init__(self, path, **kwargs):
            loads.append(path)
            self.model_path = path
            self._invoker = SimpleNamespace(
                vm_function=SimpleNamespace(
                    reflection={"torq.batch_sizes": "1,3,8"}
                )
            )

    monkeypatch.setattr("utils.llm.ManagedSelfAttnCacheRunner", FakeManagedRunner)
    runner = RecordingRunner()
    runner._validate_decode_model = lambda: None
    runner._query_model_seq_len = lambda: 64
    monkeypatch.setattr(
        "utils.llm.Tokenizer.from_file",
        lambda path: (_ for _ in ()).throw(StopIteration),
    )
    with pytest.raises(StopIteration):
        DecoderOnlyLLMRunner.__init__(runner, model_path, disable_prefill=args.no_batch_prefill)

    assert runner._batch_prefill_sizes == ((1,) if flag else (1, 3, 8))
    assert loads == [model_path]
    runner._prefill([1, 2, 3, 4])
    assert [len(tokens) for tokens, _, _ in runner.calls] == ([1, 1, 1, 1] if flag else [3, 1])


def test_fixed_size_prefill_vmfb_cannot_be_used_as_decoder():
    runner = RecordingRunner()
    runner._model = SimpleNamespace(
        model_path="transformer_prefill.vmfb",
        inputs_info=[SimpleNamespace(shape=(1, 64, 8))],
    )
    with pytest.raises(ValueError, match="fixed-size prefill models"):
        runner._validate_decode_model()
