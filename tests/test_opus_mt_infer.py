# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import importlib.util
import logging
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tokenizers")

_SRC = Path(__file__).resolve().parents[1] / "opus_mt" / "src"


@pytest.fixture
def infer(monkeypatch):
    monkeypatch.syspath_prepend(str(_SRC))
    monkeypatch.delitem(sys.modules, "runner", raising=False)
    spec = importlib.util.spec_from_file_location("opus_mt_infer", _SRC / "infer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop("runner", None)


class _FakeTokenizer:
    """Token id n decodes to the word 'w<n>'."""

    def encode(self, text):
        class _Encoding:
            ids = [len(word) for word in text.split()] + [0]

        return _Encoding()

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"w{i}" for i in ids)


class _FakeRunner:
    device = "npu"
    time_to_first_token = 10.0
    last_infer_time = 40.0
    generated_tokens = 4
    source_room = 64
    output_cut = False

    def __init__(self):
        self.inputs = []

    def stream(self, token_ids):
        self.inputs.append(list(token_ids))
        yield from (7, 8, 9)


def test_split_sentences_splits_at_sentence_ends(infer):
    assert infer.split_sentences("Good morning. How are you?  Fine!") == [
        "Good morning.", "How are you?", "Fine!",
    ]
    assert infer.split_sentences("  no end mark  ") == ["no end mark"]
    assert infer.split_sentences("   ") == []


def test_translate_streams_each_sentence_and_adds_up_the_timings(infer):
    runner, emitted = _FakeRunner(), []

    stats = infer.translate("One two. Three.", runner, _FakeTokenizer(), emitted.append)

    assert len(runner.inputs) == 2  # one encoder pass per sentence
    assert stats["text"] == "w7 w8 w9 w7 w8 w9"
    assert "".join(emitted) == stats["text"]  # what was streamed is the final text
    assert stats["first_token_ms"] == 10.0  # of the first sentence only
    assert stats["total_ms"] == 80.0
    assert stats["decode_ms"] == 60.0
    assert stats["decode_tokens"] == 6


def test_choose_device_takes_enter_a_number_or_a_name(infer, capsys):
    assert infer.choose_device(["npu", "cpu"], ask=lambda _: "") == "npu"
    assert infer.choose_device(["npu", "cpu"], ask=lambda _: "2") == "cpu"
    answers = iter(["7", "cpu"])
    assert infer.choose_device(["npu", "cpu"], ask=lambda _: next(answers)) == "cpu"
    assert "Please enter a number" in capsys.readouterr().out


def test_available_devices_needs_both_models_of_a_device(infer, tmp_path):
    for name in ("encoder.vmfb", "decoder.vmfb", "encoder.onnx"):
        (tmp_path / name).touch()
    assert infer.available_devices(tmp_path) == ["npu"]
    (tmp_path / "decoder.onnx").touch()
    assert infer.available_devices(tmp_path) == ["npu", "cpu"]


class _FakeModels:
    """Decoder that emits token 5, then 6, then end-of-sentence; pad always scores highest."""

    float_dtype = np.dtype(np.float32)
    int_dtype = np.dtype(np.int64)

    def __init__(self, vocab, pad, eos):
        self._vocab, self._pad = vocab, pad
        self._script = [5, 6, eos]
        self.started, self.steps = None, []

    def start(self, token_embeddings, attention_bias):
        self.started = (token_embeddings, attention_bias)

    def step(self, token_embedding, current_len, position_embedding):
        self.steps.append((token_embedding, int(current_len[0, 0]), position_embedding))
        logits = np.zeros((1, 1, self._vocab), np.float32)
        logits[0, 0, self._script[len(self.steps) - 1]] = 5.0
        logits[0, 0, self._pad] = 9.0
        return logits


def _make_runner(infer, *, max_src=6, vocab=12, width=4, prefix_token=None):
    runner_mod = sys.modules["runner"]
    runner = object.__new__(runner_mod.OpusMTRunner)
    pad, eos = vocab - 1, 0
    runner._logger = logging.getLogger("test")
    runner.device = "cpu"
    runner.config = {
        "max_src_tokens": max_src, "max_tgt_tokens": 8, "pad_token_id": pad, "eos_token_id": eos,
        "decoder_start_token_id": pad, "attention_bias_block": -30000.0,
    }
    if prefix_token is not None:
        runner.config["target_prefix_token_id"] = prefix_token
    runner._models = _FakeModels(vocab, pad, eos)
    runner._token_embeddings = np.arange(vocab * width, dtype=np.float32).reshape(vocab, width)
    runner._position_embeddings = np.ones((8, width), np.float32)
    runner._prefix = runner._language_prefix(runner.config)
    runner._n_tokens_gen = runner._last_infer_ns = runner._time_to_first_token_ns = 0
    runner._output_cut = False
    return runner


def test_stream_pads_the_source_and_stops_at_end_of_sentence(infer):
    runner = _make_runner(infer)

    tokens = list(runner.stream([3, 4, 0]))

    assert tokens == [5, 6]  # pad is never picked, end-of-sentence is not yielded
    assert runner.generated_tokens == 3  # the end-of-sentence step counts as a step
    embeddings, bias = runner._models.started
    assert embeddings.shape == (1, 6, 4)
    assert np.array_equal(embeddings[0, 3], runner._token_embeddings[11])  # padded with the pad token
    assert bias.shape == (1, 1, 1, 6)
    assert bias[0, 0, 0].tolist() == [0, 0, 0, -30000.0, -30000.0, -30000.0]
    # each step feeds the previous token and its position
    assert [step[1] for step in runner._models.steps] == [0, 1, 2]
    assert np.array_equal(runner._models.steps[1][0], runner._token_embeddings[5].reshape(1, 1, -1))
    assert runner.time_to_first_token <= runner.last_infer_time


def test_fit_truncates_to_the_encoder_length_and_keeps_end_of_sentence(infer):
    runner = _make_runner(infer)
    assert runner.fit([1, 2, 3]) == [1, 2, 3]
    assert runner.fit([1, 2, 3, 4, 5, 6, 7, 8, 0]) == [1, 2, 3, 4, 5, 0]


def test_target_language_token_goes_first_and_counts_towards_the_length(infer):
    runner = _make_runner(infer, prefix_token=9)

    list(runner.stream([1, 2, 3, 4, 5, 6, 7, 8, 0]))

    embeddings, bias = runner._models.started
    assert np.array_equal(embeddings[0, 0], runner._token_embeddings[9])  # the language token
    assert np.array_equal(embeddings[0, 5], runner._token_embeddings[0])  # end-of-sentence kept
    assert bias[0, 0, 0].tolist() == [0, 0, 0, 0, 0, 0]
    assert runner.fit([1, 2, 3, 4, 5, 6, 7, 8, 0]) == [1, 2, 3, 4, 0]  # one slot left for the token


def test_translate_decodes_with_the_target_tokenizer_when_given(infer):
    class _Target(_FakeTokenizer):
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(f"t{i}" for i in ids)

    stats = infer.translate("One two.", _FakeRunner(), _FakeTokenizer(), None, _Target())

    assert stats["text"] == "t7 t8 t9"


def _words(text):
    return len(text.split())


def test_split_long_sentence_keeps_a_sentence_that_fits(infer):
    assert infer.split_long_sentence("one two three", _words, 5) == ["one two three"]


def test_split_long_sentence_breaks_at_clause_ends_into_even_parts(infer):
    sentence = "a b c, d e f g; h i—j k l m n, o p q r."

    parts = infer.split_long_sentence(sentence, _words, 8)

    assert parts == ["a b c, d e f g;", "h i— j k l m n,", "o p q r."]
    assert all(_words(part) <= 8 for part in parts)
    assert " ".join(parts).split() == sentence.replace("—", "— ").split()  # nothing lost


def test_split_long_sentence_splits_a_long_clause_between_words(infer):
    parts = infer.split_long_sentence("a b c d e f g h i j", _words, 4)

    assert all(_words(part) <= 4 for part in parts)
    assert " ".join(parts) == "a b c d e f g h i j"


def test_split_long_sentence_without_punctuation_gives_even_parts(infer):
    # 10 words, at most 8 per part: two parts of 5, not 8 + 2
    assert infer.split_long_sentence("a b c d e f g h i j", _words, 8) == ["a b c d e", "f g h i j"]


def test_translate_runs_every_part_of_a_sentence_longer_than_the_encoder(infer):
    runner = _FakeRunner()
    runner.source_room = 4  # the fake tokenizer yields one id per word plus end-of-sentence

    stats = infer.translate("one two three, four five six, seven eight.", runner, _FakeTokenizer())

    assert len(runner.inputs) == 3
    assert all(len(ids) <= 4 for ids in runner.inputs)
    assert stats["parts"] == 3
    assert stats["text"] == "w7 w8 w9 w7 w8 w9 w7 w8 w9"


def test_translate_reports_an_output_that_was_cut(infer):
    runner = _FakeRunner()
    runner.output_cut = True

    assert infer.translate("One.", runner, _FakeTokenizer())["cut"] is True


def test_parts_are_joined_without_a_space_after_chinese_or_japanese(infer):
    assert infer._joiner("en la nube.") == " "
    assert infer._joiner("云端。") == ""
    assert infer._joiner("した") == ""
    assert infer._joiner("했다.") == " "


def test_stream_flags_an_output_that_reaches_the_decoder_length(infer):
    cut = _make_runner(infer)
    cut.config["max_tgt_tokens"] = 2  # the fake decoder needs three steps to finish
    assert list(cut.stream([3, 4, 0])) == [5, 6]
    assert cut.output_cut is True

    complete = _make_runner(infer)
    assert list(complete.stream([3, 4, 0])) == [5, 6]
    assert complete.output_cut is False
