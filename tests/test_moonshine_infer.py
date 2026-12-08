# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

from unittest import mock

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
pytest.importorskip("tokenizers")

from moonshine.src.infer import transcribe_wav


def test_transcribe_downmixes_and_resamples_to_the_model_rate(tmp_path):
    # A 1 s, 48 kHz stereo file: the model must still get 16 kHz mono audio.
    wav = tmp_path / "speech.wav"
    sf.write(wav, np.zeros((48000, 2), dtype=np.float32), 48000)
    runner = mock.Mock(input_freq=16000)
    runner.run.return_value = np.array([[1]])
    tokenizer = mock.Mock()
    tokenizer.decode_batch.return_value = ["hello"]

    result = transcribe_wav(wav, runner, tokenizer)

    assert runner.run.call_args.args[0].shape == (1, 16000)
    assert runner.input_freq == 16000
    assert result.text == "hello"
    assert result.audio_duration_ms == pytest.approx(1000)
