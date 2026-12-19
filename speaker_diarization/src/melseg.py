# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Front end of the log-mel segmentation models: MelResNet34 (v7) and MelFastDiaPer (v8).

The models replace segmentation-3.0. They have the same 7 powerset classes, but:

- their input is the WeSpeaker log-mel filterbank of the 10 s window, (1, 1, 80, 1024):
  25 ms Hamming window, 10 ms hop, pre-emphasis 0.97, 80 HTK mel bins (20 to 8000 Hz)
  and per-bin mean normalization over the 1000 valid frames. Frames 1000 to 1023 are 0.
- their output is (1, 512, 7) with a 20 ms frame step (``segments.MEL_GRID``). Only the
  first 500 frames are valid.

``MelSegmentation`` wraps a model. It takes the 10 s of audio, as segmentation-3.0
does, and gives the logits of the 500 valid frames.

Only NumPy is used.
"""

import numpy as np

from segments import CHUNK, MEL_GRID, SAMPLE_RATE

N_FFT         = 512
WIN_LENGTH    = 400                      # 25 ms
HOP_LENGTH    = 160                      # 10 ms
N_MELS        = 80
RAW_FRAMES    = CHUNK // HOP_LENGTH      # 1000
MEL_FRAMES    = 1024                     # the model input; frames 1000..1023 are 0
SILENCE_FLOOR = 1e-6


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(f_min: float = 20.0, f_max: float = 8000.0) -> np.ndarray:
    """Triangular HTK mel filterbank (N_MELS, N_FFT // 2 + 1), float32."""
    freqs = np.linspace(0.0, SAMPLE_RATE / 2.0, N_FFT // 2 + 1)
    hz = _mel_to_hz(np.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), N_MELS + 2))
    fb = np.zeros((N_MELS, len(freqs)), dtype=np.float32)
    for m in range(N_MELS):
        lo, mid, hi = hz[m], hz[m + 1], hz[m + 2]
        up = (freqs - lo) / max(mid - lo, 1e-12)
        down = (hi - freqs) / max(hi - mid, 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


MEL_FB  = mel_filterbank()
HAMMING = (0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(WIN_LENGTH) / (WIN_LENGTH - 1))).astype(np.float32)
FRAME_INDEX = np.arange(RAW_FRAMES)[:, None] * HOP_LENGTH + np.arange(WIN_LENGTH)[None, :]


def _frames(wav: np.ndarray) -> np.ndarray:
    """Kaldi frames (RAW_FRAMES, WIN_LENGTH): DC removal, pre-emphasis 0.97, Hamming window."""
    frames = np.pad(wav, (WIN_LENGTH // 2, WIN_LENGTH // 2))[FRAME_INDEX]
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03
    return frames * HAMMING


def wespeaker_fbank(audio: np.ndarray) -> np.ndarray:
    """10 s of 16 kHz audio (zero-padded if shorter) -> the model input (1, 1, 80, 1024)."""
    wav = np.zeros(CHUNK, dtype=np.float32)
    wav[:min(len(audio), CHUNK)] = audio[:CHUNK]
    wav -= wav.mean()
    out = np.zeros((1, 1, N_MELS, MEL_FRAMES), dtype=np.float32)
    std = float(np.sqrt(np.mean(wav * wav)))
    if std < SILENCE_FLOOR:
        return out
    spec = np.fft.rfft(_frames(wav * (1000.0 / std)), n=N_FFT, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    log_mel = np.log(np.maximum(MEL_FB @ power.T, 1.1920929e-7))
    out[0, 0, :, :RAW_FRAMES] = log_mel - log_mel.mean(axis=1, keepdims=True)
    return out


def is_mel_segmentation(input_shape: tuple) -> bool:
    """True for the input shape of the log-mel segmentation models."""
    return tuple(input_shape[-2:]) == (N_MELS, MEL_FRAMES)


class MelSegmentation:
    """A log-mel segmentation model with the input of segmentation-3.0: 10 s of audio
    in, powerset logits (1, 500, 7) out."""

    def __init__(self, model):
        self.model = model
        self.input_shape = (1, CHUNK)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.model(wespeaker_fbank(x.reshape(-1)))[:, :MEL_GRID.num_frames]
