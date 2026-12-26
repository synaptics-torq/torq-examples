# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import sys
from unittest import mock

import numpy as np
import pytest

from object_detection.src import infer
from object_detection.src.infer_video import make_process_fn


def test_output_shape_rejects_incompatible_model():
    infer.validate_output_shape(np.zeros(infer.expected_output_shape(224)), 224)
    with pytest.raises(ValueError, match=r"Output shape .* --variant, --model and --input-size"):
        infer.validate_output_shape(np.zeros(infer.expected_output_shape(320)), 224)


def test_letterbox_converts_bgr_to_signed_nchw_rgb():
    # BGR pixels: pure red at [0, 0], white at [1, 3].
    img = np.zeros((2, 4, 3), dtype=np.uint8)
    img[0, 0] = (0, 0, 255)
    img[1, 3] = (255, 255, 255)

    data, pad = infer.letterbox(img, (2, 4))

    assert data.shape == (1, 3, 2, 4)
    assert data.dtype == np.int8
    # BGR -> RGB: the red pixel is channel 0 (255 -> 127); its blue channel
    # is 0 -> -128. White maps to 127 in every channel.
    assert data[0, 0, 0, 0] == 127
    assert data[0, 1, 0, 0] == -128
    assert data[0, 2, 0, 0] == -128
    assert data[0, :, 1, 3].tolist() == [127, 127, 127]
    # An exact-size image is neither resized nor padded.
    assert pad == (0.0, 0.0)


def test_image_stops_before_decoding_incompatible_output(monkeypatch):
    runner = mock.Mock()
    runner.infer.return_value = np.zeros(infer.expected_output_shape(320), dtype=np.float32)
    runner.infer_time_ms = 1.0
    monkeypatch.setattr(
        sys, "argv", ["infer.py", "--image", "sample.jpg", "--model", "model.vmfb"]
    )
    monkeypatch.setattr(infer, "warn_if_runtime_mismatch", lambda: None)
    monkeypatch.setattr(infer, "resolve_variant_model", lambda *args: ("model.vmfb", 224))
    monkeypatch.setattr(infer, "setup_npu_and_runner", lambda *args: runner)
    monkeypatch.setattr(infer, "cleanup_npu_after_inference", lambda: None)
    monkeypatch.setattr(infer.cv2, "imread", lambda path: np.zeros((32, 32, 3), dtype=np.uint8))
    decode = mock.Mock()
    monkeypatch.setattr(infer, "decode_boxes", decode)

    with pytest.raises(ValueError, match="Output shape"):
        infer.main()
    decode.assert_not_called()


def test_video_stops_before_decoding_incompatible_output():
    runner = mock.Mock()
    runner.infer.return_value = np.zeros(infer.expected_output_shape(320), dtype=np.float32)
    process = make_process_fn(runner, {}, 224, 0.25, 0.7)

    with pytest.raises(ValueError, match="Output shape"):
        process(np.zeros((32, 32, 3), dtype=np.uint8))