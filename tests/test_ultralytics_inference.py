# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import sys
from unittest import mock

import numpy as np
import pytest

from object_detection_ultralytics.src import infer_ultralytics as infer
from object_detection_ultralytics.src.infer_video_ultralytics import make_process_fn


def test_output_shape_rejects_incompatible_model():
    infer.validate_output_shape(np.zeros(infer.expected_output_shape(224)), 224)
    with pytest.raises(ValueError, match=r"Output shape .* --variant, --model and --input-size"):
        infer.validate_output_shape(np.zeros(infer.expected_output_shape(320)), 224)


def test_image_stops_before_decoding_incompatible_output(monkeypatch):
    runner = mock.Mock()
    runner.infer.return_value = np.zeros(infer.expected_output_shape(320), dtype=np.float32)
    runner.infer_time_ms = 1.0
    monkeypatch.setattr(sys, "argv", ["infer_ultralytics.py", "--image", "sample.jpg"])
    monkeypatch.setattr(infer, "require_runtime", lambda: None)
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
