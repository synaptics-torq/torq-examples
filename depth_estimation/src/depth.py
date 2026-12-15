# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Depth models on Torq (Depth Anything V2, YOLO26n-depth): preprocessing, loading and depth-map rendering.

Both models return a map where larger is nearer, so the scripts render them the same way.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

IMAGE_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Inferno control points (RGB), interpolated to 256 entries.
_INFERNO_STOPS = np.array(
    [[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]],
    dtype=np.float32,
)


def inferno_lut() -> np.ndarray:
    """``[256, 3]`` uint8 RGB colour table, dark = far, bright = near."""
    pos = np.linspace(0, len(_INFERNO_STOPS) - 1, 256)
    lo = np.minimum(pos.astype(np.int64), len(_INFERNO_STOPS) - 2)
    frac = (pos - lo)[:, None]
    return np.round(_INFERNO_STOPS[lo] * (1 - frac) + _INFERNO_STOPS[lo + 1] * frac).astype(np.uint8)


_LUT_RGB = inferno_lut()


def preprocess(image_rgb: np.ndarray, size: int) -> np.ndarray:
    """``[H, W, 3]`` uint8 RGB -> normalized ``[1, 3, size, size]`` float32 (the image is resized to a square)."""
    if image_rgb.shape[:2] != (size, size):
        import cv2

        interpolation = cv2.INTER_AREA if min(image_rgb.shape[:2]) > size else cv2.INTER_CUBIC
        image_rgb = cv2.resize(image_rgb, (size, size), interpolation=interpolation)
    x = (image_rgb.astype(np.float32) / 255.0 - IMAGE_MEAN) / IMAGE_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


class DepthRange:
    """Maps depth to 0..255, following the scene's range slowly so a video does not flicker."""

    def __init__(self, smoothing: float = 0.7):
        self.smoothing = smoothing
        self.lo: float | None = None
        self.hi: float | None = None

    def to_uint8(self, depth: np.ndarray) -> np.ndarray:
        lo, hi = float(depth.min()), float(depth.max())
        if self.lo is None:
            self.lo, self.hi = lo, hi
        else:
            self.lo = self.smoothing * self.lo + (1 - self.smoothing) * lo
            self.hi = self.smoothing * self.hi + (1 - self.smoothing) * hi
        scaled = (depth - self.lo) / max(self.hi - self.lo, 1e-6) * 255.0
        return np.clip(scaled, 0, 255).astype(np.uint8)


def colorize(depth_u8: np.ndarray, *, bgr: bool = False) -> np.ndarray:
    """``[H, W]`` uint8 depth -> ``[H, W, 3]`` uint8 inferno image (RGB, or BGR for OpenCV)."""
    color = _LUT_RGB[depth_u8]
    return color[..., ::-1] if bgr else color


class DepthModel:
    """A fixed-size Depth Anything model on the Torq NPU (``.vmfb``) or the CPU (``.onnx``)."""

    def __init__(self, model_path: str | Path, size: int, *, runner=None, threads: int | None = None):
        self.size = size
        self.infer_time_ms = 0.0
        self._runner = runner
        self._session = None
        if runner is None:
            if Path(model_path).suffix != ".onnx":
                raise ValueError("A .vmfb model needs a Torq runner; only .onnx models run without one")
            import onnxruntime as ort

            options = ort.SessionOptions()
            if threads:
                options.intra_op_num_threads = threads
            self._session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
            self._input_name = self._session.get_inputs()[0].name

    def infer(self, pixel_values: np.ndarray) -> np.ndarray:
        """Normalized ``[1, 3, S, S]`` float32 -> ``[S, S]`` float32 relative depth (larger = nearer)."""
        if self._session is not None:
            start = time.perf_counter()
            out = self._session.run(None, {self._input_name: pixel_values})[0]
            self.infer_time_ms = (time.perf_counter() - start) * 1e3
        else:
            import ml_dtypes

            # The NPU build takes and returns bf16.
            out = np.asarray(self._runner.infer(pixel_values.astype(ml_dtypes.bfloat16)))
            if out.dtype.kind == "V":
                out = out.view(ml_dtypes.bfloat16)
            self.infer_time_ms = self._runner.infer_time_ms
        return out.astype(np.float32).reshape(self.size, self.size)

    def preprocess(self, image_rgb: np.ndarray) -> np.ndarray:
        return preprocess(image_rgb, self.size)

    def infer_rgb(self, image_rgb: np.ndarray) -> np.ndarray:
        return self.infer(self.preprocess(image_rgb))

    @staticmethod
    def describe(depth: np.ndarray) -> str:
        return f"Relative depth: {depth.min():.3f} (far) .. {depth.max():.3f} (near)"


class Yolo26DepthModel:
    """YOLO26n-depth (int8) on the Torq NPU (``.vmfb``) or the CPU (``.tflite``).

    The model returns the log of the depth in meters at a quarter of its input size. The ``.json`` file next
    to it has the quantization parameters and the depth calibration.
    """

    LOG_DEPTH_RANGE = (-4.0, 5.0)

    def __init__(self, model_path: str | Path, size: int, *, runner=None, threads: int | None = None):
        info = json.loads(Path(model_path).with_suffix(".json").read_text())
        if info["input_size"] != size:
            raise ValueError(f"{model_path} takes {info['input_size']}x{info['input_size']} images, not {size}x{size}")
        self.size = size
        self.infer_time_ms = 0.0
        self._output_size = info["output_size"]
        # The output has 256 values: look up the (negated) log depth of each, indexed by value + 128.
        log_depth = (np.arange(-128, 128, dtype=np.float32) - info["output_zero_point"]) * info["output_scale"]
        log_depth = np.clip(log_depth, *self.LOG_DEPTH_RANGE) * info["calibration_a"] + info["calibration_b"]
        self._nearness = -log_depth.astype(np.float32)
        self._runner = runner
        self._interpreter = None
        if runner is None:
            if Path(model_path).suffix != ".tflite":
                raise ValueError("A .vmfb model needs a Torq runner; only .tflite models run without one")
            from ai_edge_litert.interpreter import Interpreter

            self._interpreter = Interpreter(str(model_path), num_threads=threads or os.cpu_count())
            self._interpreter.allocate_tensors()
            self._input_index = self._interpreter.get_input_details()[0]["index"]
            self._output_index = self._interpreter.get_output_details()[0]["index"]

    def preprocess(self, image_rgb: np.ndarray) -> np.ndarray:
        """``[H, W, 3]`` uint8 RGB -> ``[1, size, size, 3]`` int8, stretched to a square as in training."""
        if image_rgb.shape[:2] != (self.size, self.size):
            import cv2

            image_rgb = cv2.resize(image_rgb, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        # Input scale 1/255, zero point -128: flipping the top bit subtracts 128.
        return (np.ascontiguousarray(image_rgb) ^ np.uint8(0x80)).view(np.int8)[None]

    def infer(self, pixels: np.ndarray) -> np.ndarray:
        """int8 image -> ``[size / 4, size / 4]`` float32, minus the log of the depth in meters."""
        if self._interpreter is not None:
            start = time.perf_counter()
            self._interpreter.set_tensor(self._input_index, pixels)
            self._interpreter.invoke()
            out = self._interpreter.get_tensor(self._output_index)
            self.infer_time_ms = (time.perf_counter() - start) * 1e3
        else:
            out = np.asarray(self._runner.infer(pixels))
            self.infer_time_ms = self._runner.infer_time_ms
        return self._nearness[out.reshape(self._output_size, self._output_size).astype(np.int16) + 128]

    def infer_rgb(self, image_rgb: np.ndarray) -> np.ndarray:
        return self.infer(self.preprocess(image_rgb))

    @staticmethod
    def describe(depth: np.ndarray) -> str:
        return f"Depth: {np.exp(-depth.max()):.2f} m (near) .. {np.exp(-depth.min()):.2f} m (far)"
