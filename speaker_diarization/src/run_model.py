# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Model helper process: runs one model on many inputs.

``diarize.py`` starts this script as a separate process for each model, because:

- the models can need different Python environments. A ``.vmfb`` model needs the
  Torq runtime, and an ``.onnx`` model needs ONNX Runtime. One Python process can
  load only one Torq runtime version.
- the NPU serves one process at a time. This process ends before the next model loads.

A ``.vmfb`` model runs on the NPU. An ``.onnx`` model runs on the CPU. The log-mel
segmentation models (v7, v8) take a log-mel input; this script computes it from the audio
(``melseg.py``), so the inputs are the same as for segmentation-3.0.

Inputs, one of:
  ``--inputs x.npy``: float32 array; each row is one model input.
  ``--audio a.npy --starts s.npy``: float32 audio and int64 start offsets; each input
  is the audio from a start offset, zero-padded to the model input size.
Output (``--out``): float32 array, one row per input, with the output batch dim removed.

With ``--serve`` (for ``stream.py``), the process stays alive. It reads one float32
model input at a time from stdin, and writes the output size (int32) and the float32
output, with the batch dim removed, to stdout. It ends at the end of stdin.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from melseg import MelSegmentation, is_mel_segmentation


class OnnxModel:
    """An ONNX model on the CPU, with ONNX Runtime."""

    def __init__(self, path: str, threads: int):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.input_shape = tuple(self.input.shape)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input.name: x.astype(np.float32)})[0]


class VmfbModel:
    """A VMFB model on the NPU. With the dmabuf allocator, the inputs must be
    device arrays, so the outputs are kept on device too."""

    def __init__(self, path: str, function: str, tda: str):
        from torq.runtime import VMFBInferenceRunner
        self.device_io = tda == "dmabuf"
        self.runner = VMFBInferenceRunner(
            path,
            function=function,
            device_uri="torq://",
            runtime_flags=[f"--torq_device_allocator={tda}"],
            device_outputs=self.device_io,
        )
        self.input_shape = tuple(self.runner.inputs_info[0].shape)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = x.astype(self.runner.inputs_info[0].dtype)
        if self.device_io:
            x = self.runner.allocate_device_array(x)
        out = self.runner.infer([x])[0]
        if hasattr(out, "to_host"):
            out = out.to_host()
        # The runner reuses its output buffer: copy before the next call.
        return np.array(out, dtype=np.float32)


def open_model(path: str, function: str, threads: int, tda: str):
    """The model at ``path``. A log-mel segmentation model gets its front end
    (``melseg.MelSegmentation``), so that it takes audio as segmentation-3.0 does."""
    if Path(path).suffix == ".onnx":
        model = OnnxModel(path, threads)
    else:
        model = VmfbModel(path, function, tda)
    return MelSegmentation(model) if is_mel_segmentation(model.input_shape) else model


def load_model(args: argparse.Namespace):
    return open_model(args.model, args.function, args.threads, args.tda)


def audio_inputs(audio: np.ndarray, starts: np.ndarray, size: int):
    """The audio from each start offset, zero-padded to ``size`` samples."""
    for s in starts:
        piece = audio[s:s + size]
        yield np.pad(piece, (0, size - len(piece)))


def model_inputs(args: argparse.Namespace, size: int):
    if args.inputs:
        return np.load(args.inputs, mmap_mode="r")
    return audio_inputs(np.load(args.audio), np.load(args.starts), size)


def serve(model):
    """Answer the model inputs from stdin until it ends (see the module doc)."""
    size = int(np.prod(model.input_shape))
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    while True:
        data = stdin.read(size * 4)
        if len(data) < size * 4:
            return
        out = np.ascontiguousarray(model(np.frombuffer(data, np.float32).reshape(model.input_shape))[0],
                                   dtype=np.float32)
        stdout.write(np.int32(out.size).tobytes() + out.tobytes())
        stdout.flush()


def main(args: argparse.Namespace):
    model = load_model(args)
    if args.serve:
        serve(model)
        return
    size = int(np.prod(model.input_shape))
    t0 = time.perf_counter()
    outs = [model(np.reshape(x, model.input_shape))[0] for x in model_inputs(args, size)]
    elapsed_ms = (time.perf_counter() - t0) * 1000
    np.save(args.out, np.stack(outs))
    print(f"[{Path(args.model).name}] {len(outs)} inputs in {elapsed_ms:.0f} ms", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one model on many inputs (NPU or CPU)")
    parser.add_argument("--model",    required=True,         help="Model: .vmfb (NPU) or .onnx (CPU)")
    parser.add_argument("--inputs",   default=None,          help="Model inputs, one per row (.npy)")
    parser.add_argument("--audio",    default=None,          help="16 kHz float32 audio (.npy), with --starts")
    parser.add_argument("--starts",   default=None,          help="Input start offsets in samples (.npy)")
    parser.add_argument("--out",      default=None,          help="Model outputs, one per row (.npy)")
    parser.add_argument("--serve",    action="store_true",   help="Answer inputs from stdin until it ends (see the module doc)")
    parser.add_argument("--function", default="main_graph",  help="VMFB function (default: %(default)s)")
    parser.add_argument("--threads",  type=int, default=0,   help="ONNX Runtime threads; 0 uses all cores (default: %(default)s)")
    parser.add_argument("--tda",      choices=["cpu", "dmabuf"], default="dmabuf",
                        help="Allocator backing Torq device buffers (default: %(default)s)")
    args = parser.parse_args()
    if not args.serve and (args.out is None or
                           (args.inputs is None) == (args.audio is None or args.starts is None)):
        parser.error("give --out, and --inputs or --audio and --starts (or give --serve)")
    main(args)
