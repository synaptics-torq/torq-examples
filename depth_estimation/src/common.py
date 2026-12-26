# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Model selection shared by the depth estimation scripts."""

from __future__ import annotations

import argparse
from pathlib import Path

from depth_estimation.setup_demo import (
    DEFAULT_SIZE,
    SIZES,
    default_model_path,
    download_depth_estimation,
    ensure_depth_estimation_models,
)
from depth_estimation.src.depth import DepthModel
from utils.model_setup import resolve_default_model
from utils.runtime import build_runtime_flags, setup_npu_and_runner


def add_size_arg(parser: argparse.ArgumentParser, *, several: bool = False) -> None:
    parser.add_argument(
        "--size", type=int, choices=SIZES, default=[DEFAULT_SIZE] if several else DEFAULT_SIZE,
        **({"nargs": "+"} if several else {}),
        help="Square model input side; larger is sharper and slower (default: %(default)s)",
    )


def add_cpu_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cpu", action="store_true",
        help="Run the same graph with ONNX Runtime on the CPU instead of the Torq NPU",
    )
    parser.add_argument("--threads", type=int, default=None, help="CPU threads for --cpu (default: all)")


def resolve_model_path(parser: argparse.ArgumentParser, args, size: int) -> Path:
    """The ``--model`` path, or the file setup downloads for ``size`` (fetched on first use)."""
    cpu = getattr(args, "cpu", False)
    if getattr(args, "model", None):
        return Path(args.model)
    expected = default_model_path(size, cpu=cpu)
    path = resolve_default_model(
        parser,
        lambda: expected if expected.exists() else None,
        download=download_depth_estimation,
        no_refresh=args.no_refresh,
        message=(
            f"default model {expected} not found; pass --model or run "
            f"`python setup_demos.py depth_estimation` from torq-examples root"
        ),
    )
    ensure_depth_estimation_models(Path(path).parent, refresh=not args.no_refresh)
    return Path(path)


def load_model(args, model_path: Path, size: int) -> DepthModel:
    """Load ``model_path`` on the CPU (``--cpu``) or on the NPU (the caller restores the NPU clock afterwards)."""
    if getattr(args, "cpu", False):
        return DepthModel(model_path, size, threads=args.threads)
    args.model = str(model_path)
    # The model takes a bf16 image: with the dmabuf allocator, torq-runtime 2.3.0 fails to copy a host
    # array into it ("failed to writeXram"), so there the input is always placed in a device array.
    args.device_io = getattr(args, "device_io", False) or args.tda == "dmabuf"
    runner = setup_npu_and_runner(args, build_runtime_flags(args.tda, getattr(args, "runtime_flags", None)))
    return DepthModel(model_path, size, runner=runner)
