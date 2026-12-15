# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Model selection shared by the depth estimation scripts."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from depth_estimation.setup_demo import (
    SIZES,
    default_model_path,
    download_depth_estimation,
    ensure_depth_estimation_models,
)
from depth_estimation.src.depth import DepthModel, Yolo26DepthModel
from utils.model_setup import resolve_default_model
from utils.runtime import build_runtime_flags, setup_npu_and_runner


# --variant value -> model name in setup_demo.py
VARIANTS = {"depth-anything": "small", "yolo26n": "yolo26n"}


def add_size_arg(parser: argparse.ArgumentParser, *, several: bool = False) -> None:
    parser.add_argument(
        "--variant", choices=VARIANTS, default="depth-anything",
        help="depth-anything: Depth Anything V2 Small, relative depth; yolo26n: YOLO26n-depth, faster, "
             "depth in meters (default: %(default)s)",
    )
    sizes = "; ".join(f"{variant}: {', '.join(map(str, SIZES[model]))}" for variant, model in VARIANTS.items())
    parser.add_argument(
        "--size", type=int, default=None, **({"nargs": "+"} if several else {}),
        help=f"Square model input side; larger is sharper and slower ({sizes}; default: the first one)",
    )


def resolve_sizes(parser: argparse.ArgumentParser, args) -> list[int]:
    """Check ``--size`` against the variant and fill in its default; returns the sizes without duplicates."""
    available = SIZES[VARIANTS[args.variant]]
    several = isinstance(args.size, list)
    sizes = list(dict.fromkeys(args.size if several else [args.size or available[0]]))
    for size in sizes:
        if size not in available:
            parser.error(f"--size {size}: {args.variant} comes in {', '.join(map(str, available))}")
    args.size = sizes if several else sizes[0]
    return sizes


def add_cpu_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cpu", action="store_true",
        help="Run the same model on the CPU (ONNX Runtime or LiteRT) instead of the Torq NPU",
    )
    parser.add_argument("--threads", type=int, default=None, help="CPU threads for --cpu (default: all)")


def resolve_model_path(parser: argparse.ArgumentParser, args, size: int) -> Path:
    """The ``--model`` path, or the file setup downloads for ``size`` (fetched on first use)."""
    cpu = getattr(args, "cpu", False)
    if getattr(args, "model", None):
        return Path(args.model)
    model = VARIANTS[args.variant]
    expected = default_model_path(size, cpu=cpu, model=model)
    path = resolve_default_model(
        parser,
        lambda: expected if expected.exists() else None,
        download=partial(download_depth_estimation, [model]),
        no_refresh=args.no_refresh,
        message=(
            f"default model {expected} not found; pass --model or run "
            f"`python setup_demo.py {model}` in the depth_estimation directory"
        ),
    )
    ensure_depth_estimation_models(Path(path).parent, refresh=not args.no_refresh)
    return Path(path)


def load_model(args, model_path: Path, size: int) -> DepthModel | Yolo26DepthModel:
    """Load ``model_path`` on the CPU (``--cpu``) or on the NPU (the caller restores the NPU clock afterwards)."""
    model_class = Yolo26DepthModel if args.variant == "yolo26n" else DepthModel
    if getattr(args, "cpu", False):
        return model_class(model_path, size, threads=args.threads)
    args.model = str(model_path)
    # With the dmabuf allocator, torq-runtime 2.3.0 fails to copy a host array into the model input
    # ("failed to writeXram"), so there the input is always placed in a device array.
    args.device_io = getattr(args, "device_io", False) or args.tda == "dmabuf"
    runner = setup_npu_and_runner(args, build_runtime_flags(args.tda, getattr(args, "runtime_flags", None)))
    return model_class(model_path, size, runner=runner)
