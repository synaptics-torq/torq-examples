# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from depth_estimation.src.common import add_cpu_args, add_size_arg, load_model, resolve_model_path
from depth_estimation.src.depth import DepthRange, colorize
from utils.log import configure_logging
from utils.runtime import cleanup_npu_after_inference
from utils.version import warn_if_runtime_mismatch


def main():
    parser = argparse.ArgumentParser(description="Estimate relative depth for an image with Depth Anything V2.")
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--model", default=None,
        help="Path to the model (.vmfb, or .onnx with --cpu; default: the one setup_demo.py downloads for --size)",
    )
    add_size_arg(parser)
    add_cpu_args(parser)
    parser.add_argument("--output", default="output_depth.png", help="Depth image to write (default: %(default)s)")
    parser.add_argument("--gray", action="store_true", help="Write a grey depth map instead of a coloured one")
    parser.add_argument("--side-by-side", action="store_true", help="Write the input next to its depth map")
    parser.add_argument("--display", action="store_true", help="Show the result on the board's display")
    parser.add_argument("--device", default="torq")
    parser.add_argument(
        "--no-refresh", action="store_true", default=False,
        help="Skip the Hugging Face check for updated models (offline/airgapped runs)",
    )
    parser.add_argument(
        "--tda", type=str, choices=["cpu", "dmabuf"], default="dmabuf",
        help="Allocator backing Torq device buffers (default: %(default)s)",
    )
    args = parser.parse_args()
    configure_logging("INFO")
    warn_if_runtime_mismatch()

    import cv2
    import numpy as np

    bgr = cv2.imread(args.image)
    if bgr is None:
        parser.error(f"could not read image '{args.image}'")

    model = load_model(args, resolve_model_path(parser, args, args.size), args.size)
    try:
        depth = model.infer_rgb(bgr[..., ::-1])
        print(f"Inference: {model.infer_time_ms:.1f} ms ({'CPU' if args.cpu else 'NPU'}, {args.size}x{args.size})")
        print(f"Relative depth: {depth.min():.3f} (far) .. {depth.max():.3f} (near)")

        depth_u8 = cv2.resize(DepthRange().to_uint8(depth), (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        out = np.repeat(depth_u8[..., None], 3, axis=-1) if args.gray else colorize(depth_u8, bgr=True)
        if args.side_by_side:
            out = np.hstack([bgr, out])
        cv2.imwrite(args.output, out)
        print(f"Depth image saved to: {args.output}")

        if args.display:
            from utils.draw import display_image_gst

            orientation = os.environ.get("ORIENTATION", "landscape")
            disp_w = int(os.environ.get("DISPLAY_WIDTH", 800 if orientation == "landscape" else 480))
            disp_h = int(os.environ.get("DISPLAY_HEIGHT", 480 if orientation == "landscape" else 800))
            display_image_gst(args.output, disp_w, disp_h)
    finally:
        if not args.cpu:
            cleanup_npu_after_inference()


if __name__ == "__main__":
    main()
