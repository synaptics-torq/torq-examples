# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from depth_estimation.src.common import add_size_arg, load_model, resolve_model_path, resolve_sizes
from depth_estimation.src.depth import DepthRange, colorize
from utils.log import configure_logging
from utils.runtime import build_runtime_flags, cleanup_npu_after_inference, run_profile_if_requested
from utils.video import build_video_argparser, run_video_inference_loop
from utils.version import warn_if_runtime_mismatch


def make_process_fn(model, *, inset: bool = True):
    import cv2

    depth_range = DepthRange()

    def process_fn(bgr_frame):
        height, width = bgr_frame.shape[:2]
        depth = model.infer_rgb(bgr_frame[..., ::-1])
        depth_u8 = cv2.resize(depth_range.to_uint8(depth), (width, height), interpolation=cv2.INTER_LINEAR)
        # The loop writes and displays frames of the source size: the depth map fills the frame and the
        # camera picture is inset in its top-left corner.
        annotated = colorize(depth_u8, bgr=True).copy()
        if inset:
            small = cv2.resize(bgr_frame, (width // 3, height // 3), interpolation=cv2.INTER_AREA)
            annotated[: small.shape[0], : small.shape[1]] = small
            cv2.rectangle(annotated, (0, 0), (small.shape[1], small.shape[0]), (255, 255, 255), 1)
        log_str = model.describe(depth)
        return annotated, [], model.infer_time_ms, log_str

    return process_fn


def main():
    parser = build_video_argparser(
        "Run depth estimation on video, RTSP, or camera input.",
        default_json_results="depth_results.json",
        model_required=False,
        model_help="Path to the model VMFB (default: the one setup_demo.py downloads for --size)",
    )
    add_size_arg(parser)
    parser.add_argument("--depth-only", action="store_true", help="Do not inset the camera picture in the depth map")
    args = parser.parse_args()
    configure_logging("INFO")
    warn_if_runtime_mismatch()

    resolve_sizes(parser, args)
    model_path = resolve_model_path(parser, args, args.size)
    args.model = str(model_path)
    if run_profile_if_requested(args, build_runtime_flags(args.tda, args.runtime_flags)):
        return

    model = load_model(args, model_path, args.size)
    try:
        run_video_inference_loop(args, make_process_fn(model, inset=not args.depth_only), "Depth Estimation")
    finally:
        cleanup_npu_after_inference()


if __name__ == "__main__":
    main()
