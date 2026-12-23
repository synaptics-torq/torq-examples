# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Run an Ultralytics-exported YOLO (INT8 TFLite -> Torq VMFB) on video, RTSP,
or camera input.

Video counterpart of infer.py: same Ultralytics preprocessing (letterbox to
NCHW signed pixel bytes, UINT8 minus 128) and [1, 84, N] output decode, wired
into the shared video loop from utils.video (JSON results, --output video,
live display, camera controls).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from object_detection.setup_demo import (
    download_object_detection,
    ensure_object_detection_models,
    family_for_variant,
    model_path,
    repo_dir_for,
)
from object_detection.src.infer import (
    DEFAULT_TDA,
    add_od_args,
    decode_boxes,
    letterbox,
    load_labels,
    name_detections,
    postprocess,
    resolve_variant_model,
    validate_output_shape,
)
from utils.log import configure_logging
from utils.model_setup import resolve_default_model
from utils.object_detection import annotate_frame
from utils.runtime import (
    build_runtime_flags,
    cleanup_npu_after_inference,
    run_profile_if_requested,
    setup_npu_and_runner,
)
from utils.video import build_video_argparser, run_video_inference_loop
from utils.version import warn_if_runtime_mismatch


def make_process_fn(runner, labels, input_size, conf_thresh, iou_thresh):
    def process_fn(bgr_frame):
        orig_shape = bgr_frame.shape[:2]
        input_data, pad = letterbox(bgr_frame, (input_size, input_size))
        raw = np.asarray(runner.infer(input_data), dtype=np.float32)
        validate_output_shape(raw, input_size)
        dets = postprocess(
            decode_boxes(raw, orig_shape, pad),
            orig_shape[1], orig_shape[0],
            conf_thresh, iou_thresh,
        )
        named = name_detections(dets, labels)
        annotated, frame_detections = annotate_frame(bgr_frame, named)
        log_str = " ".join(f"{lbl} {conf:.2f}" for lbl, conf, _ in named)
        return annotated, frame_detections, runner.infer_time_ms, log_str

    return process_fn


def main():
    parser = build_video_argparser(
        "Run an Ultralytics YOLO VMFB on video, RTSP, or camera input.",
        default_json_results="detection_results.json",
        model_required=False,
        model_help="Path to the model VMFB (default: the one setup_demo.py downloads for --variant)",
    )
    parser.set_defaults(tda=DEFAULT_TDA)
    parser.set_defaults(rotate=0)
    add_od_args(parser)
    args = parser.parse_args()
    configure_logging("INFO")
    warn_if_runtime_mismatch()
    # dmabuf bindings reach the NPU only through device-allocated buffers.
    args.device_io = args.device_io or args.tda == "dmabuf"

    if args.model is None:
        expected = model_path(args.variant)
        args.model = str(
            resolve_default_model(
                parser,
                lambda: expected if expected.is_file() else None,
                download=lambda: download_object_detection([family_for_variant(args.variant)]),
                no_refresh=args.no_refresh,
                message=(
                    f"default model {expected} not found; pass --model or run "
                    f"`python setup_demos.py object_detection` from torq-examples root"
                ),
            )
        )
    ensure_object_detection_models(repo_dir_for(args.model), refresh=not args.no_refresh)

    args.model, input_size = resolve_variant_model(args.variant, args.model, args.input_size)
    runtime_flags = build_runtime_flags(args.tda, args.runtime_flags)

    if run_profile_if_requested(args, runtime_flags):
        return

    labels = load_labels(args.labels)

    try:
        runner = setup_npu_and_runner(args, runtime_flags)
        run_video_inference_loop(
            args,
            make_process_fn(runner, labels, input_size, args.conf, args.iou),
            "Object Detection",
        )
    finally:
        cleanup_npu_after_inference()


if __name__ == "__main__":
    main()