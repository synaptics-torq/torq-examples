# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import sys
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pose_estimation.setup_demo import (
    download_pose_estimation,
    ensure_pose_estimation_models,
    local_pose_model_path,
)
from pose_estimation.src.gesture_radio import GestureRecognizer, GstAudio, RadioPlayer
from pose_estimation.src.radio_dashboard import RadioDashboard
from utils.runtime import (
    build_runtime_flags,
    cleanup_npu_after_inference,
    run_profile_if_requested,
    setup_npu_and_runner,
)
from utils.video import build_video_argparser, run_video_inference_loop
from utils.pose_estimation import (
    annotate_pose_frame,
    dequantize_out,
    postprocess_pose,
    preprocess_frame_cv,
)
from utils.log import configure_logging
from utils.model_setup import resolve_default_model
from utils.version import warn_if_runtime_mismatch


def make_process_fn(runner, radio=None, keypoint_confidence_threshold=0.02, *, dashboard=None):
    recognizer = (
        GestureRecognizer(keypoint_confidence_threshold)
        if radio is not None else None
    )
    last_action = ""

    def process_fn(bgr_frame, *, frame_info=None):
        nonlocal last_action
        input_data, pad_info, orig_shape = preprocess_frame_cv(bgr_frame)
        raw_out = runner.infer(input_data)
        outputs = dequantize_out(raw_out, 0.0056150914169847965, -117)
        detections = postprocess_pose(outputs, orig_shape, pad_info)
        annotated, frame_detections = annotate_pose_frame(bgr_frame, detections)
        log_str = f"Poses: {len(detections)}"
        if radio is not None:
            import cv2

            radio.poll()
            action = recognizer.update(detections, frame_info, bgr_frame.shape[1])
            if action is not None:
                radio.apply(action)
                last_action = action
            hint = "Show one person"
            if len(detections) == 1:
                if not recognizer.pose_valid:
                    hint = "Keep shoulders, hips and wrists visible"
                else:
                    hint = "Gesture ready" if recognizer.armed else "Lower both wrists to hips to arm"
            status = f"{radio.label} | {last_action or 'No command'}"
            if dashboard is not None:
                dashboard.update(
                    volume=radio.volume, track=Path(radio.tracks[radio.index]).name,
                    action=last_action or "No command", hint=hint,
                )
            for y, line in ((25, status), (48, hint)):
                cv2.putText(annotated, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(annotated, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (255, 255, 255), 1, cv2.LINE_AA)
            log_str += f" | {status} | {hint}"
        return annotated, frame_detections, runner.infer_time_ms, log_str
    return process_fn


def main():
    parser = build_video_argparser(
        "Run YOLOv8 Pose estimation on video, RTSP, or camera input.",
        default_json_results="pose_results.json",
        model_required=False,
        model_help="Path to the model VMFB (default: the one setup_demo.py downloaded)",
    )
    parser.add_argument("--gesture-control", action="store_true", help="Enable the gesture radio")
    parser.add_argument("--radio-ui-port", type=int, metavar="PORT",
                        help="Serve a local browser dashboard instead of printing per-frame status")
    parser.add_argument("--radio-track", action="append", type=Path, default=[],
                        help="Local audio file; repeat for a playlist. Omit for silent placeholder tracks.")
    parser.add_argument(
        "--gesture-keypoint-confidence", type=float, default=0.02,
        help="Minimum required keypoint confidence for gesture mode (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.radio_ui_port is not None:
        if not args.gesture_control:
            parser.error("--radio-ui-port requires --gesture-control")
        if not 1 <= args.radio_ui_port <= 65535:
            parser.error("--radio-ui-port must be between 1 and 65535")
    if args.radio_track and not args.gesture_control:
        parser.error("--radio-track requires --gesture-control")
    if args.gesture_control and args.raw_yuyv:
        parser.error("--gesture-control does not support --raw-yuyv")
    if args.gesture_control and args.profile:
        parser.error("--gesture-control cannot be combined with --profile")
    if not 0.0 <= args.gesture_keypoint_confidence <= 1.0:
        parser.error("--gesture-keypoint-confidence must be between 0 and 1")
    for track in args.radio_track:
        if not track.is_file():
            parser.error(f"not a local audio file: {track}")
    configure_logging("INFO")
    warn_if_runtime_mismatch()

    if args.model is None:
        args.model = str(
            resolve_default_model(
                parser,
                local_pose_model_path,
                download=download_pose_estimation,
                no_refresh=args.no_refresh,
                message=(
                    "no local pose model found; pass --model or run "
                    "`python setup_demos.py pose_estimation` from torq-examples root"
                ),
            )
        )

    ensure_pose_estimation_models(Path(args.model).parent, refresh=not args.no_refresh)
    runtime_flags = build_runtime_flags(args.tda, args.runtime_flags)

    if run_profile_if_requested(args, runtime_flags):
        return

    radio = None
    try:
        runner = setup_npu_and_runner(args, runtime_flags)
        if args.gesture_control:
            radio = RadioPlayer(args.radio_track, GstAudio() if args.radio_track else None)
            radio.start()
        ui = RadioDashboard(args.radio_ui_port) if args.radio_ui_port is not None else nullcontext()
        with ui as dashboard:
            if dashboard is not None:
                print(f"Radio dashboard listening on board loopback port {dashboard.port}.", flush=True)
            run_video_inference_loop(
                args, make_process_fn(runner, radio, args.gesture_keypoint_confidence, dashboard=dashboard),
                "Gesture Radio" if radio is not None else "Pose Estimation",
                fresh_frames=radio is not None,
                print_frame_status=dashboard is None,
            )
    finally:
        try:
            if radio is not None:
                radio.close()
        finally:
            cleanup_npu_after_inference()


if __name__ == "__main__":
    main()
