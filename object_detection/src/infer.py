# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Run an Ultralytics-exported YOLO (INT8 TFLite -> Torq VMFB) on an image.

This model is an Ultralytics LiteRT export compiled with
--torq-eliminate-input-quantize-prefix, so preprocessing is plain letterbox to
NCHW signed pixel bytes (UINT8 minus 128) and the raw output [1, 84, N] already
holds normalized boxes and sigmoid scores (no dequantization step). Decode/NMS
logic mirrors torq-compiler's tests/models/test_tflite_yolo_ultralytics_od.py
(v3.0.0b3).
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from object_detection.setup_demo import (
    VARIANTS,
    download_object_detection,
    ensure_object_detection_models,
    family_for_variant,
    model_path,
    repo_dir_for,
)
from utils.draw import display_image_gst
from utils.log import configure_logging
from utils.model_setup import resolve_default_model
from utils.object_detection import annotate_frame
from utils.runtime import build_runtime_flags, cleanup_npu_after_inference, setup_npu_and_runner
from utils.version import warn_if_runtime_mismatch

CONF_THRESH = 0.25
IOU_THRESH = 0.7
MAX_DET = 300
# Matches the other demos: dmabuf with device-backed I/O (coupled in main()).
DEFAULT_TDA = "dmabuf"

# All variants share the FP32 [1, 84, N] head; N scales with input size.
MODEL_VARIANTS = {
    variant.removesuffix("-int8"): int(variant.rsplit("-", 2)[-2])
    for variants in VARIANTS.values() for variant in variants
}
DEFAULT_VARIANT = "yolov8n-224"


def add_od_args(parser):
    parser.add_argument("--variant", choices=sorted(MODEL_VARIANTS), default=DEFAULT_VARIANT,
                        help="Model export to run (default: %(default)s)")
    parser.add_argument("--labels", help="COCO labels.json for class names (optional)")
    parser.add_argument("--input-size", type=int,
                        help="Letterbox size (default: the --variant's exported size)")
    parser.add_argument("--conf", type=float, default=CONF_THRESH,
                        help="Detection confidence threshold (default: %(default)s)")
    parser.add_argument("--iou", type=float, default=IOU_THRESH,
                        help="NMS IoU threshold (default: %(default)s)")


def resolve_variant_model(variant, model=None, input_size=None):
    """Resolve (--model path, input size) from --variant/--model/--input-size.

    An explicit --model wins over the variant file. Use --input-size if it
    differs from the selected variant's exported size.
    """
    variant_size = MODEL_VARIANTS[variant]
    selected_model = Path(model) if model else model_path(variant)
    if not selected_model.is_file():
        raise SystemExit(
            f"Model not found: {selected_model}. "
            "Run `python setup_demos.py object_detection` or pass --model."
        )
    if input_size is not None and input_size <= 0:
        raise SystemExit("--input-size must be positive.")
    return str(selected_model), variant_size if input_size is None else input_size


def load_labels(labels_path):
    if not labels_path:
        return {}
    with open(labels_path, encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, list):
        return {str(i): name for i, name in enumerate(data)}
    if "names" in data:
        return {str(key): value for key, value in data["names"].items()}
    return data


def letterbox(img, new_shape):
    """Letterbox-resize a BGR image as the Ultralytics pipeline does.

    Returns (NCHW int8 [1,3,H,W] of UINT8 pixels minus 128, pad=(top_frac, left_frac)).
    The signed-byte input matches VMFBs compiled with
    --torq-eliminate-input-quantize-prefix, which drops the model's f32->int8
    input-quantization prefix so the runtime feeds raw pixel bytes directly.
    """
    shape = img.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw = (new_shape[1] - new_unpad[0]) / 2
    dh = (new_shape[0] - new_unpad[1]) / 2
    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top = int(round(dh - 0.1))
    left = int(round(dw - 0.1))
    img = cv2.copyMakeBorder(img, top, int(round(dh + 0.1)), left,
                             int(round(dw + 0.1)), cv2.BORDER_CONSTANT, value=(114, 114, 114))
    pad = (top / img.shape[0], left / img.shape[1])
    rgb = img[..., ::-1][None]  # BGR -> RGB, add batch dim
    nchw = np.transpose(rgb, (0, 3, 1, 2))
    int8 = (nchw.astype(np.int16) - 128).astype(np.int8)
    return np.ascontiguousarray(int8), pad


def decode_boxes(raw, orig_shape, pad):
    """raw: [1, 84, N] -> [N, 6] rows (x, y, w, h, score, cls) in original-image pixels."""
    out = raw[0].T
    cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    s = float(max(orig_shape))  # letterboxed image side in original-image pixels
    x = (cx - w / 2) * s - pad[1] * s
    y = (cy - h / 2) * s - pad[0] * s
    w, h = w * s, h * s
    class_scores = out[:, 4:]
    scores = class_scores.max(axis=1)
    cls = class_scores.argmax(axis=1)
    return np.stack([x, y, w, h, scores, cls], axis=1)


def expected_output_shape(input_size):
    return (1, 84, sum((input_size // stride) ** 2 for stride in (8, 16, 32)))


def validate_output_shape(raw, input_size):
    expected = expected_output_shape(input_size)
    if raw.shape != expected:
        raise ValueError(
            f"Output shape {raw.shape} does not match the expected {expected} "
            "anchor layout; check --variant, --model and --input-size."
        )


def postprocess(dets, img_w, img_h, conf_thresh=CONF_THRESH, iou_thresh=IOU_THRESH, max_det=MAX_DET):
    """dets: [N, 6] (x, y, w, h, score, cls). Returns [(cls, score, [x, y, w, h]), ...]."""
    keep = dets[dets[:, 4] > conf_thresh]
    if len(keep) == 0:
        return []
    boxes = np.ascontiguousarray(keep[:, :4], dtype=np.float32)
    scores = keep[:, 4].astype(np.float32)
    idx = []
    for cls in np.unique(keep[:, 5]):
        sel = np.nonzero(keep[:, 5] == cls)[0]
        kept = cv2.dnn.NMSBoxes(boxes[sel], scores[sel], conf_thresh, iou_thresh)
        idx.extend(sel[np.asarray(kept, dtype=np.intp).ravel()])
    idx = sorted(idx, key=lambda i: -scores[i])[:max_det]
    out = []
    for i in idx:
        x1, y1, w, h = boxes[i]
        x2, y2 = min(float(img_w), x1 + w), min(float(img_h), y1 + h)
        x1, y1 = max(0.0, x1), max(0.0, y1)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        out.append((int(keep[i, 5]), float(keep[i, 4]), [x1, y1, x2 - x1, y2 - y1]))
    return out


def name_detections(detections, labels):
    return [(labels.get(str(cls), f"class_{cls}"), score, box) for cls, score, box in detections]


def maybe_save_and_display(args, img, named):
    if not (args.save_image or args.display) or not named:
        return

    print("\n[5/5] Saving result image...")
    annotated, _ = annotate_frame(img, named)
    out_img = "output_yolo.jpg"
    if not cv2.imwrite(out_img, annotated):
        raise SystemExit(f"Error saving image {out_img}")
    print(f"Result image saved to: {out_img}")

    if args.display:
        orientation = os.environ.get("ORIENTATION", "landscape")
        disp_w = int(os.environ.get("DISPLAY_WIDTH", 800 if orientation == "landscape" else 480))
        disp_h = int(os.environ.get("DISPLAY_HEIGHT", 480 if orientation == "landscape" else 800))
        display_image_gst(out_img, disp_w, disp_h)


def main():
    parser = argparse.ArgumentParser(description="Run an Ultralytics YOLO VMFB on an image.")
    parser.add_argument(
        "--model", default=None,
        help="Path to the model VMFB (default: the one setup_demo.py downloads for --variant)",
    )
    parser.add_argument("--image", required=True)
    parser.add_argument("--device", default="torq")
    parser.add_argument(
        "--no-refresh",
        action="store_true",
        default=False,
        help="Skip the Hugging Face check for updated models (offline/airgapped runs)",
    )
    parser.add_argument("--tda", choices=["cpu", "dmabuf"], default=DEFAULT_TDA,
                        help="Allocator backing Torq device buffers (default: %(default)s)")
    parser.add_argument("--device-io", action="store_true",
                        help="Preallocate inputs and keep outputs as device arrays "
                             "(enabled automatically with --tda dmabuf)")
    parser.add_argument("--save-image", action="store_true", help="Save the annotated image")
    parser.add_argument("--display", action="store_true", help="Display annotated frame")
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
    labels = load_labels(args.labels)
    runtime_flags = build_runtime_flags(args.tda)

    try:
        runner = setup_npu_and_runner(args, runtime_flags)
        print("\n[1/4] Preprocessing...")
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"Error opening image {args.image}")
        orig_shape = img.shape[:2]
        input_data, pad = letterbox(img, (input_size, input_size))
        print(f"Letterboxed {orig_shape[1]}x{orig_shape[0]} -> {input_size}x{input_size} "
              f"(pad top={pad[0]:.4f} left={pad[1]:.4f})")

        print("\n[2/4] Inference...")
        raw = np.asarray(runner.infer(input_data), dtype=np.float32)
        print(f"Time: {runner.infer_time_ms:.3f}ms")

        print("\n[3/4] Processing...")
        validate_output_shape(raw, input_size)

        dets = postprocess(decode_boxes(raw, orig_shape, pad),
                           orig_shape[1], orig_shape[0], args.conf, args.iou)
        named = name_detections(dets, labels)

        print("\n[4/4] Detections:")
        if not named:
            print("No objects detected.")
        for name, score, (x, y, w, h) in named:
            print(f"  {name:<15} Conf: {score:.4f}  Box: [{int(x)} {int(y)} {int(w)} {int(h)}]")

        maybe_save_and_display(args, img, named)
    finally:
        cleanup_npu_after_inference()


if __name__ == "__main__":
    main()