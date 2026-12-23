# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

from __future__ import annotations


def annotate_frame(frame, detections, show_labels=True):
    import cv2

    annotated = frame.copy()
    frame_detections = []
    for label, confidence, box in detections:
        x1, y1, width, height = [float(v) for v in box]
        x2, y2 = x1 + width, y1 + height
        cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        if show_labels:
            text = f"{label} {confidence:.2f}"
            text_y = int(y1) - 8 if int(y1) - 8 > 10 else int(y1) + 18
            cv2.putText(annotated, text, (int(x1), text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        frame_detections.append({
            "label": label,
            "confidence": float(confidence),
            "bounding_box": {
                "origin": {"x": int(round(x1)), "y": int(round(y1))},
                "size": {"x": int(round(width)), "y": int(round(height))},
            },
        })
    return annotated, frame_detections
