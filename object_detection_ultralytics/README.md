# Ultralytics Object Detection Demo

YOLOv8 and YOLO26 (nano + small) object detection using SL2610 Torq VMFBs.

## Setup

Use Python 3.12 on Linux x86_64 (glibc 2.39 or newer). This demo requires
`torq-runtime` 3.0.0b3; the repo-root [requirements.txt](../requirements.txt)
pins 2.3.0, so use a separate virtual environment.

```sh
cd object_detection_ultralytics
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python setup_demo.py
```

Setup downloads both model families from Hugging Face at their latest revision:
`Synaptics/yolov8-od-torq` and `Synaptics/yolo26-od-torq`. To select one
family or pin a revision, use
`python setup_demo.py yolo26 --model-version <revision>`.

Assets are stored under `../models/Synaptics/<repo>/` by default (override
with `MODELS`). Each repo provides nano and small variants at 224, 320 and
640 pixels. Setup downloads their VMFBs, metadata, `labels.json`, and
sample media; it does not download the source TFLite models.

## Running

Run from the `object_detection_ultralytics` directory. The model defaults to
the downloaded VMFB for `--variant` (default: `yolov8n-224`); pass `--model`
to use a different file. If its exported resolution differs from the selected
variant, also pass `--input-size`. Inference stops if the model's output shape
does not match the selected resolution.

### Image inference

```sh
python src/infer_ultralytics.py \
  --variant yolo26n-320 \
  --labels ../models/Synaptics/yolo26-od-torq/labels.json \
  --image ../models/Synaptics/yolo26-od-torq/samples/bus.jpg --save-image
```

### Video, USB camera, or RTSP inference

```sh
python src/infer_video_ultralytics.py \
  --variant yolov8n-320 \
  --labels ../models/Synaptics/yolov8-od-torq/labels.json \
  --video ../models/Synaptics/yolov8-od-torq/samples/object_detection.mp4 \
  --rotate 0
```

Use `--camera-device auto` or `--rtsp-url <url>` instead of `--video` for
live input. See `-h` on either script for further options.
