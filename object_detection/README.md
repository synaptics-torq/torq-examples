# Object Detection Demo

YOLOv8 and YOLO26 (nano + small) object detection using SL2610 Torq VMFBs
exported from Ultralytics LiteRT models. Each Hugging Face repo ships nano and
small variants at 224, 320 and 640 pixels (12 models in total).

## Setup

Use Python 3.12 on Linux x86_64 or aarch64 (glibc 2.39 or newer). See the repo
[README.md](../README.md) for installing the virtual environment and base
dependencies; the demo adds a few packages of its own:

```sh
cd object_detection
pip install -r requirements.txt
cd ..
```

From the repo root, run:

```sh
python setup_demos.py object_detection
```

This verifies the demo dependencies and downloads both model families
(`Synaptics/yolov8-od-torq` and `Synaptics/yolo26-od-torq`) from Hugging Face:
their VMFBs, metadata, `labels.json` and sample media. It does not download
the source TFLite models.

By default the demo downloads the model version matching this repo's `VERSION`
file (see the [repo README](../README.md) for the versioning scheme). To set up
one family or pin a specific revision instead:

```sh
cd object_detection
python setup_demo.py yolo26 --model-version v3.0.0b3
```

A pinned version is kept in sync with its own tag but never upgraded.
`--no-update` skips model tracking entirely (no `.manifest.json`), at your own
risk.

Downloaded assets are stored at `models/Synaptics/yolov8-od-torq/` and
`models/Synaptics/yolo26-od-torq/` by default (override with `MODELS`), laid
out as `sl2610/<variant>-int8/model.vmfb`.

## Running

Run from the `object_detection` directory. The model defaults to the downloaded
VMFB for `--variant` (default: `yolov8n-224`); pass `--model` to use a
different file. If its exported resolution differs from the selected variant,
also pass `--input-size`. Inference stops if the model's output shape does not
match the selected resolution.

If you want on-device display output, set:

```sh
export XDG_RUNTIME_DIR=/var/run/user/0
export WAYLAND_DISPLAY=wayland-1
```

For video or camera display with `--display`, the target also needs
PyGObject/GStreamer Python bindings, typically via the system package
`python3-gi` and the corresponding GStreamer introspection packages.

For portrait displays, you can also set:

```sh
export ORIENTATION=portrait
export DISPLAY_HEIGHT=800
export DISPLAY_WIDTH=480
```

### Image inference

```sh
python src/infer.py \
  --variant yolo26n-320 \
  --labels ../models/Synaptics/yolo26-od-torq/labels.json \
  --image ../models/Synaptics/yolo26-od-torq/samples/bus.jpg \
  --device torq \
  --device-io \
  --save-image \
  --display
```

Image inference options:
- `--model`: model VMFB path, defaults to the one setup_demo.py downloads for `--variant`
- `--variant`: one of the 12 exports, e.g. `yolov8n-224` ... `yolo26s-640` (default: `yolov8n-224`)
- `--input-size`: letterbox size when `--model`'s export differs from `--variant`
- `--labels`: label JSON file to map class IDs to names
- `--device`: Torq device URI, defaults to `torq`
- `--tda {cpu,dmabuf}`: allocator backing Torq buffers, defaults to `cpu`
  (`dmabuf` currently overruns XRAM with these exports on SL2619 board images)
- `--no-refresh`: skip the Hugging Face freshness check (offline/airgapped runs)
- `--device-io`: preallocate input buffers and keep outputs as device arrays
- `--save-image`: save the annotated output image as `output_yolo.jpg`
- `--display`: show the annotated image with GStreamer/Wayland
- `--conf`, `--iou`: detection confidence and NMS IoU thresholds

### Video, USB camera, or RTSP inference

```sh
python src/infer_video.py \
  --variant yolov8n-320 \
  --labels ../models/Synaptics/yolov8-od-torq/labels.json \
  --video ../models/Synaptics/yolov8-od-torq/samples/object_detection.mp4 \
  --rotate 0
```

Use `--camera-device auto` or `--rtsp-url <url>` instead of `--video` for live
input. Video inference options:
- `--model`: model VMFB path, defaults to the one setup_demo.py downloaded for `--variant`
- `--variant`: the image script's `--variant` (default: `yolov8n-224`)
- `--output`: save annotated video to a file
- `--json-results`: JSON output path for detections, default `detection_results.json`
- `--display`: show annotated frames live
- `--display-sink`: GStreamer sink element, default `waylandsink`
- `--rotate {0,90,180,270}`: rotate frames before inference and display
  (defaults to 0 for these exports)
- `--camera-width`, `--camera-height`, `--camera-fps`: configure USB camera capture
- `--camera-control-device`: V4L2 control device for camera settings
- `--brightness`, `--contrast`, `--saturation`, `--sharpness`, `--gain`, `--exposure-auto`, `--exposure-absolute`: camera controls
- `--runtime-flags ...`: extra Torq runtime flags, must be specified last
- `--profile`: print Torq resource profiling info and exit

Use `python src/infer.py -h` and `python src/infer_video.py -h` to see all options.