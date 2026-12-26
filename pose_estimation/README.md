# Pose Estimation Demo

YOLOv8n pose estimation using a Torq VMFB model.

## Setup

From the repo root, run:

```sh
cd pose_estimation
pip install -r requirements.txt
cd ..
python setup_demos.py pose_estimation
```

This verifies Python dependencies for the demo and downloads the pose estimation assets from Hugging Face.

By default the demo downloads the model version matching this repo's `VERSION` file (see the
[repo README](../README.md) for the versioning scheme). To pin a specific release tag instead,
use:

```sh
cd pose_estimation
python setup_demo.py --model-version v2.2.0
```

A pinned version is kept in sync with its own tag but never upgraded. `--no-update` skips model tracking entirely (no `.manifest.json`), at your own risk.

Downloaded assets are stored at:

```sh
models/Synaptics/yolov8-pose-nano-320-int8-torq/
```

The setup downloads:
- `yolo_pose.vmfb`
- any files present under `samples/` in the Hugging Face repo

## Running

Run the demo from the `pose_estimation` directory.

If you want on-device display output, set:

```sh
export XDG_RUNTIME_DIR=/var/run/user/0
export WAYLAND_DISPLAY=wayland-1
```

For video or camera display with `--display`, the target also needs PyGObject/GStreamer Python bindings, typically via the system package `python3-gi` and the corresponding GStreamer introspection packages.

For portrait displays, you can also set:

```sh
export ORIENTATION=portrait
export DISPLAY_HEIGHT=800
export DISPLAY_WIDTH=480
```

### Image inference

```sh
cd pose_estimation
python src/infer.py \
  --model ../models/Synaptics/yolov8-pose-nano-320-int8-torq/yolo_pose.vmfb \
  --image ../models/Synaptics/yolov8-pose-nano-320-int8-torq/samples/pose.jpg \
  --device torq \
  --device-io
```

To save or display the annotated image:

```sh
cd pose_estimation
python src/infer.py \
  --model ../models/Synaptics/yolov8-pose-nano-320-int8-torq/yolo_pose.vmfb \
  --image ../models/Synaptics/yolov8-pose-nano-320-int8-torq/samples/pose.jpg \
  --device torq \
  --device-io \
  --save-image \
  --display
```

`--tda` selects the Torq buffer allocator and lets you choose `dmabuf` (default) or `cpu`.

Image inference options:
- `--device`: Torq device URI, defaults to `torq`
- `--tda {cpu,dmabuf}`: allocator backing Torq buffers, defaults to `dmabuf`
- `--device-io`: preallocate input buffers and keep outputs as device arrays
- `--save-image`: save the annotated output image as `output_pose.jpg`
- `--display`: show the annotated image with GStreamer/Wayland

### Video, USB camera, or RTSP inference

```sh
cd pose_estimation
python src/infer_video.py \
  --model ../models/Synaptics/yolov8-pose-nano-320-int8-torq/yolo_pose.vmfb \
  --video ../models/Synaptics/yolov8-pose-nano-320-int8-torq/samples/body_pose.mp4 \
  --device torq \
  --device-io \
  --rotate 0
```

#### USB camera

```sh
cd pose_estimation
python src/infer_video.py \
  --model ../models/Synaptics/yolov8-pose-nano-320-int8-torq/yolo_pose.vmfb \
  --camera-device auto \
  --device torq \
  --device-io \
  --display \
  --rotate 0
```

Example with explicit camera controls:

```sh
cd pose_estimation
python src/infer_video.py \
  --model ../models/Synaptics/yolov8-pose-nano-320-int8-torq/yolo_pose.vmfb \
  --camera-device /dev/video0 \
  --camera-control-device /dev/v4l-subdev2 \
  --device torq \
  --device-io \
  --display \
  --exposure-auto 0
```

#### RTSP stream

```sh
cd pose_estimation
python src/infer_video.py \
  --model ../models/Synaptics/yolov8-pose-nano-320-int8-torq/yolo_pose.vmfb \
  --rtsp-url rtsp://user:pass@host:port/stream \
  --device torq \
  --device-io \
  --rotate 0 \
  --display
```

#### Profiling

```sh
cd pose_estimation
python src/infer_video.py \
  --model ../models/Synaptics/yolov8-pose-nano-320-int8-torq/yolo_pose.vmfb \
  --video ../models/Synaptics/yolov8-pose-nano-320-int8-torq/samples/body_pose.mp4 \
  --device torq \
  --device-io \
  --profile
```

For camera input, use `--camera-device auto` or a specific `/dev/video*` path. For video files and RTSP streams, you will usually want `--rotate 0`.

Video inference options:
- `--output`: save annotated video to a file
- `--json-results`: JSON output path for detections, default `pose_results.json`
- `--display`: show annotated frames live
- `--display-sink`: GStreamer sink element, default `waylandsink`
- `--rotate {0,90,180,270}`: rotate frames before inference and display
- `--camera-width`, `--camera-height`, `--camera-fps`: configure USB camera capture
- `--camera-control-device`: V4L2 control device for camera settings
- `--brightness`, `--contrast`, `--saturation`, `--sharpness`, `--gain`, `--exposure-auto`, `--exposure-absolute`: camera controls
- `--runtime-flags ...`: extra Torq runtime flags, must be specified last
- `--profile`: print Torq resource profiling info and exit

Use `python src/infer.py -h` and `python src/infer_video.py -h` to see all options.

### Gesture radio on Astra Machina

The live radio demo uses the same YOLOv8n Pose INT8 model. The Torq NPU infers
body keypoints and the CPU maps raised wrists to player commands. It needs no
second model, network radio service, or person tracking.

After the stock pose demo works with a camera, run this from `pose_estimation`:

```sh
python src/infer_video.py --camera-device /dev/video0 \
  --camera-width 1920 --camera-height 1080 --rotate 0 --device torq \
  --device-io --no-refresh --gesture-control --display
```

On the tested SL2619 camera pipeline, 1920×1080 is the highest requested mode
verified to return frames. Requests for 2048×1080 and 2592×1944 did not stream
through `/dev/video0`. This is Full HD, not 2K; the precompiled pose model still
resizes every frame to its 320×320 input, so capture resolution does not change
the model's inference resolution.

The default mode displays a silent, simulated three-track playlist. Without a
Wayland session, omit `--display` to see the player state in the terminal.
For real playback, pass a local audio file with `--radio-track` and repeat the
flag for each track. This requires PyGObject, GStreamer `playbin`, plugins for
the audio file format, and a working board audio output. The demo changes the
player's volume, not the board's system volume.

| Pose (your left/right) | Action |
| --- | --- |
| Right wrist clearly above right hip | Increase volume by 10 percentage points |
| Left wrist clearly above left hip | Decrease volume by 10 percentage points |
| Both wrists clearly above their hips | Next track (wraps at the end) |

Start with both hands lowered, then hold your gesture for roughly half a
second. Raise both hands together for next track. Lower both again before each
new command. The wrist must be clearly above its same-side hip. Keep shoulders,
hips, and wrists in view; commands are suppressed when the pose is unreliable
or the model detects more than one person. Use a single operator with a clear
view of their upper body. This is not a user identity or access control feature.
Brief detector/keypoint dropouts are tolerated, but they do not count toward the
hold time; prolonged loss or ambiguous multi-person input resets the gesture
and requires neutral hands to arm again. On the SL2619 demo the default minimum
keypoint confidence is 0.02; adjust it with
`--gesture-keypoint-confidence` only after inspecting that camera's confidence
values. Lower values accept less-certain keypoints and may increase false
gestures.

### Browser dashboard on your PC

Add `--radio-ui-port 8765` to the board's `--gesture-control` command. This
replaces per-frame terminal status with a browser dashboard showing the live
player volume, current track, last gesture, and pose guidance. Startup and
diagnostic messages still appear in the terminal. The dashboard does not stream
camera frames or audio and listens only on the board's loopback interface.

From a terminal **on the PC where you will open the browser**, forward the port:

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 root@BOARD_IP
```

Keep that SSH session open and go to <http://127.0.0.1:8765>. If only your VS
Code remote host can reach the board, run the tunnel there and forward port
8765 to your PC from the **Ports** view. Stop the board demo with Ctrl+C.
