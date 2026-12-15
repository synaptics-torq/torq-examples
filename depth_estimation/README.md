# Depth Estimation Demo

Monocular relative depth with [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small)
using Torq VMFB models: from an image, from a video or camera, or from the webcam of a laptop or phone
through a web page served by the board.

The Torq builds are in
[Synaptics/depth-anything-v2-small-w8a8-torq](https://huggingface.co/Synaptics/depth-anything-v2-small-w8a8-torq).
They are built for the SL2610 and run entirely on the NPU.

| `--size` | Input and output | NPU, per frame | CPU (`--cpu`), per frame |
|---|---|---|---|
| `196` (default) | 196 x 196 | about 200 ms | about 690 ms |
| `252` | 252 x 252 | about 395 ms | about 1240 ms |

The larger size resolves finer structure. The models are 8-bit (W8A8): int8 weights, with activations
quantized at run time.

## Setup

See repo [README.md](../README.md) for installing the virtual environment and base dependencies.

Enter the demo directory. Install its dependencies. Jump back to the repo root.

```sh
cd depth_estimation
pip install -r requirements.txt
cd ..
```

From the repo root, run:

```sh
python setup_demos.py depth_estimation
```

This downloads both model sizes (about 115 MB) to `models/Synaptics/depth-anything-v2-small-w8a8-torq/`:
the `.vmfb` files for the NPU and the same graphs as `.onnx` for the CPU option.

By default the demo downloads the model version matching this repo's `VERSION` file (see the
[repo README](../README.md) for the versioning scheme). To pin a specific release tag instead, use:

```sh
cd depth_estimation
python setup_demo.py --model-version v2.3.0
```

A pinned version is kept in sync with its own tag but never upgraded. `--no-update` skips model tracking entirely (no `.manifest.json`), at your own risk.

## Running

Run the scripts from the `depth_estimation` directory.

### Image

```sh
cd depth_estimation
python src/infer.py --image photo.jpg --side-by-side
```

```
Inference: 203.1 ms (NPU, 196x196)
Relative depth: 0.412 (far) .. 3.870 (near)
Depth image saved to: output_depth.png
```

The image is resized to the model's square input and the depth map is resized back to the image.
`--size 252` selects the larger model, `--gray` writes a grey map, `--cpu` runs the same graph with
ONNX Runtime on the Arm cores, `--display` shows the result on the board's display.

### Video, RTSP or a camera on the board

```sh
python src/infer_video.py --camera-device auto --display
python src/infer_video.py --video clip.mp4 --output depth.mp4
```

Shows the depth map with the camera picture inset in a corner (`--depth-only` leaves the inset
out). The other options are those of the video demos (see [object_detection](../object_detection/)).

### Webcam of a laptop or phone

```sh
python src/infer_web.py
```

```
Open https://10.0.0.42:8090/ in a browser on a device with a camera
The certificate is self-signed: accept the browser's warning once.
```

The page captures the webcam, crops the centre square, resizes it to the model size and sends the
frames to the board; it shows the camera view next to the depth map, with the frame rate, the
inference time and the camera-to-depth latency. `--size 196 252` loads both models and adds a
selector to the page; `--cpu` serves the CPU version for comparison.

Browsers only allow camera access over https, so the script creates a self-signed certificate on
first run (it needs `openssl`). To use your own, pass `--cert` and `--key`. With `--http` the page
is served without TLS; the camera then works only through a tunnel to localhost, for example
`ssh -L 8090:localhost:8090 root@<board>` and `http://localhost:8090/`.

One frame runs on the NPU while the next is being uploaded and decoded, so the frame rate is the
NPU's own: about 4.9 frames per second at 196 x 196 and 2.5 at 252 x 252.

## Notes

- The output is relative depth: larger values are nearer. It has no metric scale, and the range
  changes with the scene; the scripts rescale each map (the video and web demos follow the range
  slowly to avoid flicker).
- Input sides must be multiples of 14, the model's patch size. Below about 182 x 182 the model
  becomes unreliable, which is why 196 is the smallest size provided.
- The models can be rebuilt, or built for another size, with `torq-export-model depth-anything`
  from [torq-tools](https://github.com/synaptics-torq/torq-tools).
