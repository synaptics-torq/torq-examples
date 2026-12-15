# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import json
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

from depth_estimation import setup_demo as depth_setup
from utils import model_setup
from utils.download import write_manifest
from utils.version import examples_version

np = pytest.importorskip("numpy")
if not hasattr(np, "linspace"):  # the conftest stand-in for numpy on a host without it
    pytest.skip("needs the real numpy", allow_module_level=True)

from depth_estimation.src import depth as depth_lib  # noqa: E402

_REVISION = "abc123"
_REPO = depth_setup._DEPTH_HF_REPO_MAP["small"]


def _fake_download(default_base_dir: Path):
    def download(repo_id, filename, *, base_dir=None, revision=None):
        path = (Path(base_dir) if base_dir is not None else default_base_dir) / repo_id / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{filename}@{revision or 'head'}")
        return path

    return download


def test_required_files_cover_both_backends_for_every_size():
    for model, sizes in depth_setup.SIZES.items():
        for size in sizes:
            for cpu in (False, True):
                assert depth_setup.model_filename(size, cpu=cpu, model=model) in depth_setup._REQUIRED_FILES[model]
    assert depth_setup.model_filename(196) == "depth_anything_v2_small_196.vmfb"
    assert depth_setup.model_filename(252, cpu=True) == "depth_anything_v2_small_252.onnx"
    assert depth_setup.model_filename(448, model="yolo26n") == "yolo26n_depth_448.vmfb"


def test_required_files_are_those_of_the_repo_or_its_directory(tmp_path):
    for model, repo_id in depth_setup._DEPTH_HF_REPO_MAP.items():
        assert depth_setup.required_files(repo_id) == depth_setup._REQUIRED_FILES[model]
        assert depth_setup.required_files(tmp_path / repo_id) == depth_setup._REQUIRED_FILES[model]


def test_default_model_path_points_into_the_repo_dir(tmp_path):
    path = depth_setup.default_model_path(252, cpu=True, base_dir=tmp_path)

    assert path == tmp_path / _REPO / "depth_anything_v2_small_252.onnx"


def test_setup_downloads_every_file_at_the_examples_version(tmp_path):
    with (
        mock.patch.object(model_setup, "default_models_dir", return_value=tmp_path),
        mock.patch.object(model_setup, "check_requirements"),
        mock.patch.object(model_setup, "get_hf_revision", return_value=_REVISION) as rev,
        mock.patch.object(depth_setup, "hf_file_exists", return_value=True),
        mock.patch.object(depth_setup, "download_from_hf", side_effect=_fake_download(tmp_path)),
    ):
        depth_setup.setup_depth_estimation()

    rev.assert_called_once_with(_REPO, revision=examples_version())
    model_dir = tmp_path / _REPO
    assert depth_setup._has_depth_estimation_files(model_dir)
    manifest = json.loads((model_dir / ".manifest.json").read_text())
    assert manifest["version"] == examples_version()
    assert sorted(manifest["files"]) == sorted(depth_setup._REQUIRED_FILES["small"])


def test_setup_fails_when_the_repo_lacks_a_model_file(tmp_path):
    with (
        mock.patch.object(model_setup, "default_models_dir", return_value=tmp_path),
        mock.patch.object(model_setup, "check_requirements"),
        mock.patch.object(model_setup, "get_hf_revision", return_value=_REVISION),
        mock.patch.object(depth_setup, "hf_file_exists", return_value=False),
        mock.patch.object(depth_setup, "download_from_hf") as download,
    ):
        with pytest.raises(Exception):
            depth_setup.setup_depth_estimation()

    download.assert_not_called()


def test_inference_does_not_download_a_complete_tracked_copy(tmp_path):
    model_dir = tmp_path / _REPO
    for filename in depth_setup._REQUIRED_FILES["small"]:
        (model_dir / filename).parent.mkdir(parents=True, exist_ok=True)
        (model_dir / filename).write_text(filename)
    write_manifest(model_dir, _REPO, list(depth_setup._REQUIRED_FILES["small"]), version="v2.3.0", revision=_REVISION)

    with (
        mock.patch.object(model_setup, "get_hf_revision", return_value=_REVISION) as rev,
        mock.patch.object(depth_setup, "download_from_hf") as download,
    ):
        depth_setup.ensure_depth_estimation_models(model_dir)

    assert rev.call_args.kwargs["revision"] == "v2.3.0"
    download.assert_not_called()


def test_depth_range_maps_the_first_frame_to_the_full_range():
    depth = np.array([[1.0, 2.0], [3.0, 5.0]], dtype=np.float32)

    out = depth_lib.DepthRange().to_uint8(depth)

    assert out.dtype == np.uint8
    assert out.min() == 0 and out.max() == 255


def test_depth_range_follows_a_scene_change_slowly():
    depth_range = depth_lib.DepthRange(smoothing=0.5)
    depth_range.to_uint8(np.array([0.0, 10.0], dtype=np.float32))

    out = depth_range.to_uint8(np.array([0.0, 20.0], dtype=np.float32))

    assert (depth_range.lo, depth_range.hi) == (0.0, 15.0)
    assert out.tolist() == [0, 255]                       # values above the smoothed range are clipped


def test_colorize_goes_from_dark_to_bright_and_can_return_bgr():
    lut = depth_lib.inferno_lut()
    assert lut.shape == (256, 3) and lut.dtype == np.uint8
    assert lut[0].sum() < 20 and lut[255].sum() > 600

    rgb = depth_lib.colorize(np.array([[0, 255]], dtype=np.uint8))
    bgr = depth_lib.colorize(np.array([[0, 255]], dtype=np.uint8), bgr=True)
    assert rgb.shape == (1, 2, 3)
    assert (bgr == rgb[..., ::-1]).all()


def test_preprocess_normalizes_to_nchw():
    image = np.full((196, 196, 3), 255, dtype=np.uint8)

    x = depth_lib.preprocess(image, 196)

    assert x.shape == (1, 3, 196, 196) and x.dtype == np.float32
    np.testing.assert_allclose(x[0, :, 0, 0], (1.0 - depth_lib.IMAGE_MEAN) / depth_lib.IMAGE_STD, rtol=1e-5)


def test_preprocess_resizes_other_sizes_to_the_model_square():
    pytest.importorskip("cv2")

    x = depth_lib.preprocess(np.zeros((120, 300, 3), dtype=np.uint8), 252)

    assert x.shape == (1, 3, 252, 252)


def test_a_vmfb_model_needs_a_torq_runner():
    with pytest.raises(ValueError):
        depth_lib.DepthModel("model.vmfb", 196)


def test_npu_model_feeds_the_runtime_dtype_and_returns_a_float_map():
    # float16 stands in for bf16, so the test does not depend on ml_dtypes being installed.
    runtime_dtype = np.float16

    class Runner:
        infer_time_ms = 12.5

        def infer(self, x):
            self.seen = x
            return np.arange(196 * 196, dtype=np.float32).reshape(1, 196, 196).astype(runtime_dtype)

    runner = Runner()
    model = depth_lib.DepthModel("model.vmfb", 196, runner=runner)

    with mock.patch.dict(sys.modules, {"ml_dtypes": types.SimpleNamespace(bfloat16=runtime_dtype)}):
        out = model.infer(np.zeros((1, 3, 196, 196), dtype=np.float32))

    assert runner.seen.dtype == runtime_dtype
    assert out.shape == (196, 196) and out.dtype == np.float32
    assert model.infer_time_ms == 12.5


def test_npu_model_reads_back_untyped_bf16_bytes():
    # The runtime can hand back bf16 as raw 2-byte records; the model reinterprets them.
    runtime_dtype = np.float16
    values = np.linspace(0.0, 4.0, 196 * 196, dtype=np.float32).reshape(1, 196, 196).astype(runtime_dtype)

    class Runner:
        infer_time_ms = 1.0

        def infer(self, x):
            return values.view("V2")

    model = depth_lib.DepthModel("model.vmfb", 196, runner=Runner())

    with mock.patch.dict(sys.modules, {"ml_dtypes": types.SimpleNamespace(bfloat16=runtime_dtype)}):
        out = model.infer(np.zeros((1, 3, 196, 196), dtype=np.float32))

    np.testing.assert_allclose(out, values.astype(np.float32).reshape(196, 196))


_YOLO_INFO = {
    "model": "yolo26n-depth", "input_size": 448, "output_size": 112,
    "input_scale": 1 / 255, "input_zero_point": -128, "output_scale": 0.02, "output_zero_point": -100,
    "calibration_a": 1.0, "calibration_b": -0.2,
}


def _yolo_model(tmp_path, output):
    class Runner:
        infer_time_ms = 43.0

        def infer(self, x):
            self.seen = x
            return output

    (tmp_path / "yolo26n_depth_448.json").write_text(json.dumps(_YOLO_INFO))
    runner = Runner()
    return depth_lib.Yolo26DepthModel(tmp_path / "yolo26n_depth_448.vmfb", 448, runner=runner), runner


def test_yolo26_model_takes_int8_pixels_and_returns_larger_for_nearer(tmp_path):
    output = np.full((1, 112, 112, 1), -100, dtype=np.int8)      # log depth 0
    output[0, 0, 0, 0] = 100                                     # log depth 4: far
    model, runner = _yolo_model(tmp_path, output)
    image = np.zeros((448, 448, 3), dtype=np.uint8)
    image[0, 0] = (0, 128, 255)

    depth = model.infer_rgb(image)

    assert runner.seen.dtype == np.int8 and runner.seen.shape == (1, 448, 448, 3)
    assert runner.seen[0, 0, 0].tolist() == [-128, 0, 127]
    assert depth.shape == (112, 112) and depth.dtype == np.float32
    assert depth[0, 0] < depth[0, 1]
    np.testing.assert_allclose(np.exp(-depth[0, :2]), np.exp([4.0 - 0.2, -0.2]), rtol=1e-5)
    assert model.describe(depth) == "Depth: 0.82 m (near) .. 44.70 m (far)"
    assert model.infer_time_ms == 43.0


def test_yolo26_model_rejects_a_size_it_was_not_built_for(tmp_path):
    _yolo_model(tmp_path, None)

    with pytest.raises(ValueError, match="448x448"):
        depth_lib.Yolo26DepthModel(tmp_path / "yolo26n_depth_448.vmfb", 252, runner=object())
