# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

from unittest import mock

import pytest

from object_detection_ultralytics import setup_demo as ultralytics
from object_detection_ultralytics.src import infer_ultralytics as infer
from utils.deps import MissingRequirementsError


@pytest.mark.parametrize(
    ("variant", "repo"),
    [
        ("yolov8s-640", "yolov8-od-torq"),
        ("yolo26n-224", "yolo26-od-torq"),
    ],
)
def test_model_path_matches_staged_layout(tmp_path, variant, repo):
    assert ultralytics.model_path(variant, tmp_path) == (
        tmp_path / "Synaptics" / repo / "sl2610" / f"{variant}-int8" / "model.vmfb"
    )


def test_download_tracks_only_runtime_assets(tmp_path):
    repo = ultralytics.REPOS["yolo26"]
    required = ultralytics._required_files(repo)
    sample = "samples/bus.jpg"
    with (
        mock.patch.object(ultralytics, "list_hf_files",
                          return_value=[*required, sample, "sl2610/yolo26n-224-int8/source.tflite"]),
        mock.patch.object(ultralytics, "download_from_hf") as download,
    ):
        files = ultralytics._download(repo, tmp_path, revision="v3.0.0b1")

    assert set(files) == {*required, sample}
    assert len(download.call_args_list) == len(files)
    assert all(call.kwargs == {"base_dir": tmp_path, "revision": "v3.0.0b1"}
               for call in download.call_args_list)


def test_missing_variant_fails_before_download(tmp_path):
    repo = ultralytics.REPOS["yolov8"]
    with (
        mock.patch.object(ultralytics, "list_hf_files", return_value=["labels.json"]),
        mock.patch.object(ultralytics, "download_from_hf") as download,
        pytest.raises(FileNotFoundError, match="model.vmfb"),
    ):
        ultralytics._download(repo, tmp_path)
    download.assert_not_called()


def test_setup_selects_head_and_requires_runtime(tmp_path):
    with (
        mock.patch.object(ultralytics.importlib.metadata, "version",
                          return_value="3.0.0b1"),
        mock.patch.object(ultralytics, "setup_demo") as setup,
    ):
        ultralytics.setup_ultralytics(["yolov8"], base_dir=tmp_path)
    assert setup.call_args.args == ({}, [ultralytics.REPOS["yolov8"]])
    assert setup.call_args.kwargs["model_version"] is None
    assert setup.call_args.kwargs["base_dir"] == tmp_path

    with (
        mock.patch.object(ultralytics.importlib.metadata, "version",
                          return_value="2.3.0"),
        mock.patch.object(ultralytics, "setup_demo") as setup,
        pytest.raises(MissingRequirementsError, match="3.0.0b1"),
    ):
        ultralytics.setup_ultralytics(["yolov8"], base_dir=tmp_path)
    setup.assert_not_called()
