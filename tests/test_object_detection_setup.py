# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

from unittest import mock

import pytest

from object_detection import setup_demo as od_setup


@pytest.mark.parametrize(
    ("variant", "repo"),
    [
        ("yolov8s-640", "yolov8-od-torq"),
        ("yolo26n-224", "yolo26-od-torq"),
    ],
)
def test_model_path_matches_staged_layout(tmp_path, variant, repo):
    assert od_setup.model_path(variant, tmp_path) == (
        tmp_path / "Synaptics" / repo / "sl2610" / f"{variant}-int8" / "model.vmfb"
    )


def test_download_tracks_only_runtime_assets(tmp_path):
    repo = od_setup._OD_HF_REPO_MAP["yolo26"]
    required = od_setup._required_files(repo)
    sample = "samples/bus.jpg"
    with (
        mock.patch.object(od_setup, "list_hf_files",
                          return_value=[*required, sample, "sl2610/yolo26n-224-int8/source.tflite"]),
        mock.patch.object(od_setup, "download_from_hf") as download,
    ):
        files = od_setup._download_object_detection(repo, tmp_path, revision="v3.0.0b3")

    assert set(files) == {*required, sample}
    assert len(download.call_args_list) == len(files)
    assert all(call.kwargs == {"base_dir": tmp_path, "revision": "v3.0.0b3"}
               for call in download.call_args_list)


def test_missing_variant_fails_before_download(tmp_path):
    repo = od_setup._OD_HF_REPO_MAP["yolov8"]
    with (
        mock.patch.object(od_setup, "list_hf_files", return_value=["labels.json"]),
        mock.patch.object(od_setup, "download_from_hf") as download,
        pytest.raises(FileNotFoundError, match="model.vmfb"),
    ):
        od_setup._download_object_detection(repo, tmp_path)
    download.assert_not_called()


def test_setup_registers_repos_as_builtin():
    """Both HF repos are built-in entries of the repo map, so they track the
    torq-examples VERSION tag instead of downloading at HEAD."""
    with mock.patch.object(od_setup, "setup_demo") as setup:
        od_setup.setup_object_detection(["yolov8"])
    assert setup.call_args.args[0] == od_setup._OD_HF_REPO_MAP
    assert setup.call_args.args[1] == ["yolov8"]