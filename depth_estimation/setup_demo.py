# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import logging
import sys
from pathlib import Path
from typing import Final

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.download import default_models_dir, download_from_hf, hf_file_exists
from utils.model_setup import demo_main, download_models, ensure_demo_models, setup_demo

logger = logging.getLogger("depth_estimation.setup")

_DEPTH_HF_REPO_MAP: Final[dict[str, str]] = {
    "small": "Synaptics/depth-anything-v2-small-w8a8-torq",
    "yolo26n": "Synaptics/yolo26n-depth-int8-torq",
}
_DEFAULT_MODELS: Final[list[str]] = ["small"]
# Square input sides each repo ships a model for; the first one is the default.
SIZES: Final[dict[str, tuple[int, ...]]] = {"small": (196, 252), "yolo26n": (448,)}


def model_filename(size: int, *, cpu: bool = False, model: str = "small") -> str:
    """The .vmfb runs on the NPU; the other file is the same model for the CPU option."""
    if model == "yolo26n":
        return f"yolo26n_depth_{size}.{'tflite' if cpu else 'vmfb'}"
    return f"depth_anything_v2_small_{size}.{'onnx' if cpu else 'vmfb'}"


_REQUIRED_FILES: Final[dict[str, tuple[str, ...]]] = {
    "small": (
        *(model_filename(size, cpu=cpu) for size in SIZES["small"] for cpu in (False, True)),
        "depth_anything.json",
    ),
    "yolo26n": (
        *(model_filename(size, cpu=cpu, model="yolo26n") for size in SIZES["yolo26n"] for cpu in (False, True)),
        *(f"yolo26n_depth_{size}.json" for size in SIZES["yolo26n"]),
    ),
}


def required_files(repo: str | Path) -> tuple[str, ...]:
    """The files of a repo id, or of the directory it was downloaded to."""
    name = Path(repo).name
    for model, repo_id in _DEPTH_HF_REPO_MAP.items():
        if Path(repo_id).name == name:
            return _REQUIRED_FILES[model]
    return _REQUIRED_FILES["small"]


def default_model_path(
    size: int | None = None,
    *,
    cpu: bool = False,
    model: str = "small",
    base_dir: str | Path | None = None,
) -> Path:
    """The model file setup downloads for ``size`` (NPU build, or the CPU file with ``cpu``)."""
    if base_dir is None:
        base_dir = default_models_dir()
    filename = model_filename(size or SIZES[model][0], cpu=cpu, model=model)
    return Path(base_dir) / _DEPTH_HF_REPO_MAP[model] / filename


def _has_depth_estimation_files(model_dir: Path) -> bool:
    return all((Path(model_dir) / filename).exists() for filename in required_files(model_dir))


def _download_depth_estimation(
    repo_id: str,
    base_dir: Path,
    *,
    revision: str | None = None,
) -> list[str]:
    """Download the depth estimation models; return the manifest file list."""
    filenames = required_files(repo_id)
    for filename in filenames:
        if not hf_file_exists(repo_id, filename, revision=revision):
            raise FileNotFoundError(f"Required file '{filename}' not found in {repo_id}")
        download_from_hf(repo_id, filename, base_dir=base_dir, revision=revision)
    return list(filenames)


def download_depth_estimation(
    models: list[str] | None = None,
    *,
    base_dir: str | Path | None = None,
    model_version: str | None = None,
    no_update: bool = False,
) -> dict[str, Path]:
    """Download/refresh the depth estimation models; return ``{name: model_dir}``.

    Version selection, ``name:version`` specs and ``no_update`` are handled by
    :func:`utils.model_setup.download_models`. Unlike :func:`setup_depth_estimation`,
    this does not check demo requirements.
    """
    if models is None:
        models = _DEFAULT_MODELS
    return download_models(
        _DEPTH_HF_REPO_MAP,
        models,
        files_present=_has_depth_estimation_files,
        download=_download_depth_estimation,
        label="depth_estimation",
        base_dir=base_dir,
        model_version=model_version,
        no_update=no_update,
    )


def ensure_depth_estimation_models(
    model_dir: str | Path,
    *,
    refresh: bool = True,
) -> None:
    """Verify/refresh the models in ``model_dir`` before inference.

    Delegates to :func:`utils.model_setup.ensure_demo_models`, which re-syncs the local copy to
    the version recorded in its manifest. Refresh failures are logged, not raised, so inference
    can still proceed using local files.
    """
    ensure_demo_models(
        model_dir,
        refresh=refresh,
        demo_name="depth_estimation",
        files_present=_has_depth_estimation_files,
        download=_download_depth_estimation,
    )


def setup_depth_estimation(
    models: list[str] | None = None,
    model_version: str | None = None,
    no_update: bool = False,
):
    """Set up the depth estimation demo (requirements, then models)."""
    if models is None:
        models = _DEFAULT_MODELS
    return setup_demo(
        _DEPTH_HF_REPO_MAP,
        models,
        demo_name="depth_estimation",
        requirements=Path(__file__).parent / "requirements.txt",
        files_present=_has_depth_estimation_files,
        download=_download_depth_estimation,
        model_version=model_version,
        no_update=no_update,
    )


if __name__ == "__main__":
    demo_main(
        setup_depth_estimation,
        description="Set up the depth estimation demo.",
        default_models=_DEFAULT_MODELS,
        repo_map=_DEPTH_HF_REPO_MAP,
    )
