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
}
_DEFAULT_MODELS: Final[list[str]] = ["small"]
# Square input sides the repo ships a model for. The .vmfb runs on the NPU; the .onnx is the same
# graph for the CPU option.
SIZES: Final[tuple[int, ...]] = (196, 252)
DEFAULT_SIZE: Final[int] = 196
_INFO_FILENAME: Final[str] = "depth_anything.json"


def model_filename(size: int, *, cpu: bool = False) -> str:
    return f"depth_anything_v2_small_{size}.{'onnx' if cpu else 'vmfb'}"


_REQUIRED_FILES: Final[tuple[str, ...]] = (
    *(model_filename(size, cpu=cpu) for size in SIZES for cpu in (False, True)),
    _INFO_FILENAME,
)


def default_model_path(
    size: int = DEFAULT_SIZE,
    *,
    cpu: bool = False,
    base_dir: str | Path | None = None,
) -> Path:
    """The model file setup downloads for ``size`` (NPU build, or the ONNX file with ``cpu``)."""
    if base_dir is None:
        base_dir = default_models_dir()
    return Path(base_dir) / _DEPTH_HF_REPO_MAP["small"] / model_filename(size, cpu=cpu)


def _has_depth_estimation_files(model_dir: Path) -> bool:
    return all((Path(model_dir) / filename).exists() for filename in _REQUIRED_FILES)


def _download_depth_estimation(
    repo_id: str,
    base_dir: Path,
    *,
    revision: str | None = None,
) -> list[str]:
    """Download the depth estimation models; return the manifest file list."""
    for filename in _REQUIRED_FILES:
        if not hf_file_exists(repo_id, filename, revision=revision):
            raise FileNotFoundError(f"Required file '{filename}' not found in {repo_id}")
        download_from_hf(repo_id, filename, base_dir=base_dir, revision=revision)
    return list(_REQUIRED_FILES)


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
