# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Download the SL2610 Ultralytics object detection exports from Hugging Face."""

import logging
import sys
from pathlib import Path
from typing import Final

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.download import default_models_dir, download_from_hf, list_hf_files
from utils.model_setup import demo_main, download_models, ensure_demo_models, setup_demo

logger = logging.getLogger("object_detection.setup")

_OD_HF_REPO_MAP: Final[dict[str, str]] = {
    "yolov8": "Synaptics/yolov8-od-torq",
    "yolo26": "Synaptics/yolo26-od-torq",
}
# Each repo ships nano and small variants at 224, 320 and 640 pixels.
VARIANTS: Final[dict[str, tuple[str, ...]]] = {
    "yolov8": tuple(f"yolov8{size}-{resolution}-int8"
                    for size in ("n", "s") for resolution in (224, 320, 640)),
    "yolo26": tuple(f"yolo26{size}-{resolution}-int8"
                    for size in ("n", "s") for resolution in (224, 320, 640)),
}
_REPO_BY_NAME: Final[dict[str, str]] = {repo.rsplit("/", 1)[-1]: name
                                        for name, repo in _OD_HF_REPO_MAP.items()}
# Variant names without the "-int8" suffix (the ``--variant`` values).
_FAMILY_BY_VARIANT: Final[dict[str, str]] = {
    variant.removesuffix("-int8"): family
    for family, variants in VARIANTS.items() for variant in variants
}
_LABELS_FILENAME: Final[str] = "labels.json"
_SAMPLE_SUFFIXES: Final[tuple[str, ...]] = (".jpg", ".jpeg", ".png", ".mp4")


def family_for_variant(variant: str) -> str:
    """The model family (``repo_map`` name) that ships ``variant``."""
    try:
        return _FAMILY_BY_VARIANT[variant]
    except KeyError:
        raise ValueError(f"Unknown Ultralytics model variant: {variant}") from None


def model_path(variant: str, base_dir: str | Path | None = None) -> Path:
    """Return the downloaded VMFB for a variant such as 'yolo26n-320'."""
    family = family_for_variant(variant)
    root = default_models_dir() if base_dir is None else Path(base_dir)
    return root / _OD_HF_REPO_MAP[family] / "sl2610" / f"{variant}-int8" / "model.vmfb"


def repo_dir_for(model_file: str | Path) -> Path:
    """The repo model dir (``<models dir>/<repo id>``) containing ``model_file``.

    Model files are laid out as ``<models dir>/<repo id>/sl2610/<variant>/model.vmfb``.
    Paths that do not follow the layout (custom ``--model``) are returned as-is;
    they have no manifest, so the freshness check skips them.
    """
    path = Path(model_file)
    return path.parents[2] if len(path.parents) > 2 else path


def _required_files(repo_id: str) -> tuple[str, ...]:
    family = _REPO_BY_NAME[repo_id.rsplit("/", 1)[-1]]
    return (
        _LABELS_FILENAME,
        *(f"sl2610/{variant}/{filename}"
          for variant in VARIANTS[family]
          for filename in ("model.vmfb", "metadata.json")),
    )


def _has_object_detection_files(model_dir: Path) -> bool:
    repo_id = next((repo for repo in _OD_HF_REPO_MAP.values()
                    if model_dir.name == repo.rsplit("/", 1)[-1]), None)
    return repo_id is not None and all(
        (model_dir / name).is_file() for name in _required_files(repo_id)
    )


def _download_object_detection(
    repo_id: str,
    base_dir: Path,
    *,
    revision: str | None = None,
) -> list[str]:
    """Download the demo assets for ``repo_id``; return the manifest file list."""
    available = set(list_hf_files(repo_id, revision=revision))
    required = _required_files(repo_id)
    missing = set(required) - available
    if missing:
        raise FileNotFoundError(f"Missing files in {repo_id}: {', '.join(sorted(missing))}")
    samples = [name for name in sorted(available)
               if name.startswith("samples/") and name.lower().endswith(_SAMPLE_SUFFIXES)]
    files = [*required, *samples]
    for name in files:
        download_from_hf(repo_id, name, base_dir=base_dir, revision=revision)
    return files


def download_object_detection(
    models: list[str] | None = None,
    *,
    base_dir: str | Path | None = None,
    model_version: str | None = None,
    no_update: bool = False,
) -> dict[str, Path]:
    """Download/refresh the given object detection models; return ``{name: model_dir}``.

    Version selection, ``name:version`` specs and ``no_update`` are handled by
    :func:`utils.model_setup.download_models`. Unlike :func:`setup_object_detection`,
    this does not check demo requirements, so it can be reused by other projects
    that manage their own environment and models dir.
    """
    if models is None:
        models = list(_OD_HF_REPO_MAP)
    return download_models(
        _OD_HF_REPO_MAP,
        models,
        files_present=_has_object_detection_files,
        download=_download_object_detection,
        label="object_detection",
        base_dir=base_dir,
        model_version=model_version,
        no_update=no_update,
    )


def ensure_object_detection_models(
    model_dir: str | Path,
    *,
    refresh: bool = True,
) -> None:
    """Verify/refresh object detection assets in ``model_dir`` before inference.

    Delegates to :func:`utils.model_setup.ensure_demo_models`, which re-syncs
    the local copy to the version recorded in its manifest. Refresh failures
    are logged, not raised, so inference can still proceed using local files.
    """
    ensure_demo_models(
        model_dir,
        refresh=refresh,
        demo_name="object_detection",
        files_present=_has_object_detection_files,
        download=_download_object_detection,
    )


def setup_object_detection(
    models: list[str] | None = None,
    model_version: str | None = None,
    no_update: bool = False,
):
    """Set up the object detection demo (requirements, then assets)."""
    if models is None:
        models = list(_OD_HF_REPO_MAP)
    return setup_demo(
        _OD_HF_REPO_MAP,
        models,
        demo_name="object_detection",
        requirements=Path(__file__).parent / "requirements.txt",
        files_present=_has_object_detection_files,
        download=_download_object_detection,
        model_version=model_version,
        no_update=no_update,
    )


if __name__ == "__main__":
    demo_main(
        setup_object_detection,
        description="Set up the object detection demo.",
        default_models=list(_OD_HF_REPO_MAP),
        repo_map=_OD_HF_REPO_MAP,
    )