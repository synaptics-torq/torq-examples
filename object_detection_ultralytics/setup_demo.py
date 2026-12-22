# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Download the SL2610 Ultralytics object detection exports from Hugging Face."""

import argparse
import importlib.metadata
import logging
import sys
from pathlib import Path
from typing import Final

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.download import DownloadError, default_models_dir, download_from_hf, list_hf_files
from utils.deps import MissingRequirementsError
from utils.log import add_logging_args, configure_logging
from utils.model_setup import setup_demo

logger = logging.getLogger("object_detection_ultralytics.setup")

REPOS: Final[dict[str, str]] = {
    "yolov8": "Synaptics/yolov8-od-torq",
    "yolo26": "Synaptics/yolo26-od-torq",
}
VARIANTS: Final[dict[str, tuple[str, ...]]] = {
    "yolov8": tuple(f"yolov8{size}-{resolution}-int8"
                    for size in ("n", "s") for resolution in (224, 320, 640)),
    "yolo26": tuple(f"yolo26{size}-{resolution}-int8"
                   for size in ("n", "s") for resolution in (224, 320, 640)),
}
_REPO_BY_NAME: Final[dict[str, str]] = {repo.rsplit("/", 1)[-1]: name
                                        for name, repo in REPOS.items()}
_RUNTIME_VERSION: Final[str] = "3.0.0b3"


def require_runtime() -> None:
    """Require the runtime version used to compile these SL2610 exports."""
    try:
        installed_runtime = importlib.metadata.version("torq-runtime")
    except importlib.metadata.PackageNotFoundError as exc:
        raise MissingRequirementsError(
            f"torq-runtime {_RUNTIME_VERSION} is required. Run: pip install -r "
            f"{Path(__file__).parent / 'requirements.txt'}"
        ) from exc
    if installed_runtime != _RUNTIME_VERSION:
        raise MissingRequirementsError(
            f"torq-runtime {_RUNTIME_VERSION} is required; found {installed_runtime}. "
            f"Run: pip install -r {Path(__file__).parent / 'requirements.txt'}"
        )


def model_path(variant: str, base_dir: str | Path | None = None) -> Path:
    """Return the downloaded VMFB for a variant such as 'yolo26n-320'."""
    for family, variants in VARIANTS.items():
        if f"{variant}-int8" in variants:
            root = default_models_dir() if base_dir is None else Path(base_dir)
            return root / REPOS[family] / "sl2610" / f"{variant}-int8" / "model.vmfb"
    raise ValueError(f"Unknown Ultralytics model variant: {variant}")


def _required_files(repo_id: str) -> tuple[str, ...]:
    family = _REPO_BY_NAME[repo_id.rsplit("/", 1)[-1]]
    return (
        "labels.json",
        *(f"sl2610/{variant}/{filename}"
          for variant in VARIANTS[family]
          for filename in ("model.vmfb", "metadata.json")),
    )


def _files_present(model_dir: Path) -> bool:
    repo_id = next((repo for repo in REPOS.values()
                    if model_dir.name == repo.rsplit("/", 1)[-1]), None)
    return repo_id is not None and all(
        (model_dir / name).is_file() for name in _required_files(repo_id)
    )


def _download(repo_id: str, base_dir: Path, *, revision: str | None = None) -> list[str]:
    available = set(list_hf_files(repo_id, revision=revision))
    required = _required_files(repo_id)
    missing = set(required) - available
    if missing:
        raise FileNotFoundError(f"Missing files in {repo_id}: {', '.join(sorted(missing))}")
    files = [*required, *(name for name in sorted(available) if name.startswith("samples/")
                          and name.lower().endswith((".jpg", ".jpeg", ".png", ".mp4")))]
    for name in files:
        download_from_hf(repo_id, name, base_dir=base_dir, revision=revision)
    return files


def setup_ultralytics(
    models: list[str] | None = None,
    *,
    base_dir: str | Path | None = None,
    model_version: str | None = None,
    no_update: bool = False,
) -> dict[str, Path]:
    """Download VMFBs, metadata, labels and sample media for selected families.

    The not-yet-tagged Hub repos use HEAD unless a revision is explicitly set.
    """
    selected = list(REPOS) if models is None else models
    unknown = set(selected) - REPOS.keys()
    if unknown:
        raise ValueError(f"Unknown model family: {', '.join(sorted(unknown))}")
    require_runtime()
    return setup_demo(
        {}, [REPOS[name] for name in selected],
        demo_name="object_detection_ultralytics",
        requirements=Path(__file__).parent / "requirements.txt",
        files_present=_files_present,
        download=_download,
        base_dir=base_dir,
        model_version=model_version,
        no_update=no_update,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", choices=tuple(REPOS),
                        help="Model families to fetch (default: both)")
    parser.add_argument("--model-version", help="Hugging Face revision or tag (default: HEAD)")
    parser.add_argument("--no-update", action="store_true",
                        help="Do not record a manifest or refresh files on later runs")
    add_logging_args(parser)
    args = parser.parse_args()
    configure_logging(args.logging)
    try:
        setup_ultralytics(args.models or None, model_version=args.model_version,
                           no_update=args.no_update)
    except (DownloadError, MissingRequirementsError, ValueError) as exc:
        logger.error("%s", exc)
        if exc.__cause__:
            logger.error("Caused by: %s", exc.__cause__)
        sys.exit(1)
