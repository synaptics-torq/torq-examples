# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import logging
import sys
from pathlib import Path
from typing import Final

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.download import default_models_dir, download_from_hf, read_manifest, resolve_repo_id
from utils.model_setup import demo_main, download_models, ensure_demo_models, setup_demo

logger = logging.getLogger("opus_mt.setup")

# One repo holds every language pair, each in its own folder (en-es/, en-zh/, ...).
OPUS_MT_HF_REPO: Final[str] = "Synaptics/opus-mt-w8a8-torq"
LANGUAGE_PAIRS: Final[tuple[str, ...]] = ("en-es", "en-zh", "en-ja", "en-ko", "ko-en")
OPUS_MT_HF_REPO_MAP: Final[dict[str, str]] = {pair: OPUS_MT_HF_REPO for pair in LANGUAGE_PAIRS}
_DEFAULT_MODELS: Final[list[str]] = ["en-es"]
# encoder/decoder.vmfb run on the NPU; encoder/decoder.onnx are the same graphs for the CPU option.
_OPUS_MT_REQUIRED_FILES: Final[tuple[str, ...]] = (
    "encoder.vmfb",
    "decoder.vmfb",
    "encoder.onnx",
    "decoder.onnx",
    "token_embeddings.npy",
    "position_embeddings.npy",
    "tokenizer.json",
    "opus_mt.json",
)
# A model whose two languages have separate vocabularies also ships a tokenizer for its output.
_PAIR_EXTRA_FILES: Final[dict[str, tuple[str, ...]]] = {
    "en-ko": ("target_tokenizer.json",),
}
_REPO_DIR_NAME: Final[str] = OPUS_MT_HF_REPO.split("/")[-1]


def _pair_files(pair: str) -> tuple[str, ...]:
    """File names inside the folder of ``pair``."""
    return _OPUS_MT_REQUIRED_FILES + _PAIR_EXTRA_FILES.get(pair, ())


def _has_opus_mt_files(model_dir: Path, pair: str | None = None) -> bool:
    """True when ``model_dir`` holds one complete model (the folder of ``pair``, if given)."""
    filenames = _pair_files(pair) if pair else _OPUS_MT_REQUIRED_FILES
    return all((Path(model_dir) / filename).exists() for filename in filenames)


def installed_pairs(repo_dir: str | Path) -> list[str]:
    """Language pairs whose folder under ``repo_dir`` is complete."""
    return [pair for pair in LANGUAGE_PAIRS if _has_opus_mt_files(Path(repo_dir) / pair, pair)]


def _tracked_pairs(repo_dir: Path) -> set[str]:
    """Language pairs listed in the manifest or complete on disk: a refresh keeps all of them."""
    manifest = read_manifest(repo_dir) or {}
    tracked = {name.split("/")[0] for name in manifest.get("files", []) if "/" in name}
    return (tracked | set(installed_pairs(repo_dir))) & set(LANGUAGE_PAIRS)


def _callbacks(pairs: list[str], repo_dir: str | Path | None = None):
    """The ``files_present`` / ``download`` pair for the shared setup helpers.

    In the built-in repo they work on the folders of ``pairs`` plus every pair that is already
    installed in ``repo_dir``, so adding a pair never drops another one. The installed pairs are
    noted here, up front: a refresh to a moved tag may clear the directory (and its manifest)
    before ``download`` runs. Any other repo is taken to hold a single model at its root.
    """
    wanted = list(dict.fromkeys(pairs))
    installed = _tracked_pairs(Path(repo_dir)) if repo_dir is not None else set()

    def files_present(model_dir: Path) -> bool:
        model_dir = Path(model_dir)
        if model_dir.name != _REPO_DIR_NAME:
            return _has_opus_mt_files(model_dir)
        return all(_has_opus_mt_files(model_dir / pair, pair) for pair in wanted)

    def download(repo_id: str, base_dir: Path, *, revision: str | None = None) -> list[str]:
        if repo_id != OPUS_MT_HF_REPO:
            filenames = list(_OPUS_MT_REQUIRED_FILES)
        else:
            repo_dir = Path(base_dir) / repo_id
            keep = sorted((installed | _tracked_pairs(repo_dir)) - set(wanted))
            filenames = [f"{pair}/{name}" for pair in wanted + keep for name in _pair_files(pair)]
        for filename in filenames:
            download_from_hf(repo_id, filename, base_dir=base_dir, revision=revision)
        return filenames

    return files_present, download


def _pairs_of(models: list[str]) -> list[str]:
    """The built-in language pairs among ``models`` (entries may be ``name:version``)."""
    names = [model.split(":", 1)[0] for model in models]
    return [name for name in names if name in LANGUAGE_PAIRS]


def download_opus_mt(
    models: list[str] | None = None,
    *,
    base_dir: str | Path | None = None,
    model_version: str | None = None,
    no_update: bool = False,
) -> dict[str, Path]:
    """Download/refresh the given language pairs; return ``{name: model_dir}``.

    Version selection, ``name:version`` specs and ``no_update`` are handled by
    :func:`utils.model_setup.download_models`. Unlike :func:`setup_opus_mt`,
    this does not check demo requirements.
    """
    if models is None:
        models = _DEFAULT_MODELS
    repo_dir = Path(base_dir if base_dir is not None else default_models_dir()) / OPUS_MT_HF_REPO
    files_present, download = _callbacks(_pairs_of(models), repo_dir)
    result = download_models(
        OPUS_MT_HF_REPO_MAP,
        models,
        files_present=files_present,
        download=download,
        label="opus_mt",
        base_dir=base_dir,
        model_version=model_version,
        no_update=no_update,
    )
    return {name: path / name if name in LANGUAGE_PAIRS else path for name, path in result.items()}


def local_opus_mt_model_dir(
    model: str | None = None,
    *,
    base_dir: str | Path | None = None,
) -> Path | None:
    """Return the local model dir to default ``-m``/``--model-dir`` to.

    ``model`` is a language pair (its folder in the built-in repo) or a repo id holding one
    model at its root. With no ``model``, the first complete language pair is returned.
    """
    if base_dir is None:
        base_dir = default_models_dir()
    base_dir = Path(base_dir)
    if model is not None and model not in LANGUAGE_PAIRS:
        model_dir = base_dir / resolve_repo_id(model, OPUS_MT_HF_REPO_MAP)
        return model_dir if _has_opus_mt_files(model_dir) else None
    for pair in [model] if model is not None else list(LANGUAGE_PAIRS):
        model_dir = base_dir / OPUS_MT_HF_REPO / pair
        if _has_opus_mt_files(model_dir, pair):
            return model_dir
    return None


def ensure_opus_mt_models(
    model_dir: str | Path,
    *,
    refresh: bool = True,
) -> None:
    """Verify/refresh the models in ``model_dir`` before inference.

    ``model_dir`` is a language-pair folder of the built-in repo (the manifest then lives one
    level up and covers every installed pair) or a directory holding one model. Delegates to
    :func:`utils.model_setup.ensure_demo_models`; refresh failures are logged, not raised, so
    inference can still proceed on whatever is available locally.
    """
    model_dir = Path(model_dir)
    in_repo = model_dir.name in LANGUAGE_PAIRS and model_dir.parent.name == _REPO_DIR_NAME
    files_present, download = _callbacks(
        [model_dir.name] if in_repo else [], model_dir.parent if in_repo else None
    )
    ensure_demo_models(
        model_dir.parent if in_repo else model_dir,
        refresh=refresh,
        demo_name="opus_mt",
        files_present=files_present,
        download=download,
    )


def setup_opus_mt(
    models: list[str] | None = None,
    model_version: str | None = None,
    no_update: bool = False,
):
    """Set up the OPUS-MT demo (check requirements, then download/refresh)."""
    if models is None:
        models = _DEFAULT_MODELS
    files_present, download = _callbacks(_pairs_of(models), default_models_dir() / OPUS_MT_HF_REPO)
    return setup_demo(
        OPUS_MT_HF_REPO_MAP,
        models,
        demo_name="opus_mt",
        requirements=Path(__file__).parent / "requirements.txt",
        files_present=files_present,
        download=download,
        model_version=model_version,
        no_update=no_update,
    )


if __name__ == "__main__":
    demo_main(
        setup_opus_mt,
        description="Download OPUS-MT model files (one folder per language pair).",
        default_models=_DEFAULT_MODELS,
        repo_map=OPUS_MT_HF_REPO_MAP,
    )
