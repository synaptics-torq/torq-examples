# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import logging
import sys
from pathlib import Path
from typing import Final

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.download import default_models_dir, download_from_hf, resolve_repo_id
from utils.model_setup import demo_main, download_models, ensure_demo_models, setup_demo

logger = logging.getLogger("opus_mt.setup")

OPUS_MT_HF_REPO_MAP: Final[dict[str, str]] = {
    "en-es": "Synaptics/opus-mt-en-es-w8a8-torq",
    "en-zh": "Synaptics/opus-mt-en-zh-w8a8-torq",
    "en-ja": "Synaptics/opus-mt-en-ja-w8a8-torq",
    "ko-en": "Synaptics/opus-mt-ko-en-w8a8-torq",
}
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


def _has_opus_mt_files(model_dir: Path) -> bool:
    return all((model_dir / filename).exists() for filename in _OPUS_MT_REQUIRED_FILES)


def _download_opus_mt(
    repo_id: str,
    base_dir: Path,
    *,
    revision: str | None = None,
) -> list[str]:
    """Download all required OPUS-MT files; return the manifest file list."""
    for filename in _OPUS_MT_REQUIRED_FILES:
        download_from_hf(repo_id, filename, base_dir=base_dir, revision=revision)
    return list(_OPUS_MT_REQUIRED_FILES)


def download_opus_mt(
    models: list[str] | None = None,
    *,
    base_dir: str | Path | None = None,
    model_version: str | None = None,
    no_update: bool = False,
) -> dict[str, Path]:
    """Download/refresh the given OPUS-MT models; return ``{name: model_dir}``.

    Version selection, ``name:version`` specs and ``no_update`` are handled by
    :func:`utils.model_setup.download_models`. Unlike :func:`setup_opus_mt`,
    this does not check demo requirements.
    """
    if models is None:
        models = _DEFAULT_MODELS
    return download_models(
        OPUS_MT_HF_REPO_MAP,
        models,
        files_present=_has_opus_mt_files,
        download=_download_opus_mt,
        label="opus_mt",
        base_dir=base_dir,
        model_version=model_version,
        no_update=no_update,
    )


def local_opus_mt_model_dir(
    model: str | None = None,
    *,
    base_dir: str | Path | None = None,
) -> Path | None:
    """Return the local OPUS-MT model dir to default ``-m``/``--model-dir`` to.

    Looks for the complete required file set; with no ``model``, tries the
    built-in repos in repo-map order.
    """
    if base_dir is None:
        base_dir = default_models_dir()
    if model is not None:
        repo_ids = [resolve_repo_id(model, OPUS_MT_HF_REPO_MAP)]
    else:
        repo_ids = list(dict.fromkeys(OPUS_MT_HF_REPO_MAP.values()))
    for repo_id in repo_ids:
        model_dir = Path(base_dir) / repo_id
        if _has_opus_mt_files(model_dir):
            return model_dir
    return None


def ensure_opus_mt_models(
    model_dir: str | Path,
    *,
    refresh: bool = True,
) -> None:
    """Verify/refresh the OPUS-MT models in ``model_dir`` before inference.

    Delegates to :func:`utils.model_setup.ensure_demo_models`. Refresh failures
    are logged, not raised, so inference can still proceed on whatever is
    available locally.
    """
    ensure_demo_models(
        model_dir,
        refresh=refresh,
        demo_name="opus_mt",
        files_present=_has_opus_mt_files,
        download=_download_opus_mt,
    )


def setup_opus_mt(
    models: list[str] | None = None,
    model_version: str | None = None,
    no_update: bool = False,
):
    """Set up the OPUS-MT demo (check requirements, then download/refresh)."""
    if models is None:
        models = _DEFAULT_MODELS
    return setup_demo(
        OPUS_MT_HF_REPO_MAP,
        models,
        demo_name="opus_mt",
        requirements=Path(__file__).parent / "requirements.txt",
        files_present=_has_opus_mt_files,
        download=_download_opus_mt,
        model_version=model_version,
        no_update=no_update,
    )


if __name__ == "__main__":
    demo_main(
        setup_opus_mt,
        description="Download OPUS-MT model files.",
        default_models=_DEFAULT_MODELS,
        repo_map=OPUS_MT_HF_REPO_MAP,
    )
