# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import soundfile as sf
from tokenizers import Tokenizer

from runner import MoonshineRunner
from moonshine.setup_demo import (
    download_moonshine,
    ensure_moonshine_models,
    local_moonshine_model_dir,
)
from utils.audio import resample
from utils.inference import add_common_inference_args
from utils.log import configure_logging
from utils.metrics import MetricsRun
from utils.model_setup import resolve_default_model
from utils.runtime import cleanup_npu_after_inference, setup_npu_for_inference
from utils.version import warn_if_runtime_mismatch

GREEN = "\033[32m"
RESET = "\033[0m"


class TranscriptionResult(NamedTuple):
    text: str
    audio_duration_ms: float


def _transcribe(
    wav: str | os.PathLike,
    runner: MoonshineRunner,
    tokenizer: Tokenizer,
) -> TranscriptionResult:
    data, sample_rate = sf.read(wav, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    # The model expects mono audio at its own rate; feeding e.g. 48 kHz
    # samples unconverted yields an empty transcription.
    data = resample(data, sample_rate, runner.input_freq)
    audio_duration_ms = len(data) / runner.input_freq * 1000
    audio = data.astype(np.float32)[np.newaxis, :]
    tokens = runner.run(audio)
    text = tokenizer.decode_batch(tokens.tolist(), skip_special_tokens=True)[0]
    return TranscriptionResult(text, audio_duration_ms)


def _print_result(result: TranscriptionResult, runner: MoonshineRunner, metrics=None) -> None:
    ttft = runner.time_to_first_token
    total = runner.last_infer_time
    decode_ms = total - ttft
    decode_tokens = max(0, runner.generated_tokens - 1)
    tps = decode_tokens / decode_ms * 1000 if decode_ms > 0 else 0
    rtf = total / result.audio_duration_ms if result.audio_duration_ms > 0 else 0
    if metrics is not None:
        metrics.add("latency", int(total * 1e6))
        metrics.add("real_time_factor", rtf * 100)
    print(
        f"{GREEN}Transcribed: {result.text}{RESET}"
        f"  ({total:.0f} ms, TTFT: {ttft:.0f} ms, "
        f"{tps:.1f} tok/s, RTF: {rtf:.2f})"
    )


def main(args: argparse.Namespace):
    warn_if_runtime_mismatch()
    logger = logging.getLogger("Moonshine")
    logger.info("Starting demo...")

    ensure_moonshine_models(args.model_dir, refresh=not args.no_refresh)

    setup_npu_for_inference()

    runtime_flags = [f"--torq_device_allocator={args.tda}"] + (args.runtime_flags or [])
    device_io = args.device_io or args.tda == "dmabuf"
    runner = MoonshineRunner(
        args.model_dir,
        n_threads=args.threads,
        runtime_flags=runtime_flags,
        device_io=device_io,
    )

    tokenizer_path = args.tokenizer
    if tokenizer_path is None:
        candidate = os.path.join(args.model_dir, "tokenizer.json")
        tokenizer_path = candidate if os.path.isfile(candidate) else "tokenizer.json"
    tokenizer = Tokenizer.from_file(tokenizer_path)

    try:
        with MetricsRun(args.metrics_out) as m:
            for wav in args.inputs:
                result = _transcribe(wav, runner, tokenizer)
                _print_result(result, runner, m)
    except KeyboardInterrupt:
        logger.info("Stopped by user.")
    finally:
        cleanup_npu_after_inference()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Moonshine speech-to-text inference.")
    parser.add_argument(
        "inputs",
        type=str,
        metavar="WAV",
        nargs="+",
        help="WAV files for inference",
    )
    parser.add_argument(
        "-m",
        "--model-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="Path to Moonshine model directory (default: the one setup_demo.py downloaded)",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to tokenizer.json (default: auto-detect in model dir)",
    )
    add_common_inference_args(
        parser,
        tda_default="dmabuf",
        device_io_default=False,
        device_io_help="Use device-backed inputs and outputs (enabled automatically with --tda dmabuf)",
    )
    args = parser.parse_args()
    configure_logging(args.logging)
    if args.model_dir is None:
        args.model_dir = str(
            resolve_default_model(
                parser,
                local_moonshine_model_dir,
                download=download_moonshine,
                no_refresh=args.no_refresh,
                message=(
                    "no local Moonshine model found; pass -m/--model-dir or run "
                    "`python setup_demos.py moonshine` from torq-examples root"
                ),
            )
        )
    main(args)
