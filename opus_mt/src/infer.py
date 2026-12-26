# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import argparse
import logging
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tokenizers import Tokenizer

from runner import CPU_FILES, NPU_FILES, OpusMTRunner
from opus_mt.setup_demo import (
    LANGUAGE_PAIRS,
    download_opus_mt,
    ensure_opus_mt_models,
    local_opus_mt_model_dir,
)
from utils.inference import add_common_inference_args
from utils.log import configure_logging
from utils.model_setup import resolve_default_model
from utils.runtime import cleanup_npu_after_inference, setup_npu_for_inference
from utils.version import warn_if_runtime_mismatch

GREEN = "\033[32m"
RESET = "\033[0m"

DEVICES = {
    "npu": ("NPU", "Torq NPU", NPU_FILES),
    "cpu": ("CPU", "ONNX Runtime on the Arm cores", CPU_FILES),
}
# Present when the target language has its own vocabulary: decodes the output ids.
TARGET_TOKENIZER_FILE = "target_tokenizer.json"
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_END = re.compile(r"(?<=[,;:，、；：])\s+|(?<=[—–])\s*")


def split_sentences(text: str) -> list[str]:
    """The model translates one sentence at a time; split a line at sentence ends."""
    return [s for s in (part.strip() for part in _SENTENCE_END.split(text)) if s]


def split_long_sentence(sentence: str, count_tokens, limit: int) -> list[str]:
    """Split a sentence that does not fit in one encoder pass into parts that do.

    ``count_tokens(text)`` is the number of source tokens of ``text``; every part has at most
    ``limit``. Parts end at clause boundaries (comma, semicolon, colon, dash) where possible and
    are kept about the same length; a clause that is too long by itself is split between words.
    """
    total = count_tokens(sentence)
    if total <= limit:
        return [sentence]
    clauses: list[str] = []
    for clause in (c.strip() for c in _CLAUSE_END.split(sentence)):
        if not clause:
            continue
        if count_tokens(clause) <= limit:
            clauses.append(clause)
            continue
        # no punctuation to go by: cut between words, into pieces of about equal length
        size = count_tokens(clause)
        goal = size / math.ceil(size / limit)
        group = ""
        for word in clause.split():
            longer = f"{group} {word}".strip()
            if group and count_tokens(longer) > limit:
                clauses.append(group)
                group = word
                continue
            group = longer
            if count_tokens(group) >= goal:
                clauses.append(group)
                group = ""
        if group:
            clauses.append(group)
    target = total / math.ceil(total / limit)
    parts: list[str] = []
    current = ""
    for clause in clauses:
        longer = f"{current} {clause}".strip()
        if current and count_tokens(longer) > limit:
            parts.append(current)
            current = clause
        else:
            current = longer
        if count_tokens(current) >= target:
            parts.append(current)
            current = ""
    if current:
        parts.append(current)
    return parts


def _joiner(previous: str) -> str:
    """Parts are joined with a space, except after Chinese or Japanese text."""
    last = ord(previous[-1]) if previous else 0
    cjk = 0x3000 <= last <= 0x30FF or 0x4E00 <= last <= 0x9FFF or 0xFF00 <= last <= 0xFFEF
    return "" if cjk else " "


def available_devices(model_dir: str | Path) -> list[str]:
    model_dir = Path(model_dir)
    return [d for d, (_, _, files) in DEVICES.items() if all((model_dir / f).is_file() for f in files)]


def choose_device(devices: list[str], *, ask=input) -> str:
    """Ask which device to run on (Enter takes the first one)."""
    print("Run on:")
    for i, device in enumerate(devices, 1):
        label, description, _ = DEVICES[device]
        print(f"  {i}) {label}  ({description})")
    while True:
        answer = ask("Choose [1]: ").strip().lower()
        if not answer:
            return devices[0]
        if answer.isdigit() and 1 <= int(answer) <= len(devices):
            return devices[int(answer) - 1]
        if answer in devices:
            return answer
        print(f"Please enter a number from 1 to {len(devices)}.")


def translate(
    text: str, runner: OpusMTRunner, tokenizer: Tokenizer, emit=None, detokenizer: Tokenizer | None = None
) -> dict:
    """Translate a line sentence by sentence; ``emit`` receives the text as it is decoded.

    A sentence longer than the encoder is translated in several parts (see
    :func:`split_long_sentence`), so nothing is dropped. ``detokenizer`` turns the output ids
    into text when the target language has its own vocabulary (default: ``tokenizer``).
    """
    emit = emit or (lambda piece: None)
    detokenizer = detokenizer or tokenizer
    pieces: list[str] = []
    stats = {
        "total_ms": 0.0, "first_token_ms": None, "decode_ms": 0.0, "decode_tokens": 0,
        "parts": 0, "cut": False,
    }

    def count_tokens(part: str) -> int:
        return len(tokenizer.encode(part).ids)

    parts = [
        part
        for sentence in split_sentences(text)
        for part in split_long_sentence(sentence, count_tokens, runner.source_room)
    ]
    for part in parts:
        generated: list[int] = []
        shown = _joiner(pieces[-1]) if pieces else ""
        if shown:
            emit(shown)
        prefix = shown
        for token in runner.stream(tokenizer.encode(part).ids):
            generated.append(token)
            current = prefix + detokenizer.decode(generated, skip_special_tokens=True).lstrip()
            # hold back a partial character or a rewrite of what is already on screen
            if current.startswith(shown) and not current.endswith("\ufffd"):
                emit(current[len(shown):])
                shown = current
        final = prefix + detokenizer.decode(generated, skip_special_tokens=True).strip()
        if final.startswith(shown):
            emit(final[len(shown):])
        pieces.append(final)
        if stats["first_token_ms"] is None:
            stats["first_token_ms"] = runner.time_to_first_token
        stats["total_ms"] += runner.last_infer_time
        stats["decode_ms"] += runner.last_infer_time - runner.time_to_first_token
        stats["decode_tokens"] += max(0, runner.generated_tokens - 1)
        stats["parts"] += 1
        stats["cut"] = stats["cut"] or runner.output_cut
    stats["text"] = "".join(pieces)
    return stats


def _print_translation(
    text: str, runner: OpusMTRunner, tokenizer: Tokenizer, detokenizer: Tokenizer | None = None
) -> None:
    def emit(piece: str) -> None:
        sys.stdout.write(piece)
        sys.stdout.flush()

    sys.stdout.write(GREEN)
    try:
        stats = translate(text, runner, tokenizer, emit, detokenizer)
    finally:
        sys.stdout.write(RESET + "\n")
    tps = stats["decode_tokens"] / stats["decode_ms"] * 1000 if stats["decode_ms"] > 0 else 0
    print(
        f"  ({stats['total_ms']:.0f} ms, TTFT: {stats['first_token_ms'] or 0:.0f} ms, "
        f"{tps:.1f} tok/s, {DEVICES[runner.device][0]})"
    )
    if stats["cut"]:
        print("  Note: a part of the translation reached the output length limit and was cut.")


class Session:
    """Keeps one device loaded; switching releases it first (one process, one NPU)."""

    def __init__(self, args: argparse.Namespace):
        self._args = args
        self._npu_configured = False
        self.runner: OpusMTRunner | None = None

    def load(self, device: str) -> None:
        args = self._args
        self.runner = None
        if device == "npu" and not self._npu_configured:
            setup_npu_for_inference()
            self._npu_configured = True
        runtime_flags = [f"--torq_device_allocator={args.tda}"] + (args.runtime_flags or [])
        self.runner = OpusMTRunner(
            args.model_dir,
            device,
            n_threads=args.threads,
            runtime_flags=runtime_flags,
            device_io=args.device_io or args.tda == "dmabuf",
        )

    def close(self) -> None:
        self.runner = None
        if self._npu_configured:
            cleanup_npu_after_inference()
            self._npu_configured = False


def main(args: argparse.Namespace):
    warn_if_runtime_mismatch()
    logger = logging.getLogger("OPUS-MT")
    ensure_opus_mt_models(args.model_dir, refresh=not args.no_refresh)

    devices = available_devices(args.model_dir)
    if not devices:
        sys.exit(f"No encoder/decoder models found in {args.model_dir}")
    interactive = not args.text and sys.stdin.isatty()
    device = args.device
    if device is None:
        device = choose_device(devices) if interactive and len(devices) > 1 else devices[0]
    if device not in devices:
        sys.exit(f"The {DEVICES[device][0]} models are missing from {args.model_dir}")

    tokenizer = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))
    target_tokenizer = Path(args.model_dir) / TARGET_TOKENIZER_FILE
    detokenizer = Tokenizer.from_file(str(target_tokenizer)) if target_tokenizer.is_file() else tokenizer
    session = Session(args)
    try:
        session.load(device)
        if args.text:
            for text in args.text:
                _print_translation(text, session.runner, tokenizer, detokenizer)
            return
        if interactive:
            cfg = session.runner.config
            source = cfg.get("source_language", "source")
            print(f"{source} to {cfg.get('target_language', 'target')} translation.")
            print(f"Type a sentence in {source} and press Enter. :npu / :cpu switch device, Ctrl+D exits.")
        while True:
            try:
                line = input("> " if interactive else "").strip()
            except EOFError:
                break
            if not line:
                continue
            if line in (":quit", ":q"):
                break
            if line in (":npu", ":cpu"):
                if line[1:] in devices:
                    session.load(line[1:])
                    print(f"Now running on the {DEVICES[line[1:]][0]}.")
                else:
                    print(f"The {DEVICES[line[1:]][0]} models are missing from {args.model_dir}")
                continue
            _print_translation(line, session.runner, tokenizer, detokenizer)
    except KeyboardInterrupt:
        logger.info("Stopped by user.")
    finally:
        session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Translate English text with OPUS-MT, on the Torq NPU or on the CPU."
    )
    parser.add_argument(
        "text",
        type=str,
        nargs="*",
        help="Sentences to translate (default: read them interactively)",
    )
    parser.add_argument(
        "-m",
        "--model-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="Path to the OPUS-MT model directory (default: the one setup_demo.py downloaded)",
    )
    parser.add_argument(
        "--lang",
        choices=list(LANGUAGE_PAIRS),
        default="en-es",
        help="Language pair to use when -m/--model-dir is not given (default: %(default)s)",
    )
    parser.add_argument(
        "--device",
        choices=list(DEVICES),
        default=None,
        help="Run on the NPU or on the CPU (default: ask at start-up; NPU when not interactive)",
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
                lambda: local_opus_mt_model_dir(args.lang),
                download=lambda: download_opus_mt([args.lang]),
                no_refresh=args.no_refresh,
                message=(
                    f"no local OPUS-MT {args.lang} model found; pass -m/--model-dir or run "
                    f"`python setup_demo.py {args.lang}` from the opus_mt directory"
                ),
            )
        )
    main(args)
