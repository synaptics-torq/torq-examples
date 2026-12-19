# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Speaker diarization + transcription demo (MelFastDiaPer v8 + RedimNet + Moonshine streaming).

Answers "who spoke when, and what did they say" for a WAV file:

  1. The segmentation model (MelFastDiaPer v8 on the NPU) finds up to 3 local speakers
     in each 10 s chunk. It also finds the speech, so the demo does not use a separate VAD.
  2. RedimNet (on the NPU) embeds the speech of each local speaker.
  3. The embeddings are clustered into speakers (pyannote 3.1 algorithm), and the
     chunks become speaker turns.
  4. Moonshine (on the NPU) transcribes each turn.

The log-mel models (MelFastDiaPer v8, MelResNet34 v7) give 500 frames of 20 ms for each
chunk; ``run_model.py`` computes their log-mel input (``melseg.py``). The segmentation
model can also be pyannote segmentation-3.0 (ONNX, on the CPU), with the same powerset
output and 589 frames for each chunk.

The segmentation model and RedimNet run in helper processes (``run_model.py``). A model
can need a different Python environment (ONNX Runtime, or another Torq runtime)
than the Moonshine VMFBs. The NPU serves one process at a time, so each helper
finishes before the next model loads.
"""

import argparse
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "moonshine_streaming" / "src"))

import numpy as np
import soundfile as sf
from tokenizers import Tokenizer

from infer import resample  # noqa: E402 (moonshine_streaming/src)
from runner import MoonshineStaticStreamingModel, find_asset  # noqa: E402
from segments import (Turn, build_turns, chunk_starts, cluster,  # noqa: E402
                      combine_embeddings, embedding_inputs, local_speakers)
from moonshine_streaming.setup_demo import local_moonshine_streaming_model_dir  # noqa: E402
from utils.inference import add_common_inference_args  # noqa: E402
from utils.log import configure_logging  # noqa: E402
from utils.npu import configure_npu_userspace_frequency  # noqa: E402

logger = logging.getLogger("speaker_diarization")

SAMPLE_RATE = 16000
SPEAKER_COLORS = ["\033[36m", "\033[33m", "\033[35m", "\033[32m", "\033[34m", "\033[31m"]


# ── Audio ────────────────────────────────────────────────────────────────────

def load_audio(path: str) -> np.ndarray:
    """Read a WAV file as 16 kHz float32 mono."""
    data, sr = sf.read(path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    return resample(data.astype(np.float32), sr, SAMPLE_RATE)


def _fmt(samples: int) -> str:
    minutes, tenths = divmod(round(samples * 10 / SAMPLE_RATE), 600)
    return f"{minutes:02d}:{tenths / 10:04.1f}"


# ── Speaker turns (helper processes) ─────────────────────────────────────────

def _helper_env(pythonpath: str) -> dict:
    """Environment for the helper process. An empty ``pythonpath`` removes
    PYTHONPATH, so that the helper uses the runtime installed in the venv."""
    env = dict(os.environ)
    if pythonpath:
        env["PYTHONPATH"] = pythonpath
    else:
        env.pop("PYTHONPATH", None)
    return env


def run_model(model: str, python: str, pythonpath: str, args: argparse.Namespace,
              **arrays: np.ndarray) -> np.ndarray:
    """Run ``run_model.py`` on ``model`` and return its outputs, one row per input.
    ``arrays`` are the helper inputs: ``inputs``, or ``audio`` and ``starts``."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cmd = [python, str(Path(__file__).with_name("run_model.py")), "--model", model,
               "--out", str(tmp / "out.npy"), "--tda", args.tda]
        for name, array in arrays.items():
            np.save(tmp / f"{name}.npy", array)
            cmd += [f"--{name}", str(tmp / f"{name}.npy")]
        subprocess.run(cmd, env=_helper_env(pythonpath), check=True,
                       stdout=subprocess.DEVNULL if not args.verbose else None)
        return np.load(tmp / "out.npy")


def segment(audio: np.ndarray, starts: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    """The segmentation model on the 10 s chunks: local speaker activity (chunks, frames, 3)."""
    logits = run_model(args.seg_model, args.seg_python, args.seg_pythonpath, args,
                       audio=audio, starts=starts)
    return local_speakers(logits)


def embed(audio: np.ndarray, starts: np.ndarray, seg: np.ndarray,
          args: argparse.Namespace) -> np.ndarray:
    """RedimNet embeddings of the local speakers (chunks, 3, dim); NaN for no speech."""
    win = int(args.embed_window * SAMPLE_RATE)
    inputs, owners = embedding_inputs(audio, starts, seg, win, args.max_pieces)
    rows = run_model(args.embed_model, args.embed_python, args.embed_pythonpath, args,
                     inputs=inputs)
    return combine_embeddings(rows, owners, len(starts))


def find_turns(audio: np.ndarray, args: argparse.Namespace) -> list[Turn]:
    """Segmentation, RedimNet embeddings and clustering: the speaker turns of ``audio``."""
    starts = chunk_starts(len(audio), int(args.seg_step * SAMPLE_RATE))
    seg = segment(audio, starts, args)
    if not seg.any():
        return []
    emb = embed(audio, starts, seg, args)
    min_size = args.min_cluster_size or max(1, round(20 / args.seg_step))
    hard = cluster(seg, emb, args.cluster_threshold, min_size, args.num_speakers)
    turns = build_turns(seg, hard, starts, len(audio), int(args.max_gap * SAMPLE_RATE),
                        int(args.min_turn * SAMPLE_RATE))
    logger.info("%d chunks, %d speakers", len(starts),
                max((t.speaker + 1 for t in turns), default=0))
    return turns


# ── Transcription ────────────────────────────────────────────────────────────

def _chunk_at(audio: np.ndarray, pos: int, size: int) -> np.ndarray:
    """``size`` samples from ``pos``; zero-padded outside ``audio``."""
    lo, hi = max(pos, 0), min(pos + size, len(audio))
    out = np.zeros(size, dtype=np.float32)
    if hi > lo:
        out[lo - pos:hi - pos] = audio[lo:hi]
    return out


def _warm_up(model, state, audio: np.ndarray, pos: int):
    """Feed the warm-up chunks that come just before ``pos`` into a fresh state.
    The encoder output comes ``warmup_chunks`` chunks after its input, and the
    first outputs after a reset (the empty buffers) are discarded. So this audio
    is transcribed: it is a pre-roll, so that the first word of a turn is not
    clipped."""
    for i in range(model.warmup_chunks, 0, -1):
        model.process_audio_chunk(state, _chunk_at(audio, pos - i * model.chunk_len, model.chunk_len))


def _finish(model, state, tokenizer) -> str:
    """Flush the encoder lookahead and decode the buffered audio."""
    model.encode(state, is_final=True)
    return tokenizer.decode(model.decode(state), skip_special_tokens=True).strip()


def _quietest_cut(audio: np.ndarray, start: int, max_chunks: int, chunk: int) -> int:
    """The chunk boundary in the second half of ``max_chunks`` chunks after
    ``start`` with the least energy around it, so a cut falls between words."""
    def energy(k):
        mid = start + k * chunk
        return float(np.mean(audio[mid - chunk // 2:mid + chunk // 2] ** 2))
    return start + chunk * min(range(max_chunks // 2, max_chunks + 1), key=energy)


def _pieces(audio: np.ndarray, turn: Turn, model) -> list[tuple[int, int]]:
    """Split a turn into pieces that fit in the Moonshine cross-KV memory
    (``max_memory_len`` frames, minus the frames of the final flush)."""
    max_chunks = model.max_memory_len // model.feature_stride - model.warmup_chunks
    pieces, pos = [], turn.start
    while turn.end - pos > max_chunks * model.chunk_len:
        cut = _quietest_cut(audio, pos, max_chunks, model.chunk_len)
        pieces.append((pos, cut))
        pos = cut
    pieces.append((pos, turn.end))
    return pieces


def _transcribe_piece(model, state, tokenizer, audio: np.ndarray, start: int, end: int,
                      warm_up: bool) -> str:
    """Only the first piece of a turn gets the warm-up audio: the encoder transcribes
    it, and the piece before a cut already has it."""
    state.reset()
    if warm_up:
        _warm_up(model, state, audio, start)
    for pos in range(start, end, model.chunk_len):
        model.process_audio_chunk(state, _chunk_at(audio, pos, model.chunk_len))
    return _finish(model, state, tokenizer)


def transcribe_turn(model, state, tokenizer, audio: np.ndarray, turn: Turn) -> str:
    """Transcribe one turn, in pieces when it is longer than Moonshine can hold."""
    texts = [_transcribe_piece(model, state, tokenizer, audio, start, end, i == 0)
             for i, (start, end) in enumerate(_pieces(audio, turn, model))]
    return " ".join(t for t in texts if t)


def load_asr(args: argparse.Namespace):
    runtime_flags = [f"--torq_device_allocator={args.tda}"] + (args.runtime_flags or [])
    model = MoonshineStaticStreamingModel(args.model_dir, runtime_flags=runtime_flags,
                                          device_io=args.device_io or args.tda == "dmabuf")
    tokenizer = Tokenizer.from_file(find_asset(model.model_dir, "tokenizer.json"))
    return model, tokenizer


def print_turn(turn: Turn, text: str):
    color = SPEAKER_COLORS[turn.speaker % len(SPEAKER_COLORS)]
    print(f"[{_fmt(turn.start)} - {_fmt(turn.end)}] {color}Speaker {turn.speaker + 1}\033[0m: "
          f"{text if text else '(no words)'}", flush=True)


# ── Entry point ──────────────────────────────────────────────────────────────

def run(args: argparse.Namespace):
    audio = load_audio(args.wav)
    logger.info("Diarizing %s (%.1fs)", args.wav, len(audio) / SAMPLE_RATE)

    t0    = time.perf_counter()
    turns = find_turns(audio, args)
    t1    = time.perf_counter()
    if not turns:
        print("No speech found.")
        return

    model, tokenizer = load_asr(args)
    state = model.create_state()
    t2    = time.perf_counter()
    for turn in turns:
        print_turn(turn, transcribe_turn(model, state, tokenizer, audio, turn))
    t3    = time.perf_counter()

    if args.verbose:
        audio_s = len(audio) / SAMPLE_RATE
        print(f"\n[verbose] diarization {t1 - t0:.1f}s (incl. model loads), "
              f"transcription {t3 - t2:.1f}s, RTF {(t1 - t0 + t3 - t2) / audio_s:.2f}x "
              f"over {audio_s:.1f}s audio", file=sys.stderr)


def main(args: argparse.Namespace):
    if not os.path.isfile(args.wav):
        sys.exit(f"WAV file {args.wav} not found.")
    ok, message = configure_npu_userspace_frequency("max")
    print(f"[NPU] {message}")
    try:
        run(args)
    finally:
        ok, message = configure_npu_userspace_frequency("min")
        print(f"[NPU] {message}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Speaker diarization + transcription (MelFastDiaPer v8 + RedimNet + Moonshine)")
    parser.add_argument("--wav",            required=True,                  help="WAV file to diarize and transcribe")
    parser.add_argument("--seg-model",      required=True,                  help="Segmentation model: MelFastDiaPer v8 or MelResNet34 v7 .vmfb (NPU), or segmentation-3.0 .onnx (CPU)")
    parser.add_argument("--embed-model",    required=True,                  help="RedimNet speaker-embedding model: .vmfb (NPU) or .onnx (CPU)")
    parser.add_argument("-m", "--model-dir", default=None, metavar="DIR",   help="Moonshine streaming model dir (default: the one setup_demos.py downloaded)")
    parser.add_argument("--num-speakers",   type=int,   default=None,       help="Number of speakers, if known (default: found with --cluster-threshold)")
    parser.add_argument("--cluster-threshold", type=float, default=0.6,     help="Centroid-linkage distance at which clusters stop to merge; decrease it to find more speakers (default: %(default)s)")
    parser.add_argument("--min-cluster-size", type=int, default=None,       help="Clusters with fewer embeddings join the nearest large cluster (default: 20 / --seg-step)")
    parser.add_argument("--seg-step",       type=float, default=2.0,        help="Step between the 10 s segmentation chunks in seconds (default: %(default)s)")
    parser.add_argument("--embed-window",   type=float, default=2.0,        help="RedimNet input in seconds; must match the RedimNet model (default: %(default)s)")
    parser.add_argument("--max-pieces",     type=int,   default=5,          help="Most RedimNet inputs for one speaker in one chunk (default: %(default)s)")
    parser.add_argument("--max-gap",        type=float, default=0.5,        help="Pause in seconds or less that joins two turns of one speaker (default: %(default)s)")
    parser.add_argument("--min-turn",       type=float, default=0.3,        help="Shortest speaker turn in seconds; shorter ones are removed (default: %(default)s)")
    parser.add_argument("--seg-python",     default=sys.executable,         help="Python for the segmentation helper process; it needs onnxruntime for an .onnx model (default: this one)")
    parser.add_argument("--seg-pythonpath", default="",                     help="PYTHONPATH for the segmentation helper; empty uses the venv runtime (default: empty)")
    parser.add_argument("--embed-python",   default=sys.executable,         help="Python for the RedimNet helper process (default: this one)")
    parser.add_argument("--embed-pythonpath", default="",                   help="PYTHONPATH for the RedimNet helper; empty uses the venv runtime (default: empty)")
    parser.add_argument("--verbose",        action="store_true",            help="Print helper output and a timing summary")
    add_common_inference_args(parser, with_threads=False, device_io_default=False,
                              device_io_help="Use device-backed inputs and outputs (enabled automatically with --tda dmabuf)")
    args = parser.parse_args()
    configure_logging(args.logging)
    if args.model_dir is None:
        model_dir = local_moonshine_streaming_model_dir()
        if model_dir is None:
            parser.error("no local Moonshine streaming model found; pass -m/--model-dir or run "
                         "`python setup_demos.py moonshine_streaming` from torq-examples root")
        args.model_dir = str(model_dir)
    main(args)
