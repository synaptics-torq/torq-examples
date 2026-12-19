# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Live speaker diarization + transcription (streaming, with a fixed delay).

The audio arrives in steps of ``--seg-step`` s: a WAV file at the speed of real time
(``--realtime``) or as fast as possible. Each step:

  1. The segmentation model runs on the last 10 s. A log-mel model (MelFastDiaPer v8
     or MelResNet34 v7, ``.vmfb``) runs on the NPU in this process, because the NPU
     serves one process at a time. segmentation-3.0 (``.onnx``) runs in a helper
     process on the CPU (``run_model.py --serve``).
  2. RedimNet (NPU, this process) embeds the local speakers of the window.
  3. ``online.IncrementalDiarizer`` clusters all windows so far again. The frames
     that are ``--latency`` s old become final. When the new clustering changes the
     speakers of older frames, the older turns get the new speakers.
  4. The final frames give speaker turns. Moonshine (NPU, this process) transcribes
     the audio of the open turn while it becomes final, and shows a preview of the
     text. When the turn ends, its text is final.

The segmentation model, RedimNet and Moonshine share the NPU in this process. With
segmentation-3.0 on the CPU, the Moonshine work for the frames of a step runs while the
segmentation of the next step runs. Moonshine also uses the time before the next audio
block arrives. The output is lines on the terminal, or JSON events, one
for each line (``--json``), for the web page.
"""

import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from diarize import (SAMPLE_RATE, SPEAKER_COLORS, _chunk_at, _finish, _fmt, _helper_env,  # noqa: E402
                     _warm_up, load_asr, load_audio)
from online import IncrementalDiarizer, Update
from run_model import OnnxModel, VmfbModel, open_model
from segments import (CHUNK, FrameGrid, combine_embeddings, embedding_inputs, frame_grid,
                      local_speakers)
from moonshine_streaming.setup_demo import local_moonshine_streaming_model_dir  # noqa: E402
from utils.inference import add_common_inference_args  # noqa: E402
from utils.log import configure_logging  # noqa: E402
from utils.npu import configure_npu_userspace_frequency  # noqa: E402


# ── Audio ────────────────────────────────────────────────────────────────────

class AudioBuffer:
    """All audio of the stream so far; the capacity doubles as it grows."""

    def __init__(self):
        self.data = np.zeros(CHUNK, dtype=np.float32)
        self.size = 0

    def append(self, block: np.ndarray):
        if self.size + len(block) > len(self.data):
            data = np.zeros(max(2 * len(self.data), self.size + len(block)), dtype=np.float32)
            data[:self.size] = self.data[:self.size]
            self.data = data
        self.data[self.size:self.size + len(block)] = block
        self.size += len(block)

    @property
    def audio(self) -> np.ndarray:
        return self.data[:self.size]


def audio_steps(audio: np.ndarray, step: int, t0: float | None):
    """(end sample, block) for each step of ``audio``. With ``t0`` (``time.monotonic()``
    at the start of the stream), a block comes only when its audio would have been
    recorded."""
    for end in range(step, len(audio) + step, step):
        if t0 is not None:
            time.sleep(max(0.0, t0 + min(end, len(audio)) / SAMPLE_RATE - time.monotonic()))
        yield min(end, len(audio)), audio[end - step:end]


# ── Models ───────────────────────────────────────────────────────────────────

class SegmentationProcess:
    """segmentation-3.0 in a helper process that stays alive (``run_model.py --serve``).
    ``submit`` sends a window; ``result`` waits for its powerset logits (frames, 7)."""

    def __init__(self, args: argparse.Namespace):
        cmd = [args.seg_python, str(Path(__file__).with_name("run_model.py")), "--model", args.seg_model,
               "--serve", "--tda", args.tda, "--threads", str(args.seg_threads)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     env=_helper_env(args.seg_pythonpath))

    def submit(self, window: np.ndarray):
        self.proc.stdin.write(window.astype(np.float32).tobytes())
        self.proc.stdin.flush()

    def result(self) -> np.ndarray:
        size = np.frombuffer(self._read(4), np.int32)[0]
        return np.frombuffer(self._read(4 * size), np.float32).reshape(-1, 7)

    def _read(self, n: int) -> bytes:
        data = self.proc.stdout.read(n)
        if len(data) < n:
            raise RuntimeError("the segmentation helper process stopped")
        return data

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()


class SegmentationInProcess:
    """A ``.vmfb`` segmentation model on the NPU in this process, with the interface of
    ``SegmentationProcess``. ``result`` runs the model, so the Moonshine work of the step
    does not overlap it."""

    def __init__(self, args: argparse.Namespace):
        self.model = open_model(args.seg_model, "main_graph", args.seg_threads, args.tda)
        self.window = None

    def submit(self, window: np.ndarray):
        self.window = window

    def result(self) -> np.ndarray:
        return self.model(self.window.reshape(self.model.input_shape))[0]

    def close(self):
        pass


def open_segmentation(args: argparse.Namespace):
    """A ``.vmfb`` model runs in this process; an ``.onnx`` model in a helper process."""
    if Path(args.seg_model).suffix == ".vmfb":
        return SegmentationInProcess(args)
    return SegmentationProcess(args)


def probe_grid(seg_proc) -> FrameGrid:
    """The frame grid of the segmentation model: one window of silence. This also
    warms up the model before the stream starts."""
    seg_proc.submit(np.zeros(CHUNK, dtype=np.float32))
    return frame_grid(len(seg_proc.result()))


class Embedder:
    """RedimNet in this process: the embeddings (3, dim) of the local speakers of one
    window, NaN for a local speaker with no speech."""

    def __init__(self, args: argparse.Namespace):
        if Path(args.embed_model).suffix == ".onnx":
            self.model = OnnxModel(args.embed_model, args.seg_threads)
        else:
            self.model = VmfbModel(args.embed_model, "main_graph", args.tda)
        self.win = int(args.embed_window * SAMPLE_RATE)
        self.max_pieces = args.max_pieces
        self.dim = self._embed(np.zeros(self.win, dtype=np.float32)).shape[0]

    def _embed(self, x: np.ndarray) -> np.ndarray:
        return self.model(x.reshape(self.model.input_shape))[0]

    def __call__(self, window: np.ndarray, seg: np.ndarray) -> np.ndarray:
        inputs, owners = embedding_inputs(window, np.zeros(1, np.int64), seg[None], self.win,
                                          self.max_pieces)
        if len(inputs) == 0:
            return np.full((3, self.dim), np.nan)
        rows = np.stack([self._embed(x) for x in inputs])
        return combine_embeddings(rows, owners, 1)[0]


# ── Output ───────────────────────────────────────────────────────────────────

class Output:
    """Speaker numbers in order of first appearance, and the events of the stream:
    JSON lines (``--json``) or text lines on the terminal."""

    def __init__(self, as_json: bool):
        self.as_json = as_json
        self.names: dict[int, int] = {}

    def speaker(self, k: int) -> int:
        return self.names.setdefault(int(k), len(self.names))

    def _emit(self, event: dict):
        print(json.dumps(event), flush=True)

    def _runs(self, first: int, binary: np.ndarray, grid: FrameGrid) -> list[list]:
        """Speaker activity of frames ``first``... as runs [start s, end s, speaker]."""
        runs = []
        for k in np.flatnonzero(binary.any(axis=0)):
            edges = np.diff(np.concatenate([[0], binary[:, k], [0]]).astype(int))
            for on, off in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                runs.append([_frame_time(first + on, grid), _frame_time(first + off, grid),
                             self.speaker(k)])
        return runs

    def segments(self, update: Update, grid: FrameGrid):
        """The new final frames; and all older ones when the speakers changed."""
        if not self.as_json:
            return
        if update.history is not None:
            self._emit({"event": "history", "runs": self._runs(0, update.history, grid)})
        if len(update.binary):
            self._emit({"event": "segments", "runs": self._runs(update.first, update.binary, grid)})

    def relabel(self, turns: list["LiveTurn"]):
        """Turns that got another speaker from a new clustering."""
        if self.as_json:
            self._emit({"event": "relabel", "turns": [[t.id, self.speaker(t.speaker)] for t in turns]})
        else:
            for t in turns:
                print(f"  (the turn at {_fmt(t.start)} is now Speaker {self.speaker(t.speaker) + 1})",
                      flush=True)

    def turn(self, turn: "LiveTurn", final: bool):
        if self.as_json:
            self._emit({"event": "turn" if final else "partial", "id": turn.id,
                        "speaker": self.speaker(turn.speaker), "start": turn.start / SAMPLE_RATE,
                        "end": turn.end / SAMPLE_RATE, "text": turn.text()})
        else:
            k = self.speaker(turn.speaker)
            print(f"[{_fmt(turn.start)} - {_fmt(turn.end)}] {SPEAKER_COLORS[k % len(SPEAKER_COLORS)]}"
                  f"Speaker {k + 1}\033[0m: {turn.text() or '(no words)'}", flush=True)

    def start(self):
        """The models are loaded and the audio starts to arrive."""
        if self.as_json:
            self._emit({"event": "start"})

    def tick(self, audio_end: int, final_end: int, late: float):
        """``late``: seconds from the arrival of the next block to the end of this step."""
        if self.as_json:
            self._emit({"event": "tick", "audio": audio_end / SAMPLE_RATE,
                        "final": final_end / SAMPLE_RATE, "late": late})


def _frame_time(frame: int, grid: FrameGrid) -> float:
    """Frame boundary in seconds: the centre of the frame (as ``segments``)."""
    return round(grid.centre(frame) / SAMPLE_RATE, 3)


# ── Transcription ────────────────────────────────────────────────────────────

@dataclass
class LiveTurn:
    id: int
    speaker: int
    start: int                      # samples
    end: int                        # samples; grows while the turn is open
    fed: int = 0                    # audio up to here is in the Moonshine state
    pieces: list[str] = field(default_factory=list)   # final text of the full pieces
    preview: str = ""               # text of the piece in the Moonshine state
    shown: bool = False             # the output has a line of this turn

    def text(self) -> str:
        return " ".join(t for t in self.pieces + [self.preview] if t)


def _quietest_boundary(audio: np.ndarray, lo: int, hi: int, chunk: int) -> int:
    """The chunk boundary in ``lo``..``hi`` (steps of ``chunk``) with the least energy
    around it, so that a cut falls between words."""
    def energy(pos):
        return float(np.mean(audio[pos - chunk // 2:pos + chunk // 2] ** 2))
    return min(range(lo, hi + 1, chunk), key=energy)


class LiveTranscriber:
    """Speaker turns from the final frames, and their text from Moonshine.

    A frame goes to the speaker of the open turn while that speaker is active; else to
    the first active speaker. A new speaker, or a pause longer than ``max_gap``, ends
    the turn. A turn shorter than ``min_turn`` gets no Moonshine work and no line.

    ``add_frames`` only follows the turns. ``work`` does the Moonshine work: it
    transcribes the ended turns, then feeds the final audio of the open turn. A turn
    longer than the Moonshine memory goes in pieces. A piece ends at the quietest chunk
    boundary in the last quarter of the memory; the open turn waits at the start of
    that quarter until its final audio reaches the end of the memory. Only the first
    piece of a turn gets the warm-up audio: the encoder transcribes it, and the piece
    before a cut already has it."""

    def __init__(self, model, tokenizer, buffer: AudioBuffer, out: Output, grid: FrameGrid,
                 args: argparse.Namespace):
        self.model, self.tokenizer, self.buffer, self.out, self.grid = model, tokenizer, buffer, out, grid
        self.state = model.create_state()
        self.max_gap = int(args.max_gap * SAMPLE_RATE)
        self.min_turn = int(args.min_turn * SAMPLE_RATE)
        self.max_chunks = model.max_memory_len // model.feature_stride - model.warmup_chunks
        self.turn: LiveTurn | None = None       # the open turn
        self.ended: list[LiveTurn] = []         # ended turns that wait for Moonshine
        self.turns: list[LiveTurn] = []         # all turns except the dropped ones
        self.num_turns = 0
        self.final_end = 0          # samples: the frames up to here are final
        self.active: LiveTurn | None = None     # the turn of the piece in the Moonshine state
        self.piece_start = 0
        self.cut: int | None = None             # the end of the piece, when it is known
        self.previewed = 0          # ``fed`` of the active turn at the last preview

    # Turns.

    def add_frames(self, first: int, binary: np.ndarray):
        """Follow the speaker of each final frame; open and end turns."""
        for i, row in enumerate(binary):
            centre = self.grid.centre(first + i)
            active = np.flatnonzero(row)
            if self.turn is not None and centre - self.turn.end > self.max_gap:
                self._end_turn()
            if len(active):
                self._extend(active, centre)
        self.final_end = max(self.final_end, self.grid.centre(first + len(binary)))

    def _extend(self, active: np.ndarray, centre: int):
        if self.turn is not None and self.turn.speaker not in active:
            self._end_turn()
        if self.turn is None:
            self.turn = LiveTurn(self.num_turns, int(active[0]), centre - self.grid.step // 2, centre)
            self.num_turns += 1
            self.turns.append(self.turn)
        self.turn.end = centre + self.grid.step // 2

    def _end_turn(self):
        """The open turn waits for Moonshine; a turn shorter than ``min_turn`` is dropped
        (Moonshine starts on a turn only when it has ``min_turn``)."""
        turn, self.turn = self.turn, None
        if turn.end - turn.start < self.min_turn:
            self.turns.pop()        # the open turn is the last one
        else:
            self.ended.append(turn)

    def relabel(self, history: np.ndarray):
        """Give each turn the speaker with the most final frames in it (``history``:
        (frames, speakers) from frame 0). Shows the turns that changed and have a line."""
        changed, step, half = [], self.grid.step, self.grid.dur // 2
        for turn in self.turns:
            lo = max(0, (turn.start - half) // step)
            counts = history[lo:(turn.end - half) // step].sum(axis=0)
            if counts.any() and int(np.argmax(counts)) != turn.speaker:
                turn.speaker = int(np.argmax(counts))
                changed.append(turn)
        if any(t.shown for t in changed):
            self.out.relabel([t for t in changed if t.shown])

    # Moonshine.

    def work(self, deadline: float = math.inf):
        """Moonshine work until ``deadline`` (``time.monotonic()``): the ended turns,
        then the final audio of the open turn."""
        while self.ended:
            if not self._feed(self.ended[0], self.ended[0].end, True, deadline) or time.monotonic() >= deadline:
                return
            self._finish_turn(self.ended.pop(0))
        turn = self.turn
        if turn is not None and turn.end - turn.start >= self.min_turn:
            self._feed(turn, min(turn.end, self.final_end), False, deadline)

    def preview(self):
        """Show the text of the open turn so far, when it has new audio (JSON output only)."""
        turn = self.turn
        if (not self.out.as_json or turn is None or self.active is not turn
                or turn.fed in (self.previewed, self.piece_start) or self.state.cross_kv_fill == 0):
            return
        self.previewed = turn.fed
        tokens = self.model.decode(self.state)
        turn.preview = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        self._show(turn, final=False)

    def close(self):
        """End of the stream: transcribe all turns."""
        if self.turn is not None:
            self._end_turn()
        self.work()

    def _start_piece(self, turn: LiveTurn, pos: int):
        self.state.reset()
        turn.fed = self.piece_start = pos
        self.active, self.cut = turn, None

    def _start_turn(self, turn: LiveTurn):
        self._start_piece(turn, turn.start)
        _warm_up(self.model, self.state, self.buffer.audio, turn.start)

    def _next_piece(self, turn: LiveTurn):
        """End the piece at the cut and show its text (JSON output); the next piece starts
        at the cut."""
        turn.pieces.append(_finish(self.model, self.state, self.tokenizer))
        turn.preview = ""
        if self.out.as_json:
            self._show(turn, final=False)
        self._start_piece(turn, turn.fed)

    def _piece_limit(self, upto: int, ended: bool) -> int:
        """How far the piece in the Moonshine state can go with the audio up to ``upto``."""
        size = self.model.chunk_len
        hold = self.piece_start + size * (3 * self.max_chunks // 4)
        full = self.piece_start + size * self.max_chunks
        if self.cut is None and upto >= full:
            self.cut = _quietest_boundary(self.buffer.audio, hold, full, size)
        if self.cut is not None:
            return self.cut
        return upto if ended else min(upto, hold)

    def _feed(self, turn: LiveTurn, upto: int, ended: bool, deadline: float) -> bool:
        """Feed the full chunks of ``turn`` up to ``upto`` into Moonshine. Returns False
        when the deadline stops it first."""
        size = self.model.chunk_len
        while time.monotonic() < deadline:
            if self.active is not turn:
                self._start_turn(turn)
                continue
            limit = self._piece_limit(upto, ended)
            if self.cut is not None and turn.fed >= self.cut:
                self._next_piece(turn)
                continue
            if turn.fed + size > limit:
                return True
            self.model.process_audio_chunk(self.state, _chunk_at(self.buffer.audio, turn.fed, size))
            turn.fed += size
        return False

    def _finish_turn(self, turn: LiveTurn):
        """Feed the last part chunk of an ended turn, decode, and show the text."""
        if turn.fed < turn.end:
            self.model.process_audio_chunk(self.state, _chunk_at(self.buffer.audio, turn.fed, self.model.chunk_len))
        turn.pieces.append(_finish(self.model, self.state, self.tokenizer))
        turn.preview = ""
        self.active = None
        self._show(turn, final=True)

    def _show(self, turn: LiveTurn, final: bool):
        turn.shown = True
        self.out.turn(turn, final)


# ── Entry point ──────────────────────────────────────────────────────────────

def make_diarizer(args: argparse.Namespace, grid: FrameGrid) -> IncrementalDiarizer:
    min_size = args.min_cluster_size or max(1, round(20 / args.seg_step))
    return IncrementalDiarizer(args.cluster_threshold, min_size,
                               round(args.latency * SAMPLE_RATE / grid.step), args.num_speakers)


class Pipeline:
    """The models and the state of one stream. ``times`` has the seconds of each stage."""

    def __init__(self, args: argparse.Namespace, out: Output):
        self.seg_proc, self.embedder = open_segmentation(args), Embedder(args)
        self.grid = probe_grid(self.seg_proc)
        model, tokenizer = load_asr(args)
        self.buffer, self.diarizer, self.out = AudioBuffer(), make_diarizer(args, self.grid), out
        self.asr = LiveTranscriber(model, tokenizer, self.buffer, out, self.grid, args)
        self.times = {"segmentation wait": 0.0, "RedimNet": 0.0, "clustering": 0.0, "Moonshine": 0.0}

    def _timed(self, stage: str, fn, *fn_args):
        t = time.perf_counter()
        result = fn(*fn_args)
        self.times[stage] += time.perf_counter() - t
        return result

    def _apply(self, update: Update):
        """Show the new final frames, correct the older turns, and follow the new frames
        (no Moonshine work)."""
        self.out.segments(update, self.grid)
        if update.history is not None:
            self.asr.relabel(update.history)
        self.asr.add_frames(update.first, update.binary)

    def step(self, end: int, block: np.ndarray, next_block: float):
        """One step: the audio up to sample ``end`` has arrived. The next block arrives
        at ``next_block`` (``time.monotonic()``); Moonshine uses the time until then."""
        self.buffer.append(block)
        window = _chunk_at(self.buffer.audio, end - CHUNK, CHUNK)
        self.seg_proc.submit(window)
        self._timed("Moonshine", self.asr.work)  # NPU work while the CPU runs an .onnx segmentation
        self._timed("Moonshine", self.asr.preview)
        seg = local_speakers(self._timed("segmentation wait", self.seg_proc.result)[None])[0]
        emb = self._timed("RedimNet", self.embedder, window, seg)
        offset = round((end - CHUNK) / self.grid.step)
        update = self._timed("clustering", self.diarizer.push, seg, emb, offset)
        self._apply(update)
        self._timed("Moonshine", self.asr.work, next_block)

    def finish(self, num_samples: int):
        self._apply(self.diarizer.flush(self.grid.count(num_samples)))
        self.asr.close()

    def close(self):
        self.seg_proc.close()


def stream(audio: np.ndarray, args: argparse.Namespace, out: Output) -> dict:
    """Diarize and transcribe ``audio`` as a stream; returns timing figures."""
    pipe = Pipeline(args, out)
    stats = {"windows": 0, "lag_max": 0.0}
    step = int(args.seg_step * SAMPLE_RATE)
    out.start()
    t0 = time.monotonic()
    try:
        for end, block in audio_steps(audio, step, t0 if args.realtime else None):
            pipe.step(end, block, t0 + (end + step) / SAMPLE_RATE if args.realtime else 0.0)
            # Moonshine works until the next block arrives: the lag is the time past it
            late = max(0.0, time.monotonic() - t0 - (end + step) / SAMPLE_RATE)
            out.tick(end, pipe.asr.final_end, late)
            stats["windows"] += 1
            stats["lag_max"] = max(stats["lag_max"], late)
        pipe.finish(len(audio))
    finally:
        pipe.close()
    stats["wall"] = time.monotonic() - t0
    stats["times"] = pipe.times
    return stats


def main(args: argparse.Namespace):
    audio = load_audio(args.wav)
    out = Output(args.json)
    ok, message = configure_npu_userspace_frequency("max")
    print(f"[NPU] {message}", file=sys.stderr)
    try:
        stats = stream(audio, args, out)
    finally:
        ok, message = configure_npu_userspace_frequency("min")
        print(f"[NPU] {message}", file=sys.stderr)
    audio_s = len(audio) / SAMPLE_RATE
    summary = {"event": "done", "audio": audio_s, "wall": stats["wall"], "windows": stats["windows"],
               "lag_max": stats["lag_max"], "speakers": len(out.names), "times": stats["times"]}
    if args.json:
        print(json.dumps(summary), flush=True)
    else:
        print(f"\n[stream] {audio_s:.1f}s audio in {stats['wall']:.1f}s, {len(out.names)} speakers, "
              f"largest lag behind the next block {stats['lag_max']:.1f}s", file=sys.stderr)
        print("[stream] time: " + ", ".join(f"{k} {v:.1f}s" for k, v in stats["times"].items()),
              file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live speaker diarization + transcription (streaming)")
    parser.add_argument("--wav",            required=True,                  help="WAV file to stream")
    parser.add_argument("--realtime",       action="store_true",            help="Feed the audio at the speed of real time (default: as fast as possible)")
    parser.add_argument("--seg-model",      required=True,                  help="Segmentation model: MelFastDiaPer v8 or MelResNet34 v7 .vmfb (NPU), or segmentation-3.0 .onnx (CPU)")
    parser.add_argument("--embed-model",    required=True,                  help="RedimNet speaker-embedding model: .vmfb (NPU) or .onnx (CPU)")
    parser.add_argument("-m", "--model-dir", default=None, metavar="DIR",   help="Moonshine streaming model dir (default: the one setup_demos.py downloaded)")
    parser.add_argument("--latency",        type=float, default=3.0,        help="Delay in seconds before a frame is final; more delay is a little more accurate (default: %(default)s)")
    parser.add_argument("--seg-step",       type=float, default=2.0,        help="Step between the 10 s segmentation windows in seconds (default: %(default)s)")
    parser.add_argument("--num-speakers",   type=int,   default=None,       help="Most speakers (default: no limit)")
    parser.add_argument("--cluster-threshold", type=float, default=0.6,     help="Centroid-linkage distance at which clusters stop to merge, after 20 minutes; 0.1 higher in the first 10 minutes (default: %(default)s)")
    parser.add_argument("--min-cluster-size", type=int, default=None,       help="Clusters with fewer embeddings join the nearest large cluster (default: 20 / --seg-step)")
    parser.add_argument("--embed-window",   type=float, default=2.0,        help="RedimNet input in seconds; must match the RedimNet model (default: %(default)s)")
    parser.add_argument("--max-pieces",     type=int,   default=3,          help="Most RedimNet inputs for one speaker in one window (default: %(default)s)")
    parser.add_argument("--max-gap",        type=float, default=0.5,        help="A longer pause ends a turn, in seconds (default: %(default)s)")
    parser.add_argument("--min-turn",       type=float, default=0.3,        help="A shorter turn is dropped (no Moonshine work, no line), in seconds (default: %(default)s)")
    parser.add_argument("--seg-python",     default=sys.executable,         help="Python for the segmentation helper process; it needs onnxruntime (default: this one)")
    parser.add_argument("--seg-pythonpath", default="",                     help="PYTHONPATH for the segmentation helper; empty removes it (default: empty)")
    parser.add_argument("--seg-threads",    type=int,   default=2,          help="ONNX Runtime threads for segmentation-3.0 (default: %(default)s)")
    parser.add_argument("--json",           action="store_true",            help="Print JSON events, one for each line (for the web page)")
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
