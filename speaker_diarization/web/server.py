# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Web front end for the speaker diarization demo.

Serves a page on the local network. The page lists the clips of ``--clips``
(a folder with WAV files and ``clips.json``) and runs the chosen clip in one of
two modes:

  clip  ``src/diarize.py`` on the full clip. The page shows the speaker turns and
        the text while they arrive.
  live  ``src/stream.py --realtime --json``: the clip arrives at the speed of real
        time, as from a microphone. The server keeps each JSON event with its time
        from the start of the audio, so that the page can show the stream live and
        play it again in step with the audio.

When a clip has reference turns, the page also computes the diarization error rate.

Each run is a separate process, as on the command line: the NPU serves one process
at a time, and the process ends after the run. Only one run can be active. Finished
results go to ``results.json`` in the clips folder, so a clip shows again at once,
also after a restart. "Run again" makes a new run.

Uses only the Python standard library.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIARIZE = HERE.parent / "src" / "diarize.py"
STREAM = HERE.parent / "src" / "stream.py"
MODES = ("clip", "live")

ANSI = re.compile(r"\x1b\[[0-9;]*m")
TURN = re.compile(r"\[(\d+):(\d+\.\d) - (\d+):(\d+\.\d)\] Speaker (\d+): (.*)")
MODEL_TIME = re.compile(r"\[(\S+)\] (\d+) inputs in (\d+) ms")
SPEAKERS = re.compile(r"(\d+) chunks, (\d+) speakers")
TOTALS = re.compile(r"diarization ([\d.]+)s .*transcription ([\d.]+)s, RTF ([\d.]+)x")


# ── Runs ─────────────────────────────────────────────────────────────────────

class Run:
    """One run process and what the page needs to show of it."""

    mode = ""
    script = Path()

    def __init__(self, clip: dict, speakers: int | None):
        self.clip, self.speakers = clip, speakers
        self.state = {"clip": clip["id"], "speakers": speakers, "mode": self.mode,
                      "status": "running", "error": None, "started": time.time(),
                      "elapsed": 0.0, "log": []}

    def _log(self, line: str):
        self.state["log"] = (self.state["log"] + [line])[-30:]

    def view(self, since: int) -> dict:
        """The state for the page; ``since`` is the number of events it has."""
        if self.state["status"] == "running":
            self.state["elapsed"] = round(time.time() - self.state["started"], 1)
        return self.state

    def finish(self, returncode: int):
        self.state["elapsed"] = round(time.time() - self.state["started"], 1)
        if returncode != 0:
            self.state.update(status="error", error=f"{self.script.name} exit code {returncode}")
            return
        self.state.update(status="done", stage="done")


class ClipRun(Run):
    """``diarize.py`` on the full clip."""

    mode = "clip"
    script = DIARIZE

    def __init__(self, clip: dict, speakers: int | None):
        super().__init__(clip, speakers)
        self.state.update(stage="segmentation", turns=[], models={}, totals={}, num_speakers=None)

    def parse(self, line: str):
        """Update the state from one output line of diarize.py."""
        line = ANSI.sub("", line).rstrip()
        self._log(line)
        if m := TURN.search(line):
            self._add_turn(m)
        elif m := MODEL_TIME.search(line):
            self._add_model_time(m)
        elif m := SPEAKERS.search(line):
            self.state["num_speakers"] = int(m[2])
            self.state["stage"] = "transcription"
        elif m := TOTALS.search(line):
            self.state["totals"] = {"diarization": float(m[1]), "transcription": float(m[2]),
                                    "rtf": float(m[3])}

    def _add_turn(self, m: re.Match):
        start = int(m[1]) * 60 + float(m[2])
        end = int(m[3]) * 60 + float(m[4])
        text = "" if m[6] == "(no words)" else m[6]
        self.state["turns"].append([start, end, int(m[5]) - 1, text])

    def _add_model_time(self, m: re.Match):
        # diarize.py runs the segmentation model first, then RedimNet.
        kind = "embedding" if "segmentation" in self.state["models"] else "segmentation"
        self.state["models"][kind] = {"model": m[1], "inputs": int(m[2]), "ms": int(m[3])}
        self.state["stage"] = "embedding" if kind == "segmentation" else "clustering"


class LiveRun(Run):
    """``stream.py`` on the clip at the speed of real time. Each event gets ``t``: the
    seconds from the ``start`` event, which is also the time in the audio."""

    mode = "live"
    script = STREAM

    def __init__(self, clip: dict, speakers: int | None):
        super().__init__(clip, speakers)
        self.state.update(stage="loading", events=[])
        self.t0: float | None = None

    def parse(self, line: str):
        """Keep one JSON event of stream.py; other lines go to the log."""
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            return self._log(ANSI.sub("", line).rstrip())
        if event["event"] == "start":
            self.t0 = time.time()
            self.state["stage"] = "streaming"
        event["t"] = round(time.time() - self.t0, 2) if self.t0 else 0.0
        self.state["events"].append(event)

    def view(self, since: int) -> dict:
        state = super().view(since)
        audio_time = round(time.time() - self.t0, 2) if self.t0 else None
        return {**state, "events": state["events"][since:], "since": since, "audio_time": audio_time}


class Demo:
    """The clips, the active run and the finished results."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.clips_dir = Path(args.clips)
        self.clips = {c["id"]: c for c in json.loads((self.clips_dir / "clips.json").read_text())}
        self.results_file = self.clips_dir / "results.json"
        self.results = self._load_results()
        self.active: Run | None = None
        self.lock = threading.Lock()

    @staticmethod
    def _key(clip_id: str, speakers: int | None, mode: str) -> str:
        return f"{clip_id}|{speakers or ''}" + ("" if mode == "clip" else f"|{mode}")

    def _load_results(self) -> dict[str, dict]:
        """Finished runs of earlier server sessions, so that a clip shows at once."""
        if not self.results_file.exists():
            return {}
        return json.loads(self.results_file.read_text())

    def _save_result(self, key: str, state: dict):
        self.results[key] = state
        self.results_file.write_text(json.dumps(self.results))

    def command(self, run: Run) -> list[str]:
        a = self.args
        cmd = [a.python, "-u", str(run.script), "--wav", str(self.clips_dir / run.clip["file"]),
               "--seg-model", a.seg_model, "--seg-python", a.seg_python,
               "--seg-pythonpath", a.seg_pythonpath,
               "--embed-model", a.embed_model, "-m", a.model_dir]
        cmd += ["--verbose"] if run.mode == "clip" else ["--realtime", "--json"]
        return cmd + (["--num-speakers", str(run.speakers)] if run.speakers else [])

    def start(self, clip_id: str, speakers: int | None, mode: str, force: bool) -> dict:
        """Start a run, or return the cached result. Refuses while a run is active."""
        with self.lock:
            if self.active and self.active.state["status"] == "running":
                return {"busy": True, "clip": self.active.state["clip"], "mode": self.active.mode}
            key = self._key(clip_id, speakers, mode)
            if key in self.results and not force:
                return {**self.results[key], "cached": True}
            run = (ClipRun if mode == "clip" else LiveRun)(self.clips[clip_id], speakers)
            self.active = run
        threading.Thread(target=self._execute, args=(run, key), daemon=True).start()
        return run.view(0)

    def _execute(self, run: Run, key: str):
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        try:
            proc = subprocess.Popen(self.command(run), cwd=DIARIZE.parent.parent, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, env=env, errors="replace")
        except OSError as e:
            run.state.update(status="error", error=f"cannot start {run.script.name}: {e}")
            return
        for line in proc.stdout:
            run.parse(line)
        run.finish(proc.wait())
        if run.state["status"] == "done":
            self._save_result(key, run.state)

    def info(self) -> dict:
        """The segmentation model, for the labels of the page."""
        a = self.args
        unit = "NPU" if a.seg_model.endswith(".vmfb") else "CPU"
        return {"seg_name": a.seg_name or Path(a.seg_model).stem, "seg_unit": unit}

    def status(self, since: int) -> dict:
        if not self.active:
            return {"status": "idle"}
        return self.active.view(since)


# ── HTTP ─────────────────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    demo: Demo

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/":
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/clips":
            self._json(list(self.demo.clips.values()))
        elif path == "/api/info":
            self._json(self.demo.info())
        elif path == "/api/status":
            m = re.search(r"since=(\d+)", query)
            self._json(self.demo.status(int(m[1]) if m else 0))
        elif path.startswith("/audio/"):
            self._audio(path[len("/audio/"):])
        else:
            self._send(404, b"not found", "text/plain")

    def _audio(self, clip_id: str):
        """The WAV of a known clip, with byte ranges so that the browser can seek."""
        clip = self.demo.clips.get(clip_id)
        if clip is None:
            return self._send(404, b"not found", "text/plain")
        data = (self.demo.clips_dir / clip["file"]).read_bytes()
        m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if not m:
            return self._send(200, data, "audio/wav", {"Accept-Ranges": "bytes"})
        start = int(m[1] or 0)
        end = min(int(m[2]) if m[2] else len(data) - 1, len(data) - 1)
        self._send(206, data[start:end + 1], "audio/wav",
                   {"Accept-Ranges": "bytes", "Content-Range": f"bytes {start}-{end}/{len(data)}"})

    def do_POST(self):
        if self.path != "/api/run":
            return self._send(404, b"not found", "text/plain")
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if body.get("clip") not in self.demo.clips:
            return self._json({"error": "unknown clip"}, 400)
        mode = body.get("mode", "clip")
        if mode not in MODES:
            return self._json({"error": "unknown mode"}, 400)
        speakers = int(body["speakers"]) if body.get("speakers") else None
        self._json(self.demo.start(body["clip"], speakers, mode, bool(body.get("force"))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--clips",       required=True, help="Folder with the WAV files and clips.json")
    p.add_argument("--seg-model",   required=True, help="Segmentation model: segmentation-3.0 .onnx, or MelResNet34 v7 or MelFastDiaPer v8 .vmfb")
    p.add_argument("--seg-python",  default=sys.executable, help="Python for the segmentation helper")
    p.add_argument("--seg-pythonpath", default="", help="PYTHONPATH for the segmentation helper, for a\n"
                   "segmentation VMFB that needs another Torq runtime (default: empty)")
    p.add_argument("--seg-name",    default="", help="Name of the segmentation model on the page\n"
                   "(default: the file name without the extension)")
    p.add_argument("--embed-model", required=True, help="RedimNet model (.vmfb or .onnx)")
    p.add_argument("-m", "--model-dir", required=True, help="Moonshine streaming model dir")
    p.add_argument("--python",      default=sys.executable, help="Python that runs diarize.py and stream.py")
    p.add_argument("--host",        default="0.0.0.0", help="Address to listen on (default: %(default)s)")
    p.add_argument("--port",        type=int, default=8000, help="Port (default: %(default)s)")
    args = p.parse_args()
    Handler.demo = Demo(args)
    print(f"Speaker diarization demo on http://{args.host}:{args.port}/", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
