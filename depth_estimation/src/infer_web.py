# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Depth from a browser's webcam: open the page this script serves on a laptop or phone.

The page captures the camera, crops the centre square, resizes it to the model size and posts each
frame as a JPEG. The board runs it on the NPU and returns the depth map as a grey JPEG.

The NPU runs one frame at a time. Requests are handled on separate threads, so the page keeps a
second frame on its way while one is being inferred: its upload and decoding overlap the running
inference and the frame rate is set by the NPU alone. Each reply says how long the frame waited for
the NPU (X-Wait-Ms) and how long the NPU sat idle before it (X-Idle-Ms); the page uses these to
send each frame so that it arrives just before the NPU is free.
"""

import argparse
import json
import logging
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from depth_estimation.src.common import add_cpu_args, add_size_arg, load_model, resolve_model_path, resolve_sizes
from depth_estimation.src.depth import DepthRange
from utils.log import configure_logging
from utils.runtime import cleanup_npu_after_inference
from utils.version import warn_if_runtime_mismatch

logger = logging.getLogger("depth_estimation.web")
PAGE = Path(__file__).parent / "web" / "index.html"
TLS_DIR = Path.home() / ".cache" / "torq-examples" / "depth_estimation_tls"


class Engine:
    """The loaded models; one accelerator, so frames run one at a time in arrival order."""

    def __init__(self):
        self.models = {}      # name -> (DepthModel, DepthRange), first one is the default
        self.lock = threading.Lock()
        self.last_done = 0.0  # perf_counter when the last inference finished
        self.frames = 0
        self.last_frame = 0.0

    def run(self, name: str, jpeg: bytes):
        """-> (grey JPEG bytes, size, timings in ms)"""
        import cv2
        import numpy as np

        model, depth_range = self.models[name]
        t0 = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("not a decodable image")
        x = model.preprocess(bgr[..., ::-1])
        t1 = time.perf_counter()
        with self.lock:
            t2 = time.perf_counter()
            idle = (t1 - self.last_done) if self.last_done and t2 - t1 < 1e-3 else 0.0  # the NPU was free on arrival
            depth = model.infer(x)
            t3 = self.last_done = time.perf_counter()
            depth_u8 = depth_range.to_uint8(depth)
            self.frames += 1
            self.last_frame = time.time()
        body = cv2.imencode(".jpg", depth_u8, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        return body, model.size, {
            "pre": (t1 - t0) * 1e3, "wait": (t2 - t1) * 1e3, "idle": min(idle, 2.0) * 1e3, "infer": (t3 - t2) * 1e3,
        }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"       # keep the connection open between frames
    disable_nagle_algorithm = True      # replies are small: send them at once
    wbufsize = 64 * 1024                # headers + body leave in one write (flushed in _send)
    engine: Engine = None
    page = b""

    def _send(self, code, body, ctype, extra=()):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in extra:
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, self.page, "text/html; charset=utf-8")
        elif self.path == "/status":
            engine = self.engine
            body = json.dumps({
                "models": list(engine.models),
                "frames": engine.frames,
                "seconds_since_last_frame": round(time.time() - engine.last_frame, 1) if engine.last_frame else None,
            }).encode()
            self._send(200, body, "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/infer":
            return self._send(404, b"not found", "text/plain")
        name = parse_qs(url.query).get("m", [next(iter(self.engine.models))])[0]
        if name not in self.engine.models:
            return self._send(400, b"unknown model", "text/plain")
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length < 2_000_000:
            return self._send(400, b"bad frame size", "text/plain")
        try:
            body, size, timings = self.engine.run(name, self.rfile.read(length))
        except Exception as exc:  # report the failure to the page instead of dropping the connection
            return self._send(500, str(exc).encode(), "text/plain")
        headers = [("X-Size", str(size))] + [(f"X-{k.capitalize()}-Ms", f"{v:.1f}") for k, v in timings.items()]
        self._send(200, body, "image/jpeg", headers)

    def log_message(self, *args):
        pass


def local_addresses() -> list[str]:
    """IPv4 addresses of this machine that a browser could use."""
    found = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.add(info[4][0])
    except OSError:
        pass
    try:  # the address of the default route
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            found.add(probe.getsockname()[0])
    except OSError:
        pass
    return sorted(a for a in found if not a.startswith("127."))


def ensure_certificate(addresses: list[str]) -> tuple[Path, Path] | None:
    """A self-signed certificate for ``addresses`` (made once with ``openssl``); None when it cannot be made."""
    cert, key, names = TLS_DIR / "cert.pem", TLS_DIR / "key.pem", TLS_DIR / "addresses.txt"
    wanted = ",".join(addresses)
    if cert.exists() and key.exists() and names.exists() and names.read_text() == wanted:
        return cert, key
    if shutil.which("openssl") is None:
        return None
    TLS_DIR.mkdir(parents=True, exist_ok=True)
    san = ",".join(["DNS:localhost", "IP:127.0.0.1"] + [f"IP:{a}" for a in addresses])
    try:
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825", "-subj", "/CN=torq-depth-demo",
             "-addext", f"subjectAltName={san}", "-keyout", str(key), "-out", str(cert)],
            check=True, capture_output=True,
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        logger.warning("Could not create a certificate with openssl: %s", exc)
        return None
    names.write_text(wanted)
    return cert, key


def main():
    parser = argparse.ArgumentParser(description="Serve a web page that runs a depth model on a browser's webcam.")
    parser.add_argument(
        "--model", default=None,
        help="Path to the model (.vmfb, or .onnx or .tflite with --cpu; default: the ones setup_demo.py downloads for --size)",
    )
    add_size_arg(parser, several=True)
    add_cpu_args(parser)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument(
        "--http", action="store_true",
        help="Serve plain http. Browsers then allow the camera only on localhost, e.g. through `ssh -L`",
    )
    parser.add_argument("--cert", help="TLS certificate (default: a self-signed one, created on first run)")
    parser.add_argument("--key", help="TLS private key for --cert")
    parser.add_argument("--device", default="torq")
    parser.add_argument(
        "--no-refresh", action="store_true", default=False,
        help="Skip the Hugging Face check for updated models (offline/airgapped runs)",
    )
    parser.add_argument(
        "--tda", type=str, choices=["cpu", "dmabuf"], default="dmabuf",
        help="Allocator backing Torq device buffers (default: %(default)s)",
    )
    args = parser.parse_args()
    configure_logging("INFO")
    warn_if_runtime_mismatch()
    sizes = resolve_sizes(parser, args)
    if args.model and len(sizes) > 1:
        parser.error("--model takes one model: pass a single --size with it")
    if bool(args.cert) != bool(args.key):
        parser.error("--cert and --key go together")

    import cv2
    import numpy as np

    engine = Engine()
    user_model = args.model
    try:
        for size in sizes:
            args.model = user_model
            model = load_model(args, resolve_model_path(parser, args, size), size)
            engine.models[str(size)] = (model, DepthRange())
            warmup = cv2.imencode(".jpg", np.zeros((size, size, 3), np.uint8))[1].tobytes()
            _, _, timings = engine.run(str(size), warmup)     # so the first browser frame is not slow
            engine.models[str(size)] = (model, DepthRange())
            logger.info("%dx%d: %.0f ms per frame on the %s", size, size, timings["infer"], "CPU" if args.cpu else "NPU")
        engine.frames, engine.last_frame = 0, 0.0

        Handler.engine = engine
        models = [{"name": str(size), "size": size} for size in sizes]
        Handler.page = PAGE.read_bytes().replace(b"__MODELS__", json.dumps(models).encode()).replace(
            b"__BACKEND__", b"CPU" if args.cpu else b"Torq NPU")

        server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
        server.daemon_threads = True
        addresses = local_addresses()
        scheme = "http"
        if not args.http:
            tls = (Path(args.cert), Path(args.key)) if args.cert else ensure_certificate(addresses)
            if tls is None:
                logger.warning("No TLS certificate (openssl not found): serving http, the camera only works on localhost")
            else:
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                context.load_cert_chain(*tls)
                server.socket = context.wrap_socket(server.socket, server_side=True)
                scheme = "https"
        for address in addresses or ["<board address>"]:
            print(f"Open {scheme}://{address}:{args.port}/ in a browser on a device with a camera")
        if scheme == "https" and not args.cert:
            print("The certificate is self-signed: accept the browser's warning once.")
        print("Press Ctrl+C to stop.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")
    finally:
        if not args.cpu:
            cleanup_npu_after_inference()


if __name__ == "__main__":
    main()
