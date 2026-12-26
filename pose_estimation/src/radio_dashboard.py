# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Read-only gesture radio dashboard, reachable through an SSH tunnel."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from time import monotonic


_PAGE = b"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gesture Radio</title>
<style>
  :root { color-scheme: dark; font: 1rem system-ui, sans-serif; }
  body { min-height: 100vh; display: grid; place-items: center; margin: 0;
         background: radial-gradient(ellipse at top, #213456, #0d1320 70%); }
  main { box-sizing: border-box; width: min(90vw, 29rem); padding: 2rem;
         background: #171f30; border: 1px solid #35435e; border-radius: 1.4rem; }
  h1 { margin: .25rem 0 1.5rem; } p { color: #ced7e7; }
  .volume { display: flex; justify-content: space-between; align-items: baseline; }
  #percent { font-size: 2.5rem; font-weight: 700; }
  progress { width: 100%; height: 1rem; accent-color: #6de6bd; }
  #connection { color: #a7e8d4; font-size: .85rem; letter-spacing: .08em; }
</style>
<main>
  <div id="connection" role="status">CONNECTING</div>
  <h1>Gesture Radio</h1>
  <div class="volume"><label for="volume">Volume</label><span id="percent">--</span></div>
  <progress id="volume" max="100"></progress>
  <p>Track: <strong id="track">--</strong></p>
  <p>Last gesture: <strong id="action">--</strong></p>
  <p id="hint" role="status">Waiting for the board</p>
</main>
<script>
  const field = id => document.getElementById(id);
  function show(id, text) {
    if (field(id).textContent !== text) field(id).textContent = text;
  }
  async function refresh() {
    try {
      const response = await fetch('/state', {signal: AbortSignal.timeout(2000)});
      if (!response.ok) throw new Error('Dashboard unavailable');
      const state = await response.json();
      show('connection', state.live ? 'LIVE' : 'WAITING FOR CAMERA');
      show('percent', state.volume + '%');
      field('volume').value = state.volume;
      show('track', state.track);
      show('action', state.action);
      show('hint', state.live ? state.hint : 'No recent camera frames');
    } catch {
      show('connection', 'DISCONNECTED');
      show('hint', 'Check the SSH tunnel and restart the demo if needed');
    } finally {
      setTimeout(refresh, 300);
    }
  }
  refresh();
</script>
</html>
"""


class RadioDashboard:
    """Serve the latest state without doing network I/O in the video loop."""

    def __init__(self, port):
        self._port = port
        self._snapshot = (None, {})

    def update(self, *, volume, track, action, hint):
        self._snapshot = (monotonic(), dict(volume=volume, track=track, action=action, hint=hint))

    def __enter__(self):
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def setup(self):
                self.request.settimeout(2)
                super().setup()

            def do_GET(self):
                if self.path == "/":
                    media_type, body = "text/html; charset=utf-8", _PAGE
                elif self.path == "/state":
                    updated, snapshot = dashboard._snapshot
                    live = updated is not None and monotonic() - updated < 2
                    state = dict(volume=50, track="--", action="No command", hint="")
                    state.update(snapshot, live=live)
                    media_type, body = "application/json", json.dumps(state).encode()
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", media_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass  # The browser polls several times a second.

        self._server = ThreadingHTTPServer(("127.0.0.1", self._port), Handler)
        self.port = self._server.server_port
        self._thread = Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        try:
            self._thread.start()
        except BaseException:
            self._server.server_close()
            raise
        return self

    def __exit__(self, *_):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()