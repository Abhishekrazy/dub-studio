"""Tiny HTTP bridge that runs XTTS-v2 inside its own virtualenv.

The main app cannot import the XTTS stack (it needs a different dependency
stack), so it talks to this process over localhost.

    GET  /health      -> {"ok": true, "model": loaded, "service": ...}
    POST /synth       -> {"text", "ref", "out", "language", "speed"}
    POST /shutdown    -> stops this bridge process (the caller closes it)

Also exits on its own after AUDIO8_BRIDGE_IDLE seconds (default 120) with no
requests, so a crashed/killed engine cannot leave ~2 GB pinned on the GPU.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 7871
MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
SERVICE = "dub-studio-xtts2"
IDLE_SECONDS = max(8, int(os.environ.get("AUDIO8_BRIDGE_IDLE", "120")))

_tts = None
_load_error = ""
_lock = threading.Lock()

_activity_lock = threading.Lock()
_active = 0
_last_activity = time.time()


def _begin() -> None:
    global _active, _last_activity
    with _activity_lock:
        _active += 1
        _last_activity = time.time()


def _end() -> None:
    global _active, _last_activity
    with _activity_lock:
        _active = max(0, _active - 1)
        _last_activity = time.time()


def load():
    global _tts, _load_error
    with _lock:
        if _tts is None:
            _load_error = ""
            try:
                from TTS.api import TTS

                print("[xtts] loading model ...", flush=True)
                model = TTS(MODEL)
                try:
                    model.to("cuda")
                except Exception:
                    print("[xtts] cuda unavailable, staying on cpu", flush=True)
                _tts = model
                print("[xtts] model ready", flush=True)
            except Exception as exc:  # noqa: BLE001
                _load_error = f"{type(exc).__name__}: {exc}"
                raise
    return _tts


def _watchdog(server: ThreadingHTTPServer) -> None:
    while True:
        time.sleep(5)
        with _activity_lock:
            stale = _active == 0 and (time.time() - _last_activity) > IDLE_SECONDS
        if stale:
            print("[xtts] idle -> shutting down and releasing VRAM", flush=True)
            try:
                server.shutdown()
            except Exception:
                pass
            return


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):     # quiet
        pass

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        _begin()
        try:
            if self.path == "/health":
                self._json(200, {"ok": True, "model": _tts is not None,
                                 "service": SERVICE, "error": _load_error})
            else:
                self._json(404, {"error": "unknown path"})
        finally:
            _end()

    def do_POST(self):
        _begin()
        try:
            self._handle_post()
        finally:
            _end()

    def _handle_post(self):
        if self.path == "/shutdown":
            self._json(200, {"ok": True, "bye": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if self.path != "/synth":
            self._json(404, {"error": "unknown path"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            self._json(400, {"error": "bad json"})
            return
        text = (req.get("text") or "").strip()
        ref = req.get("ref")
        out = req.get("out")
        language = req.get("language") or "hi"
        speed = float(req.get("speed") or 1.0)
        if not text or not ref or not out:
            self._json(400, {"error": "text, ref and out are required"})
            return
        if not Path(ref).is_file():
            self._json(400, {"error": f"reference not found: {ref}"})
            return
        try:
            model = load()
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            try:
                model.tts_to_file(
                    text=text, speaker_wav=ref, language=language,
                    file_path=out, speed=speed,
                )
            except TypeError:
                model.tts_to_file(
                    text=text, speaker_wav=ref, language=language,
                    file_path=out,
                )
            self._json(200, {"ok": True, "path": out})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})


def main() -> None:
    global _last_activity
    port = int(sys.argv[1]) if len(sys.argv) > 1 else PORT
    # Load before binding: a non-accepting bound port fills the listen backlog
    # while the client polls /health.
    try:
        load()                      # warm up before the first request
    except Exception:
        traceback.print_exc()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    _last_activity = time.time()
    print(f"[xtts] bridge on http://127.0.0.1:{port}", flush=True)
    threading.Thread(target=_watchdog, args=(server,), daemon=True).start()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        print("[xtts] bridge stopped", flush=True)


if __name__ == "__main__":
    main()
