"""HTTP bridge that runs VoxCPM2 inside .venv-voxcpm (same pattern as XTTS).

Started by dub.tts_voxcpm. 127.0.0.1 only.

    GET  /health      -> {"ok", "service", "model", "error"}
    POST /synth       -> {"text", "ref", "out", "cfg_value", "inference_timesteps"}
    POST /shutdown    -> stops this bridge process (the caller closes it)

Also exits on its own after AUDIO8_BRIDGE_IDLE seconds (default 120) with no
requests, so a crashed/killed engine cannot leave ~5.7 GB pinned on the GPU.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 7872
MODEL = "openbmb/VoxCPM2"
SERVICE = "dub-studio-voxcpm2"
IDLE_SECONDS = max(8, int(os.environ.get("AUDIO8_BRIDGE_IDLE", "120")))

_model = None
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
    global _model, _load_error
    with _lock:
        if _model is None:
            _load_error = ""
            try:
                from voxcpm import VoxCPM

                print("[voxcpm] loading model ...", flush=True)
                _model = VoxCPM.from_pretrained(MODEL, load_denoiser=False)
                print("[voxcpm] model ready", flush=True)
            except Exception as exc:  # noqa: BLE001
                _load_error = f"{type(exc).__name__}: {exc}"
                raise
    return _model


def _unload_model() -> None:
    global _model
    with _lock:
        _model = None
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:  # noqa: BLE001
        pass


def _watchdog(server: ThreadingHTTPServer) -> None:
    while True:
        time.sleep(5)
        with _activity_lock:
            stale = _active == 0 and (time.time() - _last_activity) > IDLE_SECONDS
        if stale:
            print("[voxcpm] idle -> shutting down and releasing VRAM", flush=True)
            try:
                server.shutdown()
            except Exception:  # noqa: BLE001
                pass
            return


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        _begin()
        try:
            if self.path == "/health":
                self._json(200, {"ok": True, "service": SERVICE,
                                 "model": _model is not None, "error": _load_error})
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
        if not text or not ref or not out:
            self._json(400, {"error": "text, ref and out are required"})
            return
        if not Path(ref).is_file():
            self._json(400, {"error": f"reference not found: {ref}"})
            return
        try:
            import numpy as np
            import soundfile as sf

            model = load()
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            # Reference-only cloning. Prompt/continuation mode is deliberately
            # NOT used: a Japanese reference transcript + Hindi target text made
            # VoxCPM2 loop ("कर दो कर दो ...") on our real-project test.
            wav = model.generate(
                text=text,
                reference_wav_path=ref,
                cfg_value=float(req.get("cfg_value", 2.0)),
                inference_timesteps=int(req.get("inference_timesteps", 10)),
                max_len=int(req.get("max_len") or min(2048, max(96, len(text) * 4 + 64))),
                retry_badcase=False,
            )
            wav = np.asarray(wav, dtype=np.float32).reshape(-1)
            sr = int(model.tts_model.sample_rate)
            sf.write(out, wav, sr)
            self._json(200, {"ok": True, "path": out, "sr": sr,
                             "seconds": round(len(wav) / max(1, sr), 3)})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})


def main() -> None:
    global _last_activity
    port = int(sys.argv[1]) if len(sys.argv) > 1 else PORT
    # Load BEFORE binding the port: a half-bound server that is not accepting
    # yet fills its listen backlog while the client polls /health and can look
    # like a crashed process.
    try:
        load()
    except Exception:
        traceback.print_exc()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    _last_activity = time.time()
    print(f"[voxcpm] bridge on http://127.0.0.1:{port}", flush=True)
    threading.Thread(target=_watchdog, args=(server,), daemon=True).start()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        _unload_model()
        print("[voxcpm] bridge stopped", flush=True)


if __name__ == "__main__":
    main()
