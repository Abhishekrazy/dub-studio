"""XTTS-v2 voice engine — same interface as DubTTS, backed by a local bridge process."""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .config import ROOT  # the data root (holds .venv-xtts, tools/)
VENV_PY = ROOT / ".venv-xtts" / "Scripts" / "python.exe"
SERVER = ROOT / "tools" / "xtts_server.py"
PORT = 7871
CREATE_NO_WINDOW = 0x0800_0000 if os.name == "nt" else 0


def _port_open(port: int = PORT) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.4):
            return True
    except OSError:
        return False


def _healthy(timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=timeout) as r:
            return json.loads(r.read()).get("ok", False)
    except Exception:  # noqa: BLE001
        return False


class XttsTTS:
    """Keeps the bridge alive and asks it to speak each line."""

    language = "hi"

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._started = None

    # ------------------------------------------------------------------ bridge
    def _spawn(self) -> None:
        if not VENV_PY.is_file():
            raise RuntimeError(
                "XTTS environment missing: create J:\\Audio8-TTS\\.venv-xtts "
                "(see README)")
        flags = CREATE_NO_WINDOW
        subprocess.Popen(
            [str(VENV_PY), str(SERVER), str(PORT)],
            cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        print("[xtts] bridge starting (first run loads the model, ~2 min)", flush=True)

    def ensure(self, wait: float = 240.0) -> bool:
        if _healthy():
            return True
        if not _port_open():
            self._spawn()
        deadline = time.time() + wait
        while time.time() < deadline:
            if _healthy():
                return True
            time.sleep(1.0)
        return False

    # ------------------------------------------------------------------ synth
    def _key(self, text: str, ref: str, speed: float = 1.0) -> str:
        h = hashlib.sha1()
        h.update(f"{text}|{speed:.2f}".encode("utf-8"))
        try:
            st = os.stat(ref)
            h.update(f"{ref}:{st.st_size}:{int(st.st_mtime)}".encode())
        except OSError:
            h.update(ref.encode())
        return h.hexdigest()[:16]

    def synthesize(self, text: str, speaker: str, reference_audio: str | None,
                   reference_text: str | None = None,
                   temperature: float | None = None,
                   speed: float = 1.0) -> Path:
        text = (text or "").strip()
        if not text:
            raise ValueError("empty text")
        if not reference_audio or not Path(reference_audio).is_file():
            raise RuntimeError("XTTS needs a reference clip for every line")
        spd = max(0.5, min(2.0, float(speed or 1.0)))
        dst = self.cache_dir / f"{speaker}_xtts_{self._key(text, reference_audio, spd)}.wav"
        if dst.is_file() and dst.stat().st_size > 1000:
            return dst
        if not self.ensure():
            raise RuntimeError("XTTS bridge did not come up (see tools/xtts_server.py)")

        payload = json.dumps({
            "text": text, "ref": str(reference_audio), "out": str(dst),
            "language": self.language, "speed": spd,
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/synth", data=payload,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            body = json.loads(resp.read())
        if not body.get("ok"):
            raise RuntimeError(body.get("error") or "XTTS failed")
        return dst

    def close(self) -> None:
        """Leave the bridge running: it is reused by the next render."""


def make_tts(settings, cache_dir: str | Path, **kwargs):
    """Pick the engine from settings.voice_engine."""
    engine = str(getattr(settings, "voice_engine", "audio8") or "audio8").lower()
    if engine in ("xtts", "xtts-v2", "xttsv2"):
        return XttsTTS(cache_dir)
    if engine in ("voxcpm", "voxcpm2", "vox-cpm", "voxcpm-2"):
        from .tts_voxcpm import VoxCPMTTS

        return VoxCPMTTS(cache_dir)
    from .tts import DubTTS

    return DubTTS(cache_dir, **kwargs)
