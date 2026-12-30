"""XTTS-v2 voice engine — same interface as DubTTS, backed by a local bridge process.

The bridge is started on demand, reused for all lines of one render, then shut
down by ``close()`` so its ~2 GB of GPU memory is returned to the system.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from .config import ROOT  # the data root (holds .venv-xtts, tools/)

VENV_PY = ROOT / ".venv-xtts" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
SERVER = Path(__file__).resolve().parent / "xtts_server.py"
PORT = 7871
SERVICE = "dub-studio-xtts2"
CREATE_NO_WINDOW = 0x0800_0000 if os.name == "nt" else 0
_BRIDGE_PROC: subprocess.Popen | None = None


def _port_open(port: int = PORT) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.4):
            return True
    except OSError:
        return False


def _probe(timeout: float = 1.5) -> dict | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:  # noqa: BLE001
        return None


def _healthy(timeout: float = 1.5) -> bool:
    body = _probe(timeout)
    return bool(body and body.get("service") == SERVICE and body.get("ok") and body.get("model"))


def _log_tail(max_chars: int = 1200) -> str:
    try:
        text = (ROOT / "logs" / "xtts_bridge.log").read_text(encoding="utf-8", errors="replace")
        return text[-max_chars:].strip() or "(log is empty)"
    except OSError:
        return "(no bridge log)"


def shutdown_bridge(wait: float = 20.0) -> None:
    """Ask the XTTS bridge to exit and make sure its port/process is gone."""
    global _BRIDGE_PROC
    proc, _BRIDGE_PROC = _BRIDGE_PROC, None
    if _port_open():
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/shutdown", data=b"{}",
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as r:
                r.read()
        except Exception:  # noqa: BLE001
            pass
        deadline = time.time() + wait
        while time.time() < deadline and _port_open():
            time.sleep(0.2)
    if proc is not None and proc.poll() is None:
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                   capture_output=True, timeout=10)
                else:
                    proc.kill()
            except Exception:  # noqa: BLE001
                pass


def _xtts_python() -> Path:
    """Launch XTTS through its real base interpreter.

    The uv venv launcher can fail inside the Rust-spawned engine with
    ``No Python at ...`` when it inherits another venv's PYTHONPATH/VIRTUAL_ENV.
    Resolve the base Python from pyvenv.cfg and give the child its own clean
    site-packages path instead.
    """
    venv = ROOT / ".venv-xtts"
    cfg = venv / "pyvenv.cfg"
    if os.name == "nt" and cfg.is_file():
        try:
            for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip().lower().startswith("home"):
                    home = line.split("=", 1)[1].strip().strip('"')
                    cand = Path(home) / "python.exe"
                    if cand.is_file():
                        return cand
        except Exception:  # noqa: BLE001
            pass
    return VENV_PY


class XttsTTS:
    """Keeps the bridge alive during a render and releases it afterwards."""

    language = "hi"

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ bridge
    def _spawn(self) -> None:
        global _BRIDGE_PROC
        if not VENV_PY.is_file():
            raise RuntimeError(
                "XTTS environment missing: create J:\\Audio8-TTS\\.venv-xtts "
                "(see README)")
        env = os.environ.copy()
        # Never inherit the main engine venv's paths into the XTTS interpreter.
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__"):
            env.pop(key, None)
        venv_dir = ROOT / ".venv-xtts"
        site = (venv_dir / "Lib" / "site-packages") if os.name == "nt" else (venv_dir / "lib" / "python3.12" / "site-packages")
        scripts = venv_dir / ("Scripts" if os.name == "nt" else "bin")
        env["VIRTUAL_ENV"] = str(venv_dir)
        env["PYTHONPATH"] = str(site)
        env["PATH"] = f"{scripts}{os.pathsep}{env.get('PATH', '')}"
        env["HF_HOME"] = str(ROOT / "hf-cache")
        env["HF_HUB_CACHE"] = str(ROOT / "hf-cache" / "hub")
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        log_dir = ROOT / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "xtts_bridge.log"
        py = _xtts_python()
        with open(log_file, "wb", buffering=0) as logf:
            logf.write(f"[xtts] launching {py} server={SERVER}\n".encode("utf-8"))
            _BRIDGE_PROC = subprocess.Popen(
                [str(py), str(SERVER), str(PORT)],
                cwd=str(ROOT), env=env, stdout=logf, stderr=logf,
                creationflags=CREATE_NO_WINDOW,
            )
        print(f"[xtts] bridge starting (loads the model, ~2 min; log: {log_file})", flush=True)

    def ensure(self, wait: float = 240.0) -> bool:
        if _healthy():
            return True
        if not _port_open():
            self._spawn()
        deadline = time.time() + wait
        started = time.time()
        while time.time() < deadline:
            body = _probe()
            if body and body.get("service") == SERVICE and body.get("ok") and body.get("model"):
                return True
            if body is not None and body.get("service") != SERVICE:
                raise RuntimeError(
                    f"127.0.0.1:{PORT} is used by another process (not the Dub Studio XTTS bridge)"
                )
            if body and body.get("error"):
                raise RuntimeError(f"XTTS bridge failed to load: {body['error']}")
            # The server imports torch/TTS before binding the port (can take
            # >15 s). Only call it dead when the process actually exited.
            proc_dead = _BRIDGE_PROC is not None and _BRIDGE_PROC.poll() is not None
            if not _port_open() and proc_dead and time.time() - started > 5:
                raise RuntimeError(
                    f"XTTS bridge exited during startup (exit code {_BRIDGE_PROC.returncode}). "
                    "Bridge log:\n" + _log_tail()
                )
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
            raise RuntimeError("XTTS bridge did not come up (see logs/xtts_bridge.log)")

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
        """Stop the bridge and release its GPU memory now."""
        shutdown_bridge()


def shutdown_engines() -> None:
    """Stop every bridge process this engine process may have started."""
    shutdown_bridge()
    try:
        from .tts_voxcpm import shutdown_bridge as _stop_voxcpm

        _stop_voxcpm()
    except Exception:  # noqa: BLE001
        pass


def make_tts(settings, cache_dir: str | Path, **kwargs):
    """Pick the engine from settings.voice_engine."""
    engine = str(getattr(settings, "voice_engine", "audio8") or "audio8").lower()
    if engine in ("xtts", "xtts-v2", "xttsv2"):
        return XttsTTS(cache_dir)
    if engine in ("voxcpm", "voxcpm2", "vox-cpm", "voxcpm-2"):
        from .config import voxcpm_ready

        if voxcpm_ready():
            from .tts_voxcpm import VoxCPMTTS

            return VoxCPMTTS(cache_dir)
        print("[tts] VoxCPM2 env/weights incomplete -> falling back to XTTS-v2", flush=True)
        return XttsTTS(cache_dir)
    from .tts import DubTTS

    return DubTTS(cache_dir, **kwargs)
