"""VoxCPM2 voice engine — same interface as DubTTS, backed by its own bridge.

VoxCPM2 (OpenBMB, Apache-2.0, 2B params, 30 languages incl. Hindi and Japanese,
48 kHz) runs in ``<root>/.venv-voxcpm``; this process talks to it over
localhost:7872 (see voxcpm_server.py). Needs a reference clip per speaker.
The bridge is reused within one render and shut down by ``close()`` so its
~5.7 GB of GPU memory is returned to the system.
"""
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

from .config import ROOT

VENV_PY = ROOT / ".venv-voxcpm" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
SERVER = Path(__file__).resolve().parent / "voxcpm_server.py"
PORT = 7872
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


MODEL = "openbmb/VoxCPM2"
SERVICE = "dub-studio-voxcpm2"
CFG_VALUE = 2.0
TIMESTEPS = 10


def _ours(body: dict | None) -> bool:
    return bool(body and body.get("service") == SERVICE)


def _healthy(timeout: float = 1.5) -> bool:
    body = _probe(timeout)
    return bool(_ours(body) and body.get("ok") and body.get("model"))


def _log_tail(max_chars: int = 1200) -> str:
    try:
        text = (ROOT / "voxcpm-cache" / "bridge.log").read_text(encoding="utf-8", errors="replace")
        return text[-max_chars:].strip() or "(log is empty)"
    except OSError:
        return "(no bridge log)"


def shutdown_bridge(wait: float = 20.0) -> None:
    """Ask the VoxCPM2 bridge to exit and make sure its port/process is gone."""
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


def _voxcpm_python() -> Path:
    """Resolve the real base interpreter for the isolated VoxCPM venv."""
    venv = ROOT / ".venv-voxcpm"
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


class VoxCPMTTS:
    """Keep the VoxCPM2 bridge alive for a render and release it afterwards."""

    supports_style = True  # accepts style_prompt="cheerful, smiling, ..." directives

    def __init__(self, cache_dir: str | Path, *args, **kwargs):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _spawn(self) -> None:
        global _BRIDGE_PROC
        if not VENV_PY.is_file():
            raise RuntimeError(
                f"VoxCPM2 environment missing: create {ROOT / '.venv-voxcpm'} with\n"
                f"  python -m venv .venv-voxcpm\n"
                f"  .venv-voxcpm\\Scripts\\pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128\n"
                f"  .venv-voxcpm\\Scripts\\pip install voxcpm"
            )
        env = os.environ.copy()
        # Isolate from the main engine venv so the VoxCPM venv launcher/deps
        # never see the wrong PYTHONPATH/VIRTUAL_ENV when Rust spawned the engine.
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__"):
            env.pop(key, None)
        venv_dir = ROOT / ".venv-voxcpm"
        site = (venv_dir / "Lib" / "site-packages") if os.name == "nt" else (venv_dir / "lib" / "python3.12" / "site-packages")
        scripts = venv_dir / ("Scripts" if os.name == "nt" else "bin")
        env["VIRTUAL_ENV"] = str(venv_dir)
        env["PYTHONPATH"] = str(site)
        env["PATH"] = f"{scripts}{os.pathsep}{env.get('PATH', '')}"
        # keep the bridge's multi-GB model files in their own cache next to the others
        env["HF_HOME"] = str(ROOT / "voxcpm-cache")
        env["HF_HUB_CACHE"] = str(ROOT / "voxcpm-cache" / "hub")
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        log_dir = ROOT / "voxcpm-cache"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "bridge.log"
        py = _voxcpm_python()
        with open(log_file, "wb", buffering=0) as logf:
            logf.write(f"[voxcpm] launching {py} server={SERVER}\n".encode("utf-8"))
            _BRIDGE_PROC = subprocess.Popen(
                [str(py), str(SERVER), str(PORT)],
                cwd=str(ROOT), env=env,
                stdout=logf, stderr=logf,
                creationflags=CREATE_NO_WINDOW,
            )
        print(f"[voxcpm] bridge starting (first run loads/downloads the model; log: {log_file})",
              flush=True)

    def ensure(self, wait: float = 600.0) -> bool:
        if _healthy():
            return True
        spawned = False
        if not _port_open():
            self._spawn()
            spawned = True
        started = time.time()
        deadline = started + wait
        while time.time() < deadline:
            body = _probe()
            if body is not None and not _ours(body):
                raise RuntimeError(
                    f"127.0.0.1:{PORT} is used by another process (not the Dub Studio "
                    "VoxCPM2 bridge); close it or free the port"
                )
            if body and body.get("model"):
                return True
            if body and body.get("error"):
                raise RuntimeError(f"VoxCPM2 bridge failed to load: {body['error']}")
            # The server loads the model BEFORE binding its port. While loading,
            # only process liveness can tell us whether it exited.
            if spawned and _BRIDGE_PROC is not None and _BRIDGE_PROC.poll() is not None:
                tail = _log_tail()
                raise RuntimeError(
                    "VoxCPM2 bridge exited while loading the model "
                    f"(exit code {_BRIDGE_PROC.returncode}). Free GPU/RAM (needs "
                    f"~6 GB VRAM, ~8 GB RAM) and retry. Bridge log:\n{tail}"
                )
            time.sleep(1.0)
        return False

    def _key(self, text: str, ref: str, ref_hash: str, speed: float, mode: str,
             style: str = "") -> str:
        h = hashlib.sha1()
        h.update(f"{MODEL}|{mode}|{CFG_VALUE:.2f}|{TIMESTEPS}|{style}|{text}|{speed:.2f}|{ref}|{ref_hash}".encode("utf-8"))
        try:
            st = os.stat(ref)
            h.update(f":{st.st_size}:{int(st.st_mtime)}".encode())
        except OSError:
            pass
        return h.hexdigest()[:16]

    def synthesize(self, text: str, speaker: str, reference_audio: str | None,
                   reference_text: str | None = None,
                   temperature: float | None = None,
                   speed: float = 1.0,
                   style_prompt: str | None = None) -> Path:
        text = (text or "").strip()
        if not text:
            raise ValueError("empty text")
        if not reference_audio or not Path(reference_audio).is_file():
            raise RuntimeError("VoxCPM2 needs a reference clip for every line")
        style = " ".join((style_prompt or "").split()).strip().strip("()")
        styled_text = f"({style}) {text}" if style else text
        spd = max(0.5, min(2.0, float(speed or 1.0)))
        try:
            ref_hash = hashlib.sha1(Path(reference_audio).read_bytes()).hexdigest()
        except OSError as exc:
            raise RuntimeError(f"VoxCPM2 cannot read reference clip: {exc}") from exc
        key = self._key(styled_text, reference_audio, ref_hash, spd, "refonly", style=style)
        dst = self.cache_dir / f"{speaker}_voxcpm_{key}.wav"
        if dst.is_file() and dst.stat().st_size > 1000:
            return dst
        if not self.ensure():
            raise RuntimeError(
                "VoxCPM2 bridge did not come up (check .venv-voxcpm and voxcpm-cache; "
                "see dub/voxcpm_server.py)"
            )
        # The isolated env writes into its own cache dir; this process (the main
        # engine, which owns clips/) copies the finished wav into the project.
        tmp_dir = ROOT / "voxcpm-cache" / "out"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = tmp_dir / f"{speaker}_voxcpm_{key}_{os.getpid()}.wav"
        payload = json.dumps({
            "text": styled_text, "ref": str(reference_audio), "out": str(tmp), "speed": spd,
            "cfg_value": CFG_VALUE, "inference_timesteps": TIMESTEPS,
        }).encode("utf-8")
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/synth", data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=900) as resp:
                body = json.loads(resp.read())
            if not body.get("ok") or not tmp.is_file():
                raise RuntimeError(body.get("error") or "VoxCPM2 failed")
            import shutil

            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tmp, dst)
            return dst
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass

    def close(self) -> None:
        """Stop the bridge and release its ~5.7 GB of GPU memory now."""
        shutdown_bridge()


# make_tts() lives in tts_xtts.py and imports this lazily.
