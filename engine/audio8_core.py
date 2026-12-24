"""
audio8_core.py -- shared TTS engine for Audio8-TTS-Realistic-0.6b.

Wraps the model's custom Transformers code (ArkttsModel) behind a small,
cached API used by both the CLI (audio8_cli.py) and the web UI (app.py).

Model: https://huggingface.co/Edge0/Audio8-TTS-Realistic-0.6b  (Apache-2.0)
"""

from __future__ import annotations

import gc
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --- Paths (all local, no network needed at runtime) ----------------------------------
ROOT = Path(os.environ.get("AUDIO8_ROOT", r"J:\Audio8-TTS"))
MODEL_DIR = Path(
    os.environ.get("AUDIO8_MODEL_DIR", str(ROOT / "models" / "Audio8-TTS-Realistic-0.6b"))
)
OUTPUT_DIR = Path(os.environ.get("AUDIO8_OUTPUT_DIR", str(ROOT / "outputs")))
VOICE_DIR = Path(os.environ.get("AUDIO8_VOICE_DIR", str(ROOT / "voices")))

SAMPLE_RATE = 44100
DEFAULT_MAX_NEW_TOKENS = 1024
CHUNK_CHARS = 320  # conservative: reference audio + transcript share the 2048-token budget


@dataclass
class SynthResult:
    audio: np.ndarray
    sample_rate: int
    path: str | None = None
    duration: float = 0.0
    frames: int = 0
    chunks: int = 0
    elapsed: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def rtf(self) -> float:
        return (self.elapsed / self.duration) if self.duration else 0.0


def _log(msg: str) -> None:
    print(f"[audio8] {msg}", flush=True)


class Audio8TTS:
    """Lazily-loaded singleton wrapper around the model + codec."""

    def __init__(self, model_dir: str | Path | None = None, device: str | None = None):
        self.model_dir = Path(model_dir) if model_dir else MODEL_DIR
        self.device_pref = device
        self._processor = None
        self._model = None
        self._device = None
        self._load_time = 0.0

    # ---------------------------------------------------------------- loading
    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self):
        if self._model is not None:
            return self

        import torch
        from transformers import AutoModel, AutoProcessor

        if not (self.model_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"Model not found at {self.model_dir}. Run the downloader first "
                f"(see README.md) or set AUDIO8_MODEL_DIR."
            )

        if self.device_pref:
            device = self.device_pref
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            _log("CUDA requested but unavailable -> falling back to CPU")
            device = "cpu"

        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        t0 = time.time()
        _log(f"loading model from {self.model_dir} on {device} ({dtype}) ...")
        self._processor = AutoProcessor.from_pretrained(
            str(self.model_dir), trust_remote_code=True, local_files_only=True
        )
        model = AutoModel.from_pretrained(
            str(self.model_dir),
            trust_remote_code=True,
            dtype=dtype,
            local_files_only=True,
        )
        model = model.eval()
        if device == "cuda":
            try:
                model = model.to("cuda")
            except Exception:
                _log("bf16 on CUDA failed -> retrying in float32")
                model = model.to("cpu").to(torch.float32).to("cuda")
        else:
            model = model.to("cpu")
        self._model = model
        self._device = device
        self._load_time = time.time() - t0
        _log(f"model ready in {self._load_time:.1f}s")
        if device == "cuda":
            _log(
                f"GPU: {torch.cuda.get_device_name(0)} | "
                f"allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB"
            )
        return self

    @property
    def device(self) -> str:
        self.load()
        return self._device

    def unload(self) -> None:
        """Drop the model/processor references so CUDA memory can be reclaimed."""
        self._model = None
        self._processor = None
        self._device = None
        self._load_time = 0.0
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def info(self) -> dict:
        return {
            "model_dir": str(self.model_dir),
            "device": self._device or ("cuda" if self.device_pref != "cpu" else "cpu"),
            "loaded": self.loaded,
            "sample_rate": SAMPLE_RATE,
            "load_time": self._load_time,
        }

    # ------------------------------------------------------------- synthesis
    def synthesize(
        self,
        text: str,
        reference_audio: str | None = None,
        reference_text: str | None = None,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 50,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        split: bool = True,
    ) -> SynthResult:
        self.load()
        import torch

        text = (text or "").strip()
        if not text:
            raise ValueError("text is empty")
        if reference_audio and not Path(reference_audio).is_file():
            raise FileNotFoundError(f"reference audio not found: {reference_audio}")
        if reference_audio and not (reference_text or "").strip():
            raise ValueError(
                "A transcript of the reference audio is required for voice cloning "
                "(it must match the spoken words)."
            )

        chunks = split_text(text, CHUNK_CHARS) if split else [text]
        pieces: list[np.ndarray] = []
        frames = 0
        t0 = time.time()

        for idx, chunk in enumerate(chunks, 1):
            if len(chunks) > 1:
                _log(f"chunk {idx}/{len(chunks)} ({len(chunk)} chars)")
            kwargs = {"text": [chunk]}
            if reference_audio:
                kwargs["reference_audio"] = [str(reference_audio)]
                kwargs["reference_text"] = [reference_text]

            inputs = self._processor(**kwargs, return_tensors="pt")
            inputs = {
                k: (v.to(self._device) if hasattr(v, "to") else v) for k, v in inputs.items()
            }
            with torch.inference_mode():
                waveforms, lengths, codes = self._model.generate_audio(
                    **inputs,
                    max_new_tokens=int(max_new_tokens),
                    temperature=float(temperature),
                    top_p=float(top_p),
                    top_k=int(top_k),
                    do_sample=True,
                )
            frames += int(codes.shape[-1])
            wav = waveforms[0, : int(lengths[0])].float().cpu().numpy()
            if wav.size == 0:
                _log(f"warning: chunk {idx} produced no audio (try a longer text or higher max_new_tokens)")
                continue
            pieces.append(wav)

        if not pieces:
            raise RuntimeError(
                "No audio generated. Try increasing max_new_tokens or use shorter text."
            )

        gap = np.zeros(int(SAMPLE_RATE * 0.15), dtype=np.float32)
        audio = pieces[0]
        for p in pieces[1:]:
            audio = np.concatenate([audio, gap, p])
        audio = np.clip(audio, -1.0, 1.0).astype(np.float32)

        return SynthResult(
            audio=audio,
            sample_rate=SAMPLE_RATE,
            duration=len(audio) / SAMPLE_RATE,
            frames=frames,
            chunks=len(chunks),
            elapsed=time.time() - t0,
            meta={"reference": bool(reference_audio)},
        )

    def save(self, result: SynthResult, path: str | Path | None = None) -> str:
        import soundfile as sf

        if path is None:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            path = OUTPUT_DIR / f"tts_{stamp}.wav"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), result.audio, result.sample_rate)
        result.path = str(path)
        return str(path)


# ------------------------------------------------------------------- helpers
_SENT_RE = re.compile(r"(?<=[.!?。！？\u2026;；:])\s+|(?<=[。！？])(?=[^\s])")


def split_text(text: str, max_chars: int = CHUNK_CHARS) -> list[str]:
    """Split long text into sentence-aligned chunks that respect the context budget."""
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return [text]

    sentences = [s.strip() for s in _SENT_RE.split(text) if s and s.strip()]
    if not sentences:
        sentences = [text]

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        while len(sentence) > max_chars:  # hard-wrap pathological single sentences
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if not current:
            current = sentence
        elif len(current) + 1 + len(sentence) <= max_chars:
            current = f"{current} {sentence}"
        else:
            chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks or [text]


def list_voices() -> list[str]:
    """Reference recordings available for voice cloning."""
    if not VOICE_DIR.is_dir():
        return []
    exts = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
    return sorted(str(p) for p in VOICE_DIR.iterdir() if p.suffix.lower() in exts)


_ENGINE: Audio8TTS | None = None


def get_engine(model_dir: str | None = None, device: str | None = None) -> Audio8TTS:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = Audio8TTS(model_dir=model_dir, device=device)
    return _ENGINE


def unload_engine() -> None:
    """Release the Audio8 singleton and clear the CUDA allocator cache."""
    global _ENGINE
    engine, _ENGINE = _ENGINE, None
    if engine is not None:
        try:
            engine.unload()
        except Exception:  # noqa: BLE001
            pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:  # noqa: BLE001
        pass
