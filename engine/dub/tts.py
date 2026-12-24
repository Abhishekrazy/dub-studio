"""Voice cloning + Hindi speech generation, built on the Audio8 TTS engine."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audio8_core import get_engine  # noqa: E402


class DubTTS:
    """Generates Hindi speech per speaker, using that speaker's extracted reference clip."""

    def __init__(self, cache_dir: str | Path, temperature: float = 0.75, max_new_tokens: int = 1024):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self._engine = None
        self._cache: dict[str, Path] = {}

    def load(self):
        if self._engine is None:
            self._engine = get_engine().load()
        return self

    def close(self) -> None:
        """Unload the Audio8 model and release its CUDA memory."""
        self._engine = None
        import audio8_core

        audio8_core.unload_engine()

    def _key(self, text: str, speaker: str, ref_text: str | None, temperature: float) -> str:
        raw = f"{speaker}|{ref_text}|{temperature:.3f}|{text}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]

    def synthesize(
        self,
        text: str,
        speaker: str,
        reference_audio: str | None,
        reference_text: str | None,
        temperature: float | None = None,
    ) -> Path:
        """Return a WAV path for `text` spoken in `speaker`'s voice (cached)."""
        self.load()
        text = (text or "").strip()
        if not text:
            raise ValueError("empty text")
        temp = self.temperature if temperature is None else float(temperature)
        key = self._key(text, speaker, reference_text, temp)
        cached = self._cache.get(key)
        if cached and cached.is_file():
            return cached
        dst = self.cache_dir / f"{speaker}_{key}.wav"
        if dst.is_file():
            self._cache[key] = dst
            return dst

        # No reference (e.g. narrator/no speaker found): plain generation
        result = self._engine.synthesize(
            text,
            reference_audio=reference_audio,
            reference_text=reference_text if reference_audio else None,
            temperature=temp,
            max_new_tokens=self.max_new_tokens,
            split=True,   # long lines are chunked inside the engine, not truncated
        )
        self._engine.save(result, dst)
        self._cache[key] = dst
        return dst


def load_mono(path: str | Path, sr: int = 44100) -> np.ndarray:
    audio, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if file_sr != sr:
        import torch
        import torchaudio

        mono = (
            torchaudio.functional.resample(torch.from_numpy(mono), file_sr, sr).numpy()
        )
    return mono
