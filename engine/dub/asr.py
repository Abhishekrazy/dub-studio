"""Speech recognition (Whisper large-v3).

Long-form Whisper is the weak point on anime: given music beds and silence it
hallucinates whole fake passages ("Dramatisk musikk 1, 2, 3...", "Thanks for
watching"), invents 130-second segments, and mis-detects the language. So
transcription is driven by an energy VAD over the voice stem: only real speech
regions are sent to the model, each shorter than 30 s, and results are filtered.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


@dataclass
class ASRSegment:
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


# Phrases Whisper emits over music/silence regardless of the audio content
HALLUCINATIONS = (
    "amara.org", "dramatisk", "thanks for watching", "thank you for watching",
    "subscribe", "subtitles by", "sottotitoli", "untertitel", "ã”è¦–è´", "å­—å¹•",
    "ã”è¦§ã„ãŸã ã", "ãƒãƒ£ãƒ³ãƒãƒ«ç™»éŒ²", "mbc", "Ð¿Ñ€ÐµÐ²Ð¾Ð´", "revisado",
)

_SCRIPT_HINTS = [
    ("ja", re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")),
    ("ko", re.compile(r"[\uac00-\ud7af]")),
    ("zh", re.compile(r"[\u4e00-\u9fff]")),
    ("hi", re.compile(r"[\u0900-\u097f]")),
    ("ru", re.compile(r"[\u0400-\u04ff]")),
    ("ar", re.compile(r"[\u0600-\u06ff]")),
    ("th", re.compile(r"[\u0e00-\u0e7f]")),
]


def normalize_lang(lang: str | None) -> str | None:
    """'<|en|>' / 'english' / 'en' -> 'en'."""
    if not lang:
        return None
    text = str(lang).strip().strip("<>|").lower()
    text = text.replace("<|", "").replace("|>", "")
    aliases = {
        "english": "en", "japanese": "ja", "chinese": "zh", "korean": "ko",
        "hindi": "hi", "russian": "ru", "german": "de", "french": "fr",
        "spanish": "es", "italian": "it", "portuguese": "pt", "thai": "th",
        "vietnamese": "vi", "indonesian": "id", "turkish": "tr", "arabic": "ar",
    }
    text = aliases.get(text, text)
    return text[:2] if len(text) >= 2 else None


def guess_lang_from_text(text: str) -> str:
    """Dominant script of the transcribed text -> language code."""
    scores = {lang: len(pattern.findall(text)) for lang, pattern in _SCRIPT_HINTS}
    scores["ja"] = scores.get("ja", 0) * 3  # kana is a very strong signal
    lang, score = max(scores.items(), key=lambda kv: kv[1])
    return lang if score > 3 else "en"


def is_hallucination(text: str, duration: float) -> bool:
    t = (text or "").strip()
    if len(t) < 2:
        return True
    low = t.lower()
    if any(marker in low for marker in HALLUCINATIONS):
        return True
    if duration > 30.0:
        return True
    words = re.findall(r"\w+", low)
    if len(words) >= 8:
        top, count = Counter(words).most_common(1)[0]
        if count / len(words) > 0.4:      # "ãˆ? ãˆ? ãˆ? ãˆ? ..." / "1, 2, 3, 4, ..."
            return True
    if re.search(r"(.{2,14}?)\1{3,}", low):   # repeated phrase loop
        return True
    return False


def speech_regions(
    mono: np.ndarray,
    sr: int,
    min_speech: float = 0.35,
    merge_gap: float = 0.35,
    max_len: float = 18.0,
    pad: float = 0.08,
) -> list[tuple[float, float]]:
    """Energy-VAD: return [(start, end)] of speech in seconds."""
    frame = max(1, int(0.02 * sr))
    n = len(mono) // frame
    if n < 2:
        return [(0.0, len(mono) / sr)]
    frames = mono[: n * frame].reshape(n, frame)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    noise = float(np.percentile(rms, 5))
    peak = float(np.percentile(rms, 95))
    if peak <= 1e-6:
        return []
    thr = max(noise * 2.5, peak * 0.08)
    active = rms > thr

    raw: list[tuple[float, float]] = []
    start = None
    for i, is_on in enumerate(active):
        if is_on and start is None:
            start = i
        elif not is_on and start is not None:
            raw.append((start * frame / sr, i * frame / sr))
            start = None
    if start is not None:
        raw.append((start * frame / sr, n * frame / sr))

    merged: list[tuple[float, float]] = []
    for a, b in raw:
        if merged and a - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))

    out: list[tuple[float, float]] = []
    total = len(mono) / sr
    for a, b in merged:
        if b - a < min_speech:
            continue
        a = max(0.0, a - pad)
        b = min(total, b + pad)
        while b - a > max_len:            # hard-split pathological runs
            out.append((a, a + max_len))
            a += max_len
        out.append((a, b))
    return out


class WhisperASR:
    """Lazily loaded Whisper pipeline (transformers), VAD-driven for long audio."""

    def __init__(self, model_id: str = "openai/whisper-large-v3", device: str | None = None):
        self.model_id = model_id
        self._device = device
        self._pipe = None

    def load(self):
        if self._pipe is not None:
            return self
        import torch
        from transformers import pipeline

        device = self._device
        if device is None:
            device = 0 if torch.cuda.is_available() else -1
        dtype = torch.float16 if device == 0 else torch.float32
        print(f"[asr] loading {self.model_id} ...", flush=True)
        self._pipe = pipeline(
            "automatic-speech-recognition", model=self.model_id, device=device, dtype=dtype
        )
        return self

    @staticmethod
    def _to_16k(mono: np.ndarray, sr: int) -> np.ndarray:
        """Whisper expects 16 kHz. Resample explicitly instead of relying on the
        installed transformers/torchaudio pipeline to do it from a dict."""
        mono = np.asarray(mono, dtype=np.float32).reshape(-1)
        if int(sr) == 16000:
            return mono
        import torch
        import torchaudio

        t = torch.from_numpy(np.ascontiguousarray(mono)).reshape(1, -1)
        return torchaudio.functional.resample(t, int(sr), 16000).reshape(-1).numpy()

    def transcribe_clip(self, mono: np.ndarray, sr: int, language: str | None = None) -> str:
        self.load()
        mono = self._to_16k(mono, sr)
        sr = 16000
        if mono.size < int(0.2 * sr):
            return ""
        kwargs = {"task": "transcribe"}
        if language:
            kwargs["language"] = language
        result = self._pipe(
            {"raw": mono, "sampling_rate": sr},
            return_timestamps=False,
            generate_kwargs=kwargs,
        )
        return (result.get("text") or "").strip()

    def transcribe_region(
        self, mono: np.ndarray, sr: int, base_start: float, language: str | None
    ) -> list[ASRSegment]:
        """Transcribe one VAD region, keeping Whisper's own line timestamps."""
        self.load()
        mono = self._to_16k(mono, sr)
        sr = 16000
        if mono.size < int(0.2 * sr):
            return []
        kwargs = {"task": "transcribe"}
        if language:
            kwargs["language"] = language
        result = self._pipe(
            {"raw": mono, "sampling_rate": sr},
            return_timestamps=True,
            generate_kwargs=kwargs,
        )
        out: list[ASRSegment] = []
        for chunk in result.get("chunks", []) or []:
            ts = chunk.get("timestamp") or (None, None)
            text = (chunk.get("text") or "").strip()
            if ts[0] is None or not text:
                continue
            end = ts[1] if ts[1] is not None else min(ts[0] + 3.0, len(mono) / sr)
            out.append(ASRSegment(base_start + float(ts[0]), base_start + float(end), text))
        if not out and result.get("text"):
            text = result["text"].strip()
            if text:
                out = [ASRSegment(base_start, base_start + len(mono) / sr, text)]
        return out

    def detect_language_from_audio(
        self, mono: np.ndarray, sr: int, regions, samples: int = 6, on_progress=None
    ) -> str:
        """Sample a few speech regions and infer the language from the decoded script.

        Forcing Whisper's language is essential: left on auto it will occasionally
        translate Japanese to English mid-episode, which poisons the translation.
        """
        if not regions:
            return "ja"
        step = max(1, len(regions) // samples)
        picked = regions[::step][:samples]
        texts: list[str] = []
        for idx, (start, end) in enumerate(picked, 1):
            if on_progress:
                on_progress("detect-lang", idx, len(picked), f"Detecting language sample {idx}/{len(picked)}...")
            clip = mono[int(start * sr): int(end * sr)]
            text = self.transcribe_clip(clip, sr, None)
            if text and not is_hallucination(text, end - start):
                texts.append(text)
        lang = guess_lang_from_text(" ".join(texts)) if texts else "ja"
        print(f"[asr] sampled {len(picked)} regions -> source language {lang}", flush=True)
        return lang

    def transcribe(
        self,
        audio_path: str | Path,
        language: str | None = None,
        use_vad: bool = True,
        on_progress=None,
        on_segments=None,
    ) -> tuple[list[ASRSegment], str | None]:
        """Transcribe a 16 kHz mono WAV. Returns (segments, language)."""
        if on_progress:
            on_progress("load-model", 0, 100, f"Loading Whisper ({self.model_id})...")
        self.load()
        audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)

        if not use_vad:
            return self._transcribe_whole(mono, sr, language)

        regions = speech_regions(mono, sr)
        print(
            f"[asr] {len(regions)} speech regions in {len(mono)/sr/60:.1f} min of audio",
            flush=True,
        )
        if on_progress:
            on_progress(
                "vad",
                0,
                max(1, len(regions)),
                f"Found {len(regions)} speech regions in {len(mono)/sr/60:.1f} min of audio",
            )
        lang = language or self.detect_language_from_audio(mono, sr, regions, on_progress=on_progress)

        segments: list[ASRSegment] = []
        dropped = 0
        total_reg = max(1, len(regions))
        for idx, (start, end) in enumerate(regions):
            clip = mono[int(start * sr): int(end * sr)]
            batch_segs: list[ASRSegment] = []
            for seg in self.transcribe_region(clip, sr, start, lang):
                if not seg.text.strip() or is_hallucination(seg.text, seg.duration):
                    dropped += 1
                    continue
                # collapse exact duplicate consecutive lines (Whisper looping)
                if segments and seg.text.strip() == segments[-1].text.strip():
                    dropped += 1
                    continue
                segments.append(seg)
                batch_segs.append(seg)
            if batch_segs and on_segments:
                on_segments(batch_segs)
            if on_progress:
                mm, ss = int(end) // 60, int(end) % 60
                on_progress(
                    "asr",
                    idx + 1,
                    total_reg,
                    f"Part {idx + 1}/{total_reg} ({mm}:{ss:02d}) Â· {len(segments)} lines",
                )
            if (idx + 1) % 50 == 0:
                print(f"[asr]   {idx+1}/{len(regions)} regions", flush=True)

        if dropped:
            print(f"[asr] dropped {dropped} hallucinated/empty/duplicate lines", flush=True)
        print(f"[asr] {len(segments)} usable lines, language={lang}", flush=True)
        return segments, lang

    # ------------------------------------------------------------------ fallback
    def _transcribe_whole(self, mono: np.ndarray, sr: int, language: str | None):
        mono = self._to_16k(mono, sr)
        sr = 16000
        kwargs = {"task": "transcribe"}
        if language:
            kwargs["language"] = language
        result = self._pipe(
            {"raw": mono, "sampling_rate": sr},
            return_timestamps=True,
            chunk_length_s=30,
            stride_length_s=5,
            generate_kwargs=kwargs,
        )
        segments: list[ASRSegment] = []
        for chunk in result.get("chunks", []) or []:
            ts = chunk.get("timestamp") or (None, None)
            if ts[0] is None:
                continue
            text = (chunk.get("text") or "").strip()
            end = ts[1] if ts[1] is not None else ts[0] + 2.0
            if not text or is_hallucination(text, end - ts[0]):
                continue
            segments.append(ASRSegment(float(ts[0]), float(end), text))
        lang = language or guess_lang_from_text(" ".join(s.text for s in segments))
        return segments, lang
