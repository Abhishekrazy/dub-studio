"""Anime dubbing pipeline: video -> Hindi dub (video + audio), fully automated.

Stages
  1. probe + demux                (ffmpeg)
  2. background/voice separation  (demucs, keeps BGM + SFX)
  3. text: sidecar subtitles, else Whisper ASR (auto language detect)
  4. speaker diarization          (WavLM embeddings + clustering)
  5. reference clip per speaker   (re-transcribed for cloning accuracy)
  6. translation to Hindi         (NLLB-200, local)
  7. Hindi TTS per speaker        (Audio8-TTS voice cloning)
  8. timing fit + mix over BGM    (atempo + numpy, stereo)
  9. mux back into the video      (ffmpeg, video stream copied)

Two-phase use: `prepare()` writes project.json + Hindi SRT so a human can edit
the translation, then `render()` makes the audio and final video.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from . import media, subs
from .config import DUB_ROOT, OUTPUT_ROOT, ROOT, Settings
from .timeline import (
    Placement,
    assemble,
    build_bed,
    fit_clip,
    gap_intervals,
    measure_rms_db,
    normalize_rms,
    speech_intervals,
    time_stretch,
    trim_silence,
    write_mix,
)


def _f0_samples(y, sr: int):
    """Median pitch (Hz) of an already-loaded mono signal, or None."""
    try:
        y = np.asarray(y, dtype=np.float32).reshape(-1)
    except Exception:  # noqa: BLE001
        return None
    if y.size < sr * 0.15 or float(abs(y).max()) < 1e-4:
        return None
    frame, hop = int(0.04 * sr), int(0.02 * sr)
    lo, hi = int(sr / 400), int(sr / 70)
    vals = []
    for i in range(0, max(1, len(y) - frame), hop):
        w = y[i:i + frame]
        if float(abs(w).mean()) < 0.01:
            continue
        w = w - w.mean()
        corr = np.correlate(w, w, "full")[frame - 1:]
        if hi >= len(corr):
            continue
        peak = lo + int(np.argmax(corr[lo:hi]))
        if corr[peak] > 0.3 * corr[0]:
            vals.append(sr / peak)
    return float(sorted(vals)[len(vals) // 2]) if vals else None


def _f0_hz(path, max_seconds: float = 4.0):
    """Median pitch of a clip (autocorrelation on 40 ms frames)."""
    try:
        import soundfile as sf

        info = sf.info(str(path))
        frames = int(min(max_seconds, info.duration) * info.samplerate)
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True, frames=frames)
    except Exception:
        return None
    return _f0_samples(audio.mean(axis=1), sr)


def _clean_translation(text: str, max_chars: int = 220) -> str:
    """Kill repetition loops and runaway length coming out of the MT model."""
    t = (text or "").strip()
    if not t:
        return t
    words = t.split()
    if len(words) > 6:
        # collapse "x x x x x ..." runs
        out, run, prev = [], 1, words[0]
        for w in words[1:]:
            if w == prev:
                run += 1
            else:
                out.append(prev if run < 3 else " ".join([prev] * 2))
                prev, run = w, 1
        out.append(prev if run < 3 else " ".join([prev] * 2))
        t = " ".join(out)
    # a 4-word pattern repeated 5+ times means the model got stuck
    for n in (5, 4):
        grams = [" ".join(words[i:i + n]) for i in range(0, max(1, len(words) - n), n)]
        if grams and max(grams.count(g) for g in grams) >= 5:
            first = next(i for i, g in enumerate(grams) if grams.count(g) >= 5)
            keep = " ".join(words[: max(8, (first + 1) * n)])
            t = keep.strip()
            break
    if len(t) > max_chars:
        cut = t[:max_chars]
        stop = max(cut.rfind("।"), cut.rfind("."), cut.rfind("?"), cut.rfind(","))
        t = (cut[:stop + 1] if stop > 80 else cut).strip()
    return t


def _seg_payload(seg: "Segment") -> dict:
    """Serialize a Segment into the UI's line schema for live partial updates."""
    return {
        "id": seg.id,
        "time": f"{seg.start:.1f}-{seg.end:.1f}s",
        "start": round(float(seg.start), 3),
        "end": round(float(seg.end), 3),
        "dub_start": round(float(seg.dub_start), 3) if seg.dub_start is not None else None,
        "layer": int(getattr(seg, "layer", 0) or 0),
        "speaker": seg.speaker or "",
        "src": seg.src_text or "",
        "hindi": seg.hi_text or "",
        "english": seg.en_text or "",
        "src_audio": "",
        "dub_audio": seg.gen_path or "",
        "raw_gen_path": seg.raw_gen_path or "",
        "gen_dur": round(float(seg.gen_dur or 0.0), 3),
        "fit_factor": round(float(seg.fit_factor or 1.0), 3),
        "speed": round(float(seg.speed or 1.0), 3),
        "emotion": seg.emotion or "neutral",
        "reviewed": bool(seg.reviewed),
        "status": seg.status or "",
        "voice_sim": round(float(getattr(seg, "voice_sim", 0.0) or 0.0), 3),
        "pitch_shift": round(float(getattr(seg, "pitch_shift", 0.0) or 0.0), 2),
        "style_prompt": getattr(seg, "style_prompt", "") or "",
        "listener_gender": getattr(seg, "listener_gender", "") or "",
    }


def _emit_ev(on_event, kind: str, i: int, n: int, msg: str, **extra) -> None:
    if on_event:
        on_event(kind, i, n, msg, **extra)


@dataclass
class Segment:
    id: int
    start: float
    end: float
    speaker: str = "S1"
    src_text: str = ""
    en_text: str = ""          # English translation (reference)
    hi_text: str = ""          # Devanagari -- what the TTS speaks
    roman_text: str = ""       # optional Hinglish spelling -- subtitles only
    gen_text: str = ""         # Hindi text the cached clip was made from
    emotion: str = "neutral"
    arousal: float = 0.5
    valence: float = 0.5
    dominance: float = 0.5
    method: str = ""
    reviewed: bool = False     # approved in the review workspace
    gen_path: str | None = None
    raw_gen_path: str | None = None  # unstretched TTS output so speed adjustments are non-destructive
    gen_dur: float = 0.0
    fit_factor: float = 1.0
    speed: float = 1.0         # manual speed multiplier (1.0 = natural, <1 = slower, >1 = faster)
    dub_start: float | None = None  # manual/arranged dub placement start (defaults to start)
    layer: int = 0             # timeline audio layer (0, 1, 2, ...) for overlapping speakers
    status: str = ""           # "", "queued", "edited", "ok", "error"
    listener_gender: str = ""   # manual addressee gender ("male"/"female"); empty = auto-infer
    # automatic quality pass (new, defaults keep older projects loadable)
    voice_sim: float = 0.0     # WavLM cosine between generated clip and speaker reference
    pitch_shift: float = 0.0   # semitones applied by the automatic pitch matcher
    pitch_target_f0: float = 0.0
    pitch_gen_f0: float = 0.0
    style_prompt: str = ""     # emotional style directive sent to the TTS engine

    @property
    def dur(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class SpeakerInfo:
    label: str
    name: str = ""
    gender: str = "unknown"    # unknown | male | female | child
    voice_profile: str = ""    # optional saved voice filename in voices/
    reference: str | None = None
    reference_text: str | None = None
    segments: int = 0
    total: float = 0.0
    emotion_refs: dict = field(default_factory=dict)   # emotion -> {reference, reference_text}
    voice_type: str = "auto"                            # female / male / girl / boy / elderly
    gender: str = ""                                    # female / male, measured from pitch
    f0: float = 0.0
    avatar: str = ""                                    # path to the speaker's face crop
    avatar_group: str = ""                              # face group ("G2") the avatar came from


NON_SPEECH = ("[", "(", "♪", "…")


def _skip_text(text: str) -> bool:
    t = (text or "").strip()
    if len(t) < 2:
        return True
    if t.startswith(NON_SPEECH) or t.endswith("]"):
        return True
    # only punctuation / music notes
    return not any(ch.isalnum() for ch in t)


class Dubber:
    def __init__(
        self,
        video: str | Path,
        settings: Settings | None = None,
        work_root: str | Path | None = None,
        subtitle: str | Path | None = None,
    ):
        self.video = Path(video)
        self.settings = settings or Settings()
        self.subtitle = Path(subtitle) if subtitle else None
        if self.subtitle is None:
            extra = getattr(self.settings, "subtitle_path", None)
            if extra:
                cand = Path(str(extra))
                self.subtitle = cand if cand.is_file() else None
        self.work = Path(work_root or DUB_ROOT) / self.video.stem
        self.work.mkdir(parents=True, exist_ok=True)
        self.info: dict = {}
        self.speakers: dict[str, SpeakerInfo] = {}
        self.segments: list[Segment] = []
        self.lang: str | None = None
        self._asr = None
        self._diarizer = None
        self._translator = None
        self._tts = None
        self._emotion = None
        self._anchors: dict[str, np.ndarray] = {}
        self._sims: list[float] = []

    # ------------------------------------------------------------------ helpers
    @property
    def project_path(self) -> Path:
        return self.work / "project.json"

    def log(self, msg: str) -> None:
        print(f"[dub] {msg}", flush=True)

    def _wav(self, name: str) -> Path:
        return self.work / name

    def _asr_engine(self):
        if self._asr is None:
            from .asr import WhisperASR

            self._asr = WhisperASR(self.settings.asr_model)
        return self._asr

    # ------------------------------------------------------------------ stage 1
    def probe_and_demux(self, on_event=None) -> None:
        if not self.video.is_file():
            raise FileNotFoundError(f"video not found: {self.video}")
        _emit_ev(on_event, "line", 0, 2, "Probing video container & audio tracks...")
        self.info = media.probe(self.video)
        streams = self.info.get("audio_streams") or []
        self.log(
            f"{self.video.name}: {self.info['duration']/60:.2f} min, "
            f"video={self.info['video_codec']} {self.info['width']}x{self.info['height']}, "
            f"{len(streams)} audio track(s)"
        )
        for s in streams:
            self.log(
                f"  track #{s['order']} index={s['index']} lang={s['language']} "
                f"title={s['title']} {s['codec']} {s['channels']}ch"
            )
        if not self.info["has_audio"]:
            raise RuntimeError("no audio stream in the video")

        chosen = media.choose_audio_stream(
            self.info, self.settings.source_lang, getattr(self, "audio_track", None) or getattr(self.settings, "audio_track", None)
        )
        self.stream_index = chosen["index"]
        self.log(f"dubbing from track #{chosen['order']} (language={chosen['language']})")
        _emit_ev(on_event, "line", 1, 2, f"Extracting audio track #{chosen['order']} (16 kHz WAV)...")

        wav16 = self._wav("source_16k.wav")
        media.extract_audio(
            self.video, wav16, sr=16000, mono=True,
            stream_index=self.stream_index,
        )
        _emit_ev(on_event, "line", 2, 2, "Audio extracted", source_audio=str(wav16))

    # ------------------------------------------------------------------ stage 2
    def separate_background(self, on_event=None) -> Path | None:
        """Split voices from music/SFX; returns the background (voice-free) wav."""
        if self.settings.separator == "none":
            self.log("separation disabled; original audio used as background")
            _emit_ev(on_event, "line", 1, 2, "Extracting stereo audio...")
            orig_wav = media.extract_audio(
                self.video, self._wav("original_44k.wav"), sr=44100, mono=False,
                stream_index=getattr(self, "stream_index", None),
            )
            _emit_ev(on_event, "line", 2, 2, "Original stereo audio ready", source_audio=str(orig_wav))
            return orig_wav

        if self.settings.separator != "demucs":
            raise ValueError(f"unknown separator: {self.settings.separator}")

        # demucs 4.0.1 + torch>=2.6 chokes on mono input (in-place broadcast), so feed it stereo
        _emit_ev(on_event, "line", 5, 100, "Extracting stereo 44.1 kHz track for Demucs...")
        stereo = media.extract_audio(
            self.video, self._wav("source_44k_stereo.wav"), sr=44100, mono=False,
            stream_index=getattr(self, "stream_index", None),
        )
        _emit_ev(on_event, "files-updated", 10, 100, "Original 44.1 kHz audio ready", source_audio=str(stereo))
        out_dir = self.work / "separated"
        cmd = [
            sys.executable, "-m", "demucs.separate",
            "--two-stems=vocals",
            "-n", self.settings.demucs_model,
            "-o", str(out_dir),
            "--device", "cuda",
            str(stereo),
        ]
        self.log(f"separating voices with demucs ({self.settings.demucs_model}) — this is the slow stage ...")
        _emit_ev(on_event, "line", 12, 100, f"Demucs ({self.settings.demucs_model}) initializing...")
        t0 = time.time()
        import os
        import re

        run_env = dict(os.environ)
        run_env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=run_env,
        )
        tail: list[str] = []
        buf = bytearray()
        last_pct = -1
        while proc.stdout is not None:
            ch = proc.stdout.read(1)
            if not ch:
                break
            if ch in (b"\r", b"\n"):
                line = buf.decode("utf-8", errors="replace").strip()
                buf.clear()
                if not line:
                    continue
                tail.append(line)
                if len(tail) > 20:
                    tail.pop(0)
                m = re.search(r"(\d+)%\|", line)
                if m:
                    pct = max(0, min(100, int(m.group(1))))
                    if pct != last_pct:
                        last_pct = pct
                        _emit_ev(
                            on_event,
                            "line",
                            12 + int(pct * 0.84),
                            100,
                            f"Demucs AI separating stems: {pct}%",
                        )
            else:
                buf.extend(ch)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError("demucs failed:\n" + "\n".join(tail[-8:]))
        self.log(f"separation done in {time.time()-t0:.1f}s")

        model_dir = out_dir / self.settings.demucs_model / stereo.stem
        vocals, bg = model_dir / "vocals.wav", model_dir / "no_vocals.wav"
        if not vocals.is_file() or not bg.is_file():
            raise RuntimeError(f"demucs produced no output in {model_dir}")
        _emit_ev(on_event, "line", 97, 100, "Copying vocals & background stems...")
        v44 = self._wav("vocals_44k.wav")
        b44 = self._wav("background_44k.wav")
        shutil.copy2(vocals, v44)
        shutil.copy2(bg, b44)
        media.extract_audio(v44, self._wav("vocals_16k.wav"), sr=16000, mono=True)
        _emit_ev(
            on_event,
            "files-updated",
            100,
            100,
            "Vocals & background separation complete",
            vocals_audio=str(v44),
            bg_audio=str(b44),
        )
        return b44

    # ------------------------------------------------------------------ stage 3
    def _speech_floor(self):
        """Median speech level of the episode, used to spot silent "lines"."""
        wav = self._wav("vocals_16k.wav")
        if not wav.is_file():
            wav = self._wav("source_16k.wav")
        if not wav.is_file():
            return None
        try:
            import numpy as np
            import soundfile as sf

            audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)
            mono = audio.mean(axis=1)
            levels = []
            for seg in self.segments:
                a, b = int(seg.start * sr), int(seg.end * sr)
                chunk = mono[max(0, a):min(len(mono), b)]
                if chunk.size:
                    levels.append(float(np.sqrt(np.mean(chunk ** 2))))
            if not levels:
                return None
            return float(np.median(levels))
        except Exception:  # noqa: BLE001
            return None

    def _is_silent(self, seg, mono, sr, floor: float) -> bool:
        """True when there is no real speech under this line (signs, music, titles)."""
        import numpy as np

        a, b = int(seg.start * sr), int(seg.end * sr)
        chunk = mono[max(0, a):min(len(mono), b)]
        if not chunk.size:
            return True
        level = float(np.sqrt(np.mean(chunk ** 2)))
        return level < 0.12 * floor

    def _fill_gaps_from_asr(self, on_event=None) -> None:
        """Transcribe speech that the subtitle track does not cover.

        Blu-ray "dialogue" tracks and AI dubtitles are often partial, which used
        to leave whole lines undubbed. Anything the subtitles missed is picked up
        here, so the episode is dubbed end to end.
        """
        import soundfile as sf

        from .asr import speech_regions

        wav = self._wav("vocals_16k.wav")
        if not wav.is_file():
            wav = self._wav("source_16k.wav")
        if not wav.is_file():
            return
        try:
            audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)
            mono = audio.mean(axis=1)
        except Exception:  # noqa: BLE001
            return

        regions = speech_regions(mono, sr, min_speech=0.45, merge_gap=0.25)
        if not regions:
            return
        spans = [(s.start, s.end) for s in self.segments]

        def covered(a: float, b: float) -> bool:
            best = 0.0
            for s0, s1 in spans:
                best = max(best, min(b, s1) - max(a, s0))
            return best >= 0.55 * max(b - a, 0.01)

        gaps = [(a, b) for a, b in regions if not covered(a, b)]
        if not gaps:
            return
        missing_sec = sum(b - a for a, b in gaps)
        self.log(f"subtitle gaps: {len(gaps)} speech regions ({missing_sec:.0f}s) "
                 f"have no line — transcribing them now")
        _emit_ev(on_event, "line", 0, len(gaps), f"Filling {len(gaps)} subtitle gaps ({missing_sec:.0f}s)...")

        asr = self._asr_engine()
        new_segments = []
        seen_gap_texts: set[str] = set()
        for g_idx, (start, end) in enumerate(gaps, 1):
            _emit_ev(on_event, "line", g_idx, len(gaps), f"Subtitle gap {g_idx}/{len(gaps)} ({int(start)//60}:{int(start)%60:02d})")
            i0, i1 = int(start * sr), int(end * sr)
            chunk = mono[max(0, i0):min(len(mono), i1)]
            if chunk.size < int(0.3 * sr):
                continue
            try:
                found = asr.transcribe_region(chunk, sr, start, self.settings.source_lang)
            except Exception:  # noqa: BLE001
                continue
            for seg in found:
                text = (seg.text or "").strip()
                if _skip_text(text):
                    continue
                # Whisper loops: one character repeated ("うううううう...")
                if any(text.count(ch) >= 6 for ch in set(text) if not ch.isspace()):
                    continue
                # the same line found in several gaps is almost always a hallucination
                if text in seen_gap_texts:
                    continue
                seen_gap_texts.add(text)
                new_segments.append(
                    Segment(id=0, start=float(seg.start), end=float(seg.end),
                            src_text=text, method="asr-gap")
                )

        if not new_segments:
            self.log("subtitle gaps: nothing intelligible found")
            return
        for seg in new_segments:                     # inherit the closest voice
            other = min(self.segments, key=lambda s: abs(s.start - seg.start), default=None)
            if other is not None and other.speaker:
                seg.speaker = other.speaker
        self.segments.extend(new_segments)
        self.segments.sort(key=lambda s: s.start)
        for idx, seg in enumerate(self.segments):
            seg.id = idx
        self.log(f"subtitle gaps: added {len(new_segments)} lines from speech "
                 f"recognition (now {len(self.segments)} lines total)")

    def _download_subtitle(self) -> Path | None:
        """No sidecar and no embedded track: try OpenSubtitles / Podnapisi."""
        try:
            from .fetch_subs import fetch

            self.log("no subtitles in the file: looking online ...")
            got = fetch(self.video, self.settings.source_lang or "ja", self.work)
            if got:
                self.log(f"downloaded subtitles: {got.name}")
                return got
            from . import fetch_subs as _fs

            self.log(f"subtitle download failed: {_fs.LAST_ERROR or 'not found'}"
                     " -> falling back to speech recognition")
        except Exception as exc:  # noqa: BLE001
            self.log(f"subtitle download failed ({type(exc).__name__}); using ASR")
        return None

    def _extract_embedded_subtitle(self) -> Path | None:
        """Muxed subtitle track -> .srt in the work folder (anime mkvs have one)."""
        try:
            info = self.info or media.probe(self.video)
            streams = [s for s in info.get("subtitle_streams") or []
                       if (s.get("codec") or "").lower() in
                       ("subrip", "srt", "ass", "ssa", "mov_text", "webvtt")]
            if not streams:
                return None
            wanted = (self.settings.source_lang or "ja").lower()[:2]
            streams.sort(key=lambda s: 0 if (s.get("language") or "").lower()[:2] == wanted else 1)
            # Blu-ray rips often carry a "signs & songs" track first; the real
            # dialogue track is the one with the most cues, so measure instead of
            # trusting the order.
            best_path, best_cues = None, 0
            for n, stream in enumerate(streams[:3], start=1):
                dst = self.work / f"embedded_subs_{n}.srt"
                try:
                    media.extract_subtitle(self.video, dst, stream.get("index"))
                except Exception:  # noqa: BLE001
                    continue
                if not dst.is_file() or dst.stat().st_size < 64:
                    continue
                try:
                    cues = subs.read_subtitle(dst)
                except Exception:  # noqa: BLE001
                    cues = []
                if len(cues) > best_cues:
                    best_path, best_cues = dst, len(cues)
                    self.log(f"subtitle track #{stream.get('order', 0) + 1} "
                             f"({stream.get('language') or 'unknown'}): {len(cues)} cues")
            if best_path and best_cues >= 20:
                for extra in self.work.glob("embedded_subs_*.srt"):
                    if extra != best_path:
                        extra.unlink(missing_ok=True)
                final = self.work / "embedded_subtitles.srt"
                best_path.replace(final)
                self.log(f"using embedded subtitles: {best_cues} cues")
                return final
        except Exception as exc:  # noqa: BLE001
            self.log(f"embedded subtitle extraction failed ({type(exc).__name__}); using ASR")
        return None

    def _restore_speakers(self, previous: list[tuple[float, float, str]]) -> None:
        """Keep speaker labels when the lines are re-transcribed.

        Re-running ASR/subtitles rebuilds every Segment, which used to reset all
        of them to S1 and silently throw the diarization away. Carry a label
        over when the new line genuinely sits on an old one.
        """
        if not previous or not self.segments:
            return
        kept = 0
        for seg in self.segments:
            best, best_overlap = "", 0.0
            for start, end, speaker in previous:
                overlap = min(seg.end, end) - max(seg.start, start)
                if overlap > best_overlap:
                    best, best_overlap = speaker, overlap
            dur = max(0.01, seg.end - seg.start)
            if best and best_overlap >= 0.5 * dur:
                seg.speaker = best
                kept += 1
        if kept:
            self.log(f"kept speaker labels on {kept}/{len(self.segments)} re-transcribed lines")
        if kept < len(self.segments) and len(self.speakers) > 1:
            missing = len(self.segments) - kept
            self.log(
                f"{missing} line(s) have no speaker match — re-run Speakers & Voices "
                f"to re-assign them"
            )

    def extract_text(self, on_event=None) -> None:
        from .asr import guess_lang_from_text

        previous_speakers = [
            (s.start, s.end, s.speaker) for s in self.segments if getattr(s, "speaker", "")
        ]
        _emit_ev(on_event, "line", 0, 100, "Checking embedded & sidecar subtitles...")
        cue_source = self.subtitle or subs.find_sidecar(self.video)
        if cue_source is None:
            cue_source = self._extract_embedded_subtitle()
        if cue_source is None and getattr(self.settings, "fetch_subs", True):
            cue_source = self._download_subtitle()
        if cue_source and cue_source.is_file():
            cues = subs.read_subtitle(cue_source)
            if cues:
                joined = " ".join(c.text for c in cues)
                self.lang = self.settings.source_lang or guess_lang_from_text(joined)
                self.segments = [
                    Segment(id=i, start=c.start, end=c.end, src_text=c.text, method="subtitle")
                    for i, c in enumerate(cues)
                ]
                self.log(
                    f"text from subtitles: {cue_source.name} "
                    f"({len(self.segments)} cues, lang={self.lang})"
                )
                _emit_ev(
                    on_event,
                    "segments-reset",
                    1,
                    1,
                    f"Loaded {len(self.segments)} subtitle cues ({cue_source.name})",
                    lines=[_seg_payload(s) for s in self.segments],
                )
                self._fill_gaps_from_asr(on_event=on_event)
                self._restore_speakers(previous_speakers)
                return
            self.log(f"subtitle file {cue_source.name} had no usable cues; falling back to ASR")

        # Stream ASR regions incrementally so Stage 2 shows each transcribed part live
        asr_wav = self._wav("vocals_16k.wav")
        if not asr_wav.is_file():
            asr_wav = self._wav("source_16k.wav")
        self.segments = []
        _emit_ev(on_event, "segments-reset", 0, 100, "Starting Whisper speech recognition...", lines=[])
        since_save = 0

        def _on_prog(kind, i, n, msg):
            _emit_ev(on_event, "line", i, n, msg)

        def _on_segs(batch_segs):
            nonlocal since_save
            for s in batch_segs:
                seg = Segment(id=len(self.segments), start=s.start, end=s.end, src_text=s.text, method="asr")
                self.segments.append(seg)
                since_save += 1
                _emit_ev(on_event, "segment-added", len(self.segments), max(len(self.segments), 1), "", segment=_seg_payload(seg))
            if since_save >= 25:
                since_save = 0
                self.save_project()

        segments, lang = self._asr_engine().transcribe(
            asr_wav,
            self.settings.source_lang,
            on_progress=_on_prog,
            on_segments=_on_segs,
        )
        self.lang = lang
        # remove words transcribed twice at region seams / repetition loops
        if getattr(self.settings, "clean_text", True) and segments:
            from .textfix import clean_lines

            texts = clean_lines([s.text for s in segments], log=self.log)
            segments = [
                type(s)(s.start, s.end, t) for s, t in zip(segments, texts) if t
            ]
            self.segments = [
                Segment(id=i, start=s.start, end=s.end, src_text=s.text, method="asr")
                for i, s in enumerate(segments)
            ]
        self.log(f"text from ASR: {len(self.segments)} segments, language={self.lang}")
        self._restore_speakers(previous_speakers)

    # ------------------------------------------------------------------ stage 3b
    def refine_timing(self) -> None:
        """Tighten ASR/subtitle boundaries to the actual speech using energy VAD.

        Whisper often snaps segment edges to the middle of silences (e.g. exact 5 s
        buckets). Dubbing from those spans would start too early and stretch the
        line into silence, so shrink each segment to its voiced region.
        """
        wav = self._wav("vocals_16k.wav")
        if not wav.is_file():
            wav = self._wav("source_16k.wav")
        audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        frame = max(1, int(0.02 * sr))
        changed = 0
        for seg in self.segments:
            a, b = int(seg.start * sr), int(min(seg.end, len(mono) / sr) * sr)
            clip = mono[a:b]
            if clip.size < frame * 3:
                continue
            n = clip.size // frame
            frames = clip[: n * frame].reshape(n, frame)
            rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
            noise = float(np.percentile(rms, 10))
            peak = float(np.percentile(rms, 95))
            if peak <= 0:
                continue
            thr = max(noise * 3.0, peak * 0.06)
            active = np.where(rms > thr)[0]
            if active.size == 0:
                continue
            new_start = seg.start + active[0] * frame / sr
            new_end = seg.start + (active[-1] + 1) * frame / sr
            new_start = max(seg.start, new_start - 0.06)
            new_end = min(seg.end, new_end + 0.10)
            if new_end - new_start >= 0.3 and (new_end - new_start) < (seg.end - seg.start) - 0.02:
                seg.start, seg.end = new_start, new_end
                changed += 1
        if changed:
            self.log(f"timing refined on {changed}/{len(self.segments)} segments (speech-only boundaries)")

    # ------------------------------------------------------------------ stage 4b
    def make_avatars(self, on_event=None) -> dict:
        """Attach a face to each speaker.

        Diarization already told us which lines belong to whom, so only those
        lines are decoded — a handful of frames per speaker instead of the
        whole episode.
        """
        if not getattr(self.settings, "faces", True):
            return {}
        from .faces import speaker_avatars

        video = self.info.get("video") or str(self.video)
        if not video or not Path(video).is_file() or not self.speakers:
            return {}
        _emit_ev(on_event, "line", 0, 100, "Looking for each speaker's face...")
        try:
            found = speaker_avatars(
                video, self.segments, list(self.speakers), self.work / "avatars", log=self.log
            )
        except Exception as exc:  # noqa: BLE001
            self.log(f"face pass skipped ({type(exc).__name__}: {exc})")
            return {}
        for key, sp in self.speakers.items():
            info = found.get(key)
            if info is not None:
                sp.avatar = info.get("avatar") or ""
                sp.avatar_group = str(info.get("group") or info.get("cluster") or "")
            elif sp.avatar_group or (sp.avatar and not Path(sp.avatar).is_file()):
                # an avatar from an earlier auto pass that no longer exists
                sp.avatar = ""
                sp.avatar_group = ""
        self.log(f"avatar: matched faces for {len(found)}/{len(self.speakers)} speakers")
        return found

    # ------------------------------------------------------------------ stage 4
    def diarize(self, on_event=None) -> None:
        from .diarize import Diarizer, cluster_speakers, relabel_by_first_appearance
        from .diarize_backends import assign_speakers, get_diarizer

        _emit_ev(on_event, "line", 0, 100, "Preparing speaker analysis...")
        usable = [s for s in self.segments if s.dur >= 0.5 and not _skip_text(s.src_text)]
        if not usable:
            self.log("no usable speech segments; single speaker assumed")
            for s in self.segments:
                s.speaker = "S1"
            self.speakers = {"S1": SpeakerInfo("S1", segments=len(self.segments))}
            return

        speech_wav = self._wav("vocals_16k.wav")
        if not speech_wav.is_file():
            speech_wav = self._wav("source_16k.wav")

        # --- preferred: a real diarization model (pyannote segmentation)
        backend = getattr(self.settings, "diarizer", "auto")
        diar, why = get_diarizer(backend, threshold=float(getattr(self.settings, "diar_threshold", 0.65)))
        if diar is not None:
            self.log(f"diarizing with {why} ...")
            _emit_ev(on_event, "line", 20, 100, f"Diarizing voices with {why}...")
            try:
                turns = diar.diarize(speech_wav, num_speakers=getattr(self.settings, "speakers", None))
                if turns:
                    labels = assign_speakers(self.segments, turns)
                    for seg, label in zip(self.segments, labels):
                        seg.speaker = label
                    counts: dict[str, int] = {}
                    durs: dict[str, float] = {}
                    for seg in self.segments:
                        counts[seg.speaker] = counts.get(seg.speaker, 0) + 1
                        durs[seg.speaker] = durs.get(seg.speaker, 0.0) + seg.dur
                    detail = ", ".join(
                        f"{k}:{counts[k]} lines/{durs[k]/60:.1f}min" for k in sorted(counts)
                    )
                    self.log(f"speakers found: {len(counts)} -> {detail}")
                    self.diarizer_used = diar.name
                    self.make_avatars(on_event=on_event)
                    _emit_ev(
                        on_event,
                        "segment-patch",
                        100,
                        100,
                        f"Assigned {len(counts)} speakers",
                        lines=[{"id": s.id, "speaker": s.speaker} for s in self.segments],
                    )
                    return
                self.log("diarizer returned no turns; falling back to embeddings")
            except Exception as exc:  # noqa: BLE001
                self.log(f"diarization backend failed ({type(exc).__name__}: {exc}); using fallback")
        else:
            self.log(f"no diarization model available — {why}")

        audio, sr = sf.read(str(speech_wav), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)

        # Speaker embeddings need a few seconds of audio, but merging aggressively
        # across a dialogue exchange averages two voices into one unusable vector.
        # Only glue tiny neighbouring fragments together.
        windows: list[dict] = []
        current: dict | None = None
        for seg in usable:
            if (
                current is not None
                and seg.start - current["end"] <= 0.25
                and seg.end - current["start"] <= 2.5
            ):
                current["end"] = seg.end
                current["segments"].append(seg)
            else:
                if current:
                    windows.append(current)
                current = {"start": seg.start, "end": seg.end, "segments": [seg]}
        if current:
            windows.append(current)

        if self._diarizer is None:
            self._diarizer = Diarizer()
        forced = getattr(self.settings, "speakers", None)
        self.log(
            f"computing speaker embeddings on {len(windows)} clips ({len(usable)} lines)"
            + (f", forcing {forced} speakers" if forced else ", auto speaker count")
        )
        embeddings = []
        total_w = max(1, len(windows))
        for w_idx, w in enumerate(windows, 1):
            a, b = int(w["start"] * sr), int(w["end"] * sr)
            clip = mono[a:b]
            if clip.size < int(0.3 * sr):
                clip = np.pad(clip, (0, int(0.3 * sr) - clip.size))
            embeddings.append(self._diarizer.embed(clip, sr))
            if w_idx % 4 == 0 or w_idx == total_w:
                _emit_ev(on_event, "line", w_idx, total_w, f"Voiceprint embeddings {w_idx}/{total_w}")
        emb = np.vstack(embeddings)

        labels = cluster_speakers(
            emb,
            max_speakers=self.settings.max_speakers,
            n_speakers=forced,
        )
        names = relabel_by_first_appearance(labels)
        for w, name in zip(windows, names):
            for seg in w["segments"]:
                seg.speaker = name

        # short/unassigned segments inherit the previous speaker
        assigned = {id(s) for w in windows for s in w["segments"]}
        last = names[0] if names else "S1"
        for seg in self.segments:
            if id(seg) in assigned:
                last = seg.speaker
            else:
                seg.speaker = last

        counts: dict[str, int] = {}
        durs: dict[str, float] = {}
        for seg in self.segments:
            counts[seg.speaker] = counts.get(seg.speaker, 0) + 1
            durs[seg.speaker] = durs.get(seg.speaker, 0.0) + seg.dur
        detail = ", ".join(f"{k}:{counts[k]} lines/{durs[k]/60:.1f}min" for k in sorted(counts))
        self.log(f"speakers found: {len(counts)} -> {detail}")
        self.make_avatars(on_event=on_event)
        _emit_ev(
            on_event,
            "segment-patch",
            1,
            1,
            f"Found {len(counts)} speakers",
            lines=[{"id": s.id, "speaker": s.speaker} for s in self.segments],
        )
        if len(counts) == 1 and not getattr(self.settings, "speakers", None):
            self.log(
                "note: only one voice separated — pass --speakers N (the real character "
                "count) if the episode has more than one speaker."
            )

    def _embed_clip(self, clip44: np.ndarray, sr: int) -> np.ndarray:
        """Speaker embedding for a 44.1 kHz mono clip (resampled to 16 kHz)."""
        import torch
        import torchaudio

        from .diarize import Diarizer

        if self._diarizer is None:
            self._diarizer = Diarizer()
        t = torch.from_numpy(np.ascontiguousarray(clip44))
        if sr != 16000:
            t = torchaudio.functional.resample(t, sr, 16000)
        return self._diarizer.embed(t.numpy(), 16000)

    # ------------------------------------------------------------------ stage 5
    @staticmethod
    def _guess_gender(ref_path, fallback: str = "female") -> tuple[str, float]:
        """Median pitch decides the gender; <165 Hz reads as male in anime dubs."""
        f0 = _f0_hz(ref_path) if ref_path else None
        if not f0:
            return fallback, 0.0
        return ("male" if f0 < 165 else "female"), round(float(f0), 1)

    def build_references(self, on_event=None) -> None:
        """Pick one clean reference clip per speaker for zero-shot cloning."""
        speech_wav = self._wav("vocals_44k.wav")
        if not speech_wav.is_file():
            speech_wav = self._wav("source_44k_stereo.wav")
        audio, sr = sf.read(str(speech_wav), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        ref_dir = self.work / "references"
        ref_dir.mkdir(exist_ok=True)

        by_speaker: dict[str, list[Segment]] = {}
        for seg in self.segments:
            if _skip_text(seg.src_text):
                continue
            by_speaker.setdefault(seg.speaker, []).append(seg)

        total_spk = max(1, len(by_speaker))
        for spk_idx, (label, segs) in enumerate(sorted(by_speaker.items()), 1):
            _emit_ev(on_event, "line", spk_idx, total_spk, f"Building voice reference {label} ({spk_idx}/{total_spk})")
            best, best_score = None, -1e9
            for seg in segs:
                dur = seg.dur
                if dur < self.settings.min_segment_for_reference:
                    continue
                a, b = int(seg.start * sr), int(min(seg.end, seg.start + self.settings.max_reference_len) * sr)
                clip = mono[a:b]
                if clip.size == 0:
                    continue
                rms = float(np.sqrt(np.mean(clip ** 2)) + 1e-9)
                silence = float(np.mean(np.abs(clip) < 0.005))
                # prefer 4-9 s, loud, little silence
                dur_score = 1.0 - abs(np.clip(dur, 0, 9) - 6.0) / 9.0
                score = dur_score + 6.0 * rms - 2.0 * silence
                if score > best_score:
                    best, best_score = (seg, clip), score
            if best is None:
                # fall back to the longest segment, whatever its length
                seg = max(segs, key=lambda s: s.dur)
                a, b = int(seg.start * sr), int(seg.end * sr)
                clip = mono[a:b]
                if clip.size == 0:
                    self.log(f"{label}: no audio available for reference")
                    continue
            else:
                seg, clip = best

            ref_path = ref_dir / f"{label}.wav"
            sf.write(str(ref_path), clip, sr)

            # re-transcribe the clip itself: subtitle text often does not match the audio
            ref_text = seg.src_text
            try:
                trim = self.work / f"ref_{label}_16k.wav"
                media.extract_audio(ref_path, trim, sr=16000, mono=True)
                asr_segs, _ = self._asr_engine().transcribe(trim, self.lang)
                candidate = " ".join(s.text for s in asr_segs).strip()
                if len(candidate) >= 2:
                    ref_text = candidate
            except Exception as exc:  # noqa: BLE001
                self.log(f"{label}: reference re-transcription failed ({exc}); using subtitle text")

            gender, f0 = self._guess_gender(str(ref_path))
            self.speakers[label] = SpeakerInfo(
                label=label,
                reference=str(ref_path),
                reference_text=ref_text,
                segments=len(segs),
                total=sum(s.dur for s in segs),
                gender=gender,
                f0=f0,
            )
            self.log(f"{label}: reference {clip.size/sr:.1f}s from segment #{seg.id} "
                     f"({gender}{f', {f0:.0f} Hz' if f0 else ''})")
            _emit_ev(
                on_event,
                "speaker-added",
                spk_idx,
                total_spk,
                f"Voice ref ready: {label} ({gender})",
                code=label,
                info={
                    "label": label,
                    "name": "",
                    "gender": gender,
                    "voice_profile": "",
                    "reference": str(ref_path),
                    "reference_text": ref_text,
                    "segments": len(segs),
                },
            )

            # --- per-emotion reference clips (the only real emotion lever Audio8 gives us)
            if not self.settings.use_emotion:
                continue
            # every emotion clip must sound like THIS speaker, otherwise an angry line
            # ends up cloned from a different character (or the narrator)
            try:
                anchor = self._embed_clip(clip, sr)
            except Exception as exc:  # noqa: BLE001
                self.log(f"{label}: embedding failed ({exc}); skipping emotion voices")
                continue
            threshold = float(getattr(self.settings, "ref_min_similarity", 0.55))
            min_len = float(getattr(self.settings, "min_reference_sec", 1.8))

            pools: dict[str, list[Segment]] = {}
            for s in segs:
                if s.emotion and s.dur >= min_len:
                    pools.setdefault(s.emotion, []).append(s)
            made, rejected = [], 0
            for emotion, candidates in sorted(pools.items()):
                pick = max(candidates, key=lambda s: min(s.dur, 7.0) - abs(s.dur - 5.0) * 0.1)
                a = int(pick.start * sr)
                b = int(min(pick.end, pick.start + self.settings.max_reference_len) * sr)
                clip = mono[a:b]
                if clip.size < int(min_len * sr):
                    rejected += 1
                    continue
                try:
                    sim = float(self._embed_clip(clip, sr) @ anchor)
                except Exception:  # noqa: BLE001
                    sim = 0.0
                if sim < threshold:
                    rejected += 1
                    continue
                emo_path = ref_dir / f"{label}_{emotion}.wav"
                sf.write(str(emo_path), clip, sr)
                emo_text = pick.src_text
                try:
                    trim = self.work / f"ref_{label}_{emotion}_16k.wav"
                    media.extract_audio(emo_path, trim, sr=16000, mono=True)
                    asr_segs, _ = self._asr_engine().transcribe(trim, self.lang)
                    cand = " ".join(s.text for s in asr_segs).strip()
                    if len(cand) >= 2:
                        emo_text = cand
                except Exception:  # noqa: BLE001
                    pass
                self.speakers[label].emotion_refs[emotion] = {
                    "reference": str(emo_path),
                    "reference_text": emo_text,
                }
                made.append(f"{emotion}({clip.size/sr:.1f}s,s{sim:.2f})")
            if made:
                self.log(f"{label}: emotion voices -> {', '.join(made)}")
            if rejected:
                self.log(
                    f"{label}: rejected {rejected} emotion candidates that did not match this "
                    f"speaker (similarity < {threshold:.2f})"
                )

    # ------------------------------------------------------------------ stage 6
    def translate(self, on_event=None) -> None:
        from .translate import Translator, is_hy_mt3, make_translator, nllb_code

        force = bool(getattr(self, "_force_translate", False))
        todo = [s for s in self.segments if not _skip_text(s.src_text) and (force or not s.hi_text)]
        if not todo:
            self.log("nothing to translate")
            return
        _emit_ev(on_event, "line", 0, len(todo), f"Loading translator for {len(todo)} lines...")
        model = ("indic-trans2" if str(self.settings.mt_model) == "best-of-both"
                 else self.settings.mt_model)
        if self._translator is None:
            self._translator = make_translator(model, nllb_code(self.lang))

        from .gender import translation_meta

        gender_aware = bool(getattr(self.settings, "gender_aware", True)) and is_hy_mt3(model)
        index_by_id = {id(s): i for i, s in enumerate(self.segments)}

        def _hy_items(chunk):
            items = []
            for s in chunk:
                meta = translation_meta(self.segments, index_by_id.get(id(s), 0), self.speakers)
                meta["text"] = s.src_text
                items.append(meta)
            return items

        def _translate_with(translator, chunk):
            if gender_aware and hasattr(translator, "translate_batch_contextual"):
                return translator.translate_batch_contextual(_hy_items(chunk))
            return translator.translate_batch([s.src_text for s in chunk])

        if gender_aware:
            self.log("gender-aware translation: speaker/listener gender context is sent to Hy-MT3")

        # anime subtitle tracks mix languages: signs/songs are often still Japanese
        # while the dialogue is English. Translating Japanese with an English code
        # gives nonsense, so route those lines through jpn_Jpan.
        def _kana(text: str) -> bool:
            return any("\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff"
                       for ch in text)

        jp = [s for s in todo if _kana(s.src_text)]
        rest = [s for s in todo if not _kana(s.src_text)]
        self.log(f"translating {len(rest)} lines to Hindi "
                 f"(+{len(jp)} Japanese lines)" if jp else
                 f"translating {len(rest)} lines to Hindi ...")

        style = str(getattr(self.settings, "hindi_style", "everyday") or "everyday").lower()
        # Hy-MT3 writes natural Hindi on its own; the fixed everyday-word table
        # only makes its output word-for-word literal, so it stays for NLLB.
        _phrase_table_off = is_hy_mt3(model)
        total_todo = max(1, len(todo))
        done_count = 0

        def _finalize_chunk(chunk_segs: list[Segment]) -> None:
            nonlocal done_count
            if style in ("everyday", "casual", "hinglish") and not _phrase_table_off:
                from .hindi_style import colloquial_batch
                styled, _ = colloquial_batch([s.hi_text for s in chunk_segs])
                for seg, hi in zip(chunk_segs, styled):
                    seg.hi_text = hi
            if style == "hinglish":
                from .hinglish import hinglish_batch
                romans, _ = hinglish_batch([s.hi_text for s in chunk_segs])
                for seg, roman in zip(chunk_segs, romans):
                    seg.roman_text = roman
            done_count += len(chunk_segs)
            _emit_ev(
                on_event,
                "segment-patch",
                done_count,
                total_todo,
                f"Hindi {done_count}/{total_todo} lines",
                lines=[
                    {"id": s.id, "hindi": s.hi_text, "roman": s.roman_text}
                    for s in chunk_segs
                ],
            )

        if rest:
            chunk_sz = 12
            if str(self.settings.mt_model) == "best-of-both":
                from .translate import best_of_both
                from .translate import Translator as _Tr

                if getattr(self, "_translator_alt", None) is None:
                    self._translator_alt = _Tr("facebook/nllb-200-distilled-600M",
                                               src_lang=nllb_code(self.lang))
                for start in range(0, len(rest), chunk_sz):
                    chunk = rest[start:start + chunk_sz]
                    out = best_of_both([s.src_text for s in chunk], self._translator, self._translator_alt)
                    for seg, hi in zip(chunk, out):
                        seg.hi_text = _clean_translation(hi)
                    _finalize_chunk(chunk)
                    if (start // chunk_sz) % 4 == 3:
                        self.save_project()
            else:
                for start in range(0, len(rest), chunk_sz):
                    chunk = rest[start:start + chunk_sz]
                    out = _translate_with(self._translator, chunk)
                    for seg, hi in zip(chunk, out):
                        seg.hi_text = _clean_translation(hi)
                    _finalize_chunk(chunk)
                    if (start // chunk_sz) % 4 == 3:
                        self.save_project()
        if jp:
            from .translate import is_hy_mt3

            if is_hy_mt3(model):
                # Hy-MT3 is prompted with the target language, so one instance
                # covers Japanese and English; a second copy would double VRAM.
                self._translator_jp = self._translator
            elif getattr(self, "_translator_jp", None) is None:
                # IndicTrans2 is English->Indic only, so Japanese keeps NLLB
                self._translator_jp = make_translator(
                    "facebook/nllb-200-distilled-600M", "jpn_Jpan"
                )
            for start in range(0, len(jp), 12):
                chunk = jp[start:start + 12]
                out = _translate_with(self._translator_jp, chunk)
                for seg, hi in zip(chunk, out):
                    seg.hi_text = _clean_translation(hi)
                _finalize_chunk(chunk)
            self.log(f"Japanese lines translated with jpn_Jpan: {len(jp)}")

    # ------------------------------------------------------------------ stage 7
    def analyze_emotion(self) -> None:
        if not self.settings.use_emotion:
            self.log("emotion analysis disabled")
            return
        from .emotion import EmotionAnalyzer
        from .emotions import classify

        if self._emotion is None:
            self._emotion = EmotionAnalyzer(self.settings.emotion_model)
        wav = self._wav("vocals_16k.wav")
        if not wav.is_file():
            wav = self._wav("source_16k.wav")
        audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        tagged = 0
        for seg in self.segments:
            if _skip_text(seg.src_text):
                continue
            clip = mono[int(seg.start * sr): int(seg.end * sr)]
            if clip.size < sr // 4:
                continue
            info = self._emotion.analyze(clip, sr)
            seg.arousal = info["arousal"]
            seg.valence = info["valence"]
            seg.dominance = info["dominance"]
            seg.emotion = classify(info["arousal"], info["dominance"], info["valence"])
            tagged += 1
        from collections import Counter

        counts = Counter(s.emotion for s in self.segments if s.emotion)
        self.log(f"emotion tagged {tagged} lines -> {dict(counts.most_common())} (method={self._emotion.method})")

    # ------------------------------------------------------------------ project io
    def save_project(self) -> Path:
        data = {
            "video": str(self.video),
            "duration": self.info.get("duration"),
            "language": self.lang,
            "settings": {k: v for k, v in asdict_settings(self.settings).items()},
            "speakers": {k: asdict(v) for k, v in self.speakers.items()},
            "segments": [asdict(s) for s in self.segments],
            "muted_layers": list(getattr(self, "muted_layers", []) or []),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.project_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        self.log(f"project saved: {self.project_path}")
        return self.project_path

    def load_project(self) -> None:
        data = json.loads(self.project_path.read_text(encoding="utf-8"))
        self.info = {"duration": data.get("duration")}
        self.lang = data.get("language")
        valid_spk = set(SpeakerInfo.__dataclass_fields__.keys())
        self.speakers = {
            k: SpeakerInfo(**{sk: sv for sk, sv in v.items() if sk in valid_spk})
            for k, v in data.get("speakers", {}).items()
        }
        valid_fields = set(Segment.__dataclass_fields__.keys())
        self.segments = [Segment(**{k: v for k, v in s.items() if k in valid_fields}) for s in data.get("segments", [])]
        self.muted_layers = [int(x) for x in (data.get("muted_layers") or [])]
        self.info["video"] = data.get("video")
        self.log(f"project loaded: {len(self.segments)} segments, {len(self.speakers)} speakers")

    def write_hindi_srt(self) -> Path:
        path = self.work / f"{self.video.stem}.hi.srt"
        lines = []
        for idx, seg in enumerate([s for s in self.segments if s.hi_text.strip()], start=1):
            lines.append(str(idx))
            lines.append(f"{_srt_ts(seg.start)} --> {_srt_ts(seg.end)}")
            lines.append((seg.roman_text or seg.hi_text).strip())
            lines.append("")
        path.write_text("\n".join(lines), encoding="utf-8")
        self.log(f"Hindi subtitles: {path}")
        return path

    def save_timeline_assets(self) -> None:
        """Cache a tiny envelope + VAD map so the UI visualiser survives cleanup."""
        wav = self._wav("vocals_16k.wav")
        if not wav.is_file():
            wav = self._wav("source_16k.wav")
        if not wav.is_file():
            return
        audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        frame = max(1, int(0.05 * sr))
        n = mono.size // frame
        if n < 2:
            return
        env = np.sqrt(np.mean(mono[: n * frame].reshape(n, frame) ** 2, axis=1)).astype(np.float16)
        from .asr import speech_regions

        regions = np.array(speech_regions(mono, sr), dtype=np.float32).reshape(-1, 2)
        np.savez_compressed(
            self.work / "timeline.npz", env=env, regions=regions,
            sr=np.int32(sr), frame=np.int32(frame),
        )
        self.log(f"timeline cache saved ({n} envelope bins, {len(regions)} vocal regions)")

    # ------------------------------------------------------------------ cleanup
    WORK_INTERMEDIATES = [
        "source_16k.wav", "source_44k_stereo.wav",
        "vocals_16k.wav", "vocals_44k.wav", "background_44k.wav",
        "original_44k.wav", "dub_mix.wav", "bed.wav",
    ]

    def work_usage(self) -> dict:
        """Size breakdown of the work folder (bytes)."""
        def size(path: Path) -> int:
            if path.is_file():
                return path.stat().st_size
            if path.is_dir():
                return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
            return 0

        parts = {}
        for name in self.WORK_INTERMEDIATES:
            s = size(self.work / name)
            if s:
                parts[name] = s
        for name in ("separated", "clips", "fitted"):
            s = size(self.work / name)
            if s:
                parts[name + "/"] = s
        for f in self.work.glob("ref_*_16k.wav"):
            parts[f.name] = f.stat().st_size
        parts["_total"] = size(self.work)
        parts["_references"] = size(self.work / "references")
        return parts

    def cleanup(self, keep_references: bool = True, keep_mix: bool = False) -> dict:
        """Delete heavy intermediates, keeping the script, references and final video."""
        freed = 0
        removed: list[str] = []

        def drop(path: Path) -> None:
            nonlocal freed
            if path.is_file():
                freed += path.stat().st_size
                path.unlink()
                removed.append(path.name)
            elif path.is_dir():
                for f in path.rglob("*"):
                    if f.is_file():
                        freed += f.stat().st_size
                shutil.rmtree(path, ignore_errors=True)
                removed.append(path.name + "/")

        for name in self.WORK_INTERMEDIATES:
            if name == "dub_mix.wav" and keep_mix:
                continue
            drop(self.work / name)
        for name in ("separated", "clips", "fitted"):
            drop(self.work / name)
        for f in list(self.work.glob("ref_*_16k.wav")):
            drop(f)
        # the finished video now lives in Dubbed/ -- drop stale copies here,
        # but only when the output folder really has the file
        published = list(OUTPUT_ROOT.glob(f"{self.video.stem}.hindi.*")) if OUTPUT_ROOT.is_dir() else []
        if published:
            for f in list(self.work.glob(f"{self.video.stem}.hindi.*")):
                if f.suffix.lower() in (".mkv", ".mp4", ".mov"):
                    drop(f)
        if not keep_references:
            drop(self.work / "references")

        result = {"freed_mb": freed / 1e6, "removed": removed,
                  "remaining": self.work_usage()}
        self.log(f"cleanup freed {freed/1e6:.1f} MB; kept project.json, *.hi.srt, final video")
        return result

    def release_tts(self) -> None:
        """Unload the voice engine (and its bridge process) immediately."""
        tts, self._tts = getattr(self, "_tts", None), None
        if tts is not None:
            try:
                close = getattr(tts, "close", None)
                if close is not None:
                    close()
                self.log("voice engine released from GPU")
            except Exception as exc:  # noqa: BLE001
                self.log(f"voice engine release warning: {exc}")
        # the Audio8 TTS engine is a module-level singleton in audio8_core, so
        # dropping our reference alone keeps ~5.5 GB pinned on the GPU
        try:
            import audio8_core

            audio8_core.unload_engine()
        except Exception:  # noqa: BLE001
            pass
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def close(self, release_gpu: bool | None = None) -> None:
        """Unload every model and give the VRAM back to the system.

        Windows starts paging (and the whole desktop stutters) when a
        long-lived process keeps ~8 GB of models resident after a job.
        """
        self.release_tts()
        self._asr = None
        self._diarizer = None
        self._translator = None
        # the Japanese/English side translators hold their own model references
        self._translator_jp = None
        self._translator_alt = None
        self._emotion = None
        self._anchors = {}
        gc.collect()
        if release_gpu is None:
            release_gpu = os.environ.get("AUDIO8_KEEP_GPU") != "1"
        if not release_gpu:
            return
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                free_b, total_b = torch.cuda.mem_get_info()
                self.log(
                    "GPU released: %.1f GB free of %.1f GB"
                    % (free_b / 2**30, total_b / 2**30)
                )
        except Exception:  # noqa: BLE001
            pass

    def ensure_stems(self) -> None:
        """Recreate audio stems that `cleanup` may have deleted."""
        stream = getattr(self, "stream_index", None)
        need_16k = not self._wav("source_16k.wav").is_file()
        need_44k = not self._wav("source_44k_stereo.wav").is_file()
        if need_16k or need_44k:
            self.log("rebuilding audio stems (they were cleaned up)")
            try:
                self.info = media.probe(self.video)
                chosen = media.choose_audio_stream(
                    self.info, self.settings.source_lang, getattr(self.settings, "audio_track", None)
                )
                stream = chosen["index"]
                self.stream_index = stream
            except Exception:  # noqa: BLE001
                pass
            if need_16k:
                media.extract_audio(self.video, self._wav("source_16k.wav"), sr=16000,
                                    mono=True, stream_index=stream)
            if need_44k:
                media.extract_audio(self.video, self._wav("source_44k_stereo.wav"), sr=44100,
                                    mono=False, stream_index=stream)
        if self.settings.separator == "demucs":
            if not self._wav("vocals_44k.wav").is_file() or not self._wav("background_44k.wav").is_file():
                self.log("re-separating voices (stems were cleaned up)")
                self.separate_background()
        elif self.settings.separator == "none" and not self._wav("original_44k.wav").is_file():
            media.extract_audio(self.video, self._wav("original_44k.wav"), sr=44100,
                                mono=False, stream_index=stream)

    # ------------------------------------------------------------------ prepare
    PREPARE_STAGES = [
        ("probe + demux", "probe_and_demux"),
        ("separate voices (demucs)", "separate_background"),
        ("extract text", "extract_text"),
        ("refine timing", "refine_timing"),
        ("detect speakers", "diarize"),
        ("analyse emotion", "analyze_emotion"),
        ("build reference voices", "build_references"),
        ("translate to Hindi", "translate"),
    ]

    def prepare(self, on_event=None) -> Path:
        t0 = time.time()
        stages = self.PREPARE_STAGES
        for i, (label, method) in enumerate(stages, 1):
            if on_event:
                on_event("stage", i, len(stages), label)
            getattr(self, method)()
            if method == "refine_timing":
                # a second gap pass keeps the dub complete after boundaries moved
                self._fill_gaps_from_asr()
        if on_event:
            on_event("stage", len(stages), len(stages), "writing script")
        self.save_timeline_assets()
        self.write_hindi_srt()
        self.save_project()
        if on_event:
            on_event("done", len(stages), len(stages), "prepare finished")
        self.log(f"prepare finished in {(time.time()-t0)/60:.1f} min")
        return self.project_path

    def _music_restore_gain(self, bg_path: Path) -> float:
        """Scale the Demucs bed back to the original music loudness.

        Demucs generally outputs a quieter 'no_vocals' stem than the source mix, so
        without this the background sounds almost inaudible under the new dialogue.
        """
        orig = self._wav("source_44k_stereo.wav")
        if not orig.is_file():
            return 1.0
        try:
            o, osr = sf.read(str(orig), dtype="float32", always_2d=True)
            b, bsr = sf.read(str(bg_path), dtype="float32", always_2d=True)
            o = o.mean(axis=1)
            b = b.mean(axis=1)
        except Exception:  # noqa: BLE001
            return 1.0
        if bsr != osr:
            import torch
            import torchaudio

            b = torchaudio.functional.resample(torch.from_numpy(b), bsr, osr).numpy()
        hop = max(1, int(0.1 * osr))
        n = min(o.size, b.size) // hop
        if n < 20:
            return 1.0
        of = o[: n * hop].reshape(n, hop)
        bf = b[: n * hop].reshape(n, hop)
        om = np.sqrt(np.mean(of ** 2, axis=1) + 1e-12)
        bm = np.sqrt(np.mean(bf ** 2, axis=1) + 1e-12)
        mask = np.ones(n, dtype=bool)
        for seg in self.segments:
            a = int(seg.start / 0.1)
            z = int(seg.end / 0.1) + 1
            mask[max(0, a): min(n, z)] = False
        if mask.sum() < 20:            # nearly continuous speech: nothing to measure
            return 1.0
        orig_rms = float(np.sqrt(np.mean(om[mask] ** 2)))
        bg_rms = float(np.sqrt(np.mean(bm[mask] ** 2)))
        if bg_rms <= 1e-6 or orig_rms <= 1e-6:
            return 1.0
        return float(np.clip(orig_rms / bg_rms, 0.3, 10.0))

    def _load_vocals(self) -> bool:
        """Load the voice stem into memory (mono 44.1 kHz) for per-line references."""
        if getattr(self, "_vmono", None) is not None:
            return True
        wav = self._wav("vocals_44k.wav")
        if not wav.is_file():
            wav = self._wav("source_44k_stereo.wav")
        if not wav.is_file():
            return False
        audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)
        self._vmono = audio.mean(axis=1)
        self._vsr = sr
        return True

    def _line_origin_embedding(self, seg: Segment) -> np.ndarray | None:
        """Embedding of the original Japanese audio for this line (the target voice)."""
        if not self._load_vocals():
            return None
        sr = self._vsr
        sr = self._vsr
        a = max(0, int((seg.start - 0.1) * sr))
        b = min(self._vmono.size, int((seg.end + 0.1) * sr))
        if b - a < int(0.5 * sr):
            return None
        try:
            return self._embed_clip(self._vmono[a:b], sr)
        except Exception:  # noqa: BLE001
            return None

    def _similarity_to(self, path: str | Path, target: np.ndarray) -> float:
        try:
            audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
            return float(self._embed_clip(audio.mean(axis=1), sr) @ target)
        except Exception:  # noqa: BLE001
            return 0.0

    def _synth(self, text: str, seg, ref, ref_text, temperature=None, style: str | None = None):
        """Call the active voice engine, forwarding style only if it supports it."""
        if style and getattr(self._tts, "supports_style", False):
            try:
                return self._tts.synthesize(
                    text, seg.speaker, ref, ref_text, temperature=temperature, style_prompt=style
                )
            except TypeError:
                pass
        return self._tts.synthesize(text, seg.speaker, ref, ref_text, temperature=temperature)

    def _line_source_f0(self, seg) -> float | None:
        """Median pitch of the ORIGINAL actor on this line (emotion-aware target)."""
        if not self._load_vocals():
            return None
        try:
            sr = self._vsr
            a = max(0, int((seg.start - 0.05) * sr))
            b = min(self._vmono.size, int((seg.end + 0.05) * sr))
            if b - a < int(0.25 * sr):
                return None
            clip = self._vmono[a:b]
            if clip.size > sr * 4:
                mid = clip.size // 2
                clip = clip[mid - sr * 2: mid + sr * 2]
            return _f0_samples(clip, sr)
        except Exception:  # noqa: BLE001
            return None

    def _match_pitch(self, seg, clip: Path, fit_dir: Path) -> Path:
        """Shift a generated clip's median pitch toward the original actor's pitch."""
        seg.pitch_shift = 0.0
        if not bool(getattr(self.settings, "pitch_match", True)):
            return clip
        target = self._line_source_f0(seg)
        if not target:
            info = self.speakers.get(seg.speaker)
            ref = info.reference if info else None
            if ref:
                target = _f0_hz(str(ref))
        gen = _f0_hz(str(clip))
        seg.pitch_target_f0 = round(float(target or 0.0), 1)
        seg.pitch_gen_f0 = round(float(gen or 0.0), 1)
        if not target or not gen or gen <= 0 or target <= 0:
            return clip
        import math

        semi = 12.0 * math.log2(float(target) / float(gen))
        if abs(semi) < 0.30:
            return clip
        maxs = float(getattr(self.settings, "pitch_match_max_semitones", 3.0) or 3.0)
        semi = float(np.clip(semi, -abs(maxs), abs(maxs)))
        dst = fit_dir / f"pitch_{clip.stem}.wav"
        try:
            media.pitch_shift(clip, dst, semi)
            if dst.is_file() and dst.stat().st_size > 100:
                seg.pitch_shift = round(semi, 2)
                return dst
        except Exception as exc:  # noqa: BLE001
            self.log(f"pitch match skipped for line #{seg.id}: {exc}")
        return clip

    VOICE_SHIFT = {"female": 3.0, "male": -3.0, "girl": 5.0, "boy": 5.0, "elderly": -1.0}

    def _voiced_reference(self, ref_path, voice_type: str):
        """Pitch the reference clip so a male clip can voice a girl, etc."""
        shift = self.VOICE_SHIFT.get(str(voice_type or "auto").lower())
        if not shift or not ref_path:
            return ref_path
        src = Path(str(ref_path))
        if not src.is_file():
            return ref_path
        dst = self.work / f"refshift_{voice_type}_{src.stem}.wav"
        if dst.is_file():
            return str(dst)
        try:
            factor = 2.0 ** (shift / 12.0)
            import subprocess as _sp
            from .config import ffmpeg_exe

            flt = (f"asetrate={int(44100 * factor)},aresample=44100,"
                   f"atempo={1.0 / factor:.4f}")
            _sp.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                     "-i", str(src), "-filter:a", flt, "-ar", "44100",
                     "-ac", "1", str(dst)], check=True)
            return str(dst) if dst.is_file() else ref_path
        except Exception:  # noqa: BLE001
            return ref_path

    def _resynth(self, seg, text: str):
        """Synthesise one line again with different words, reusing its voice."""
        info = self.speakers.get(seg.speaker)
        ref, ref_text = (info.reference, info.reference_text) if info else (None, None)
        if str(getattr(self.settings, "ref_mode", "line")) == "line":
            lr, lt = self._line_reference(seg)
            if lr:
                ref, ref_text = lr, lt
        voice_type = (getattr(info, "voice_type", "auto") if info else "auto") or "auto"
        if voice_type != "auto":
            ref = self._voiced_reference(ref, voice_type)
        style = getattr(seg, "style_prompt", "") or None
        if style and getattr(self._tts, "supports_style", False):
            try:
                return self._tts.synthesize(text, seg.speaker, ref, ref_text,
                                            style_prompt=style)
            except TypeError:
                pass
        return self._tts.synthesize(text, seg.speaker, ref, ref_text)

    def _line_reference(self, seg: Segment) -> tuple[str | None, str | None]:
        """Reference = this line's own Japanese audio, with its own transcript.

        Sidesteps diarization entirely: the clone is guaranteed to be the actor who
        actually spoke this line, with the emotion they actually performed.
        """
        if getattr(self, "_vmono", None) is None:
            if not self._load_vocals():
                return None, None
        sr = self._vsr
        pad = 0.20
        a = max(0, int((seg.start - pad) * sr))
        b = min(self._vmono.size, int((seg.end + pad) * sr))
        if b - a < int(0.6 * sr):
            return None, None
        out_dir = self.work / "ref_lines"
        out_dir.mkdir(exist_ok=True)
        path = out_dir / f"line_{seg.id}.wav"
        if not path.is_file():
            sf.write(str(path), self._vmono[a:b], sr, subtype="PCM_16")
        return str(path), seg.src_text

    # ------------------------------------------------------------------ render
    def _anchor_for(self, label: str) -> np.ndarray | None:
        """Speaker embedding of a character's main reference voice (cached)."""
        if label in self._anchors:
            return self._anchors[label]
        info = self.speakers.get(label)
        if not info or not info.reference or not Path(info.reference).is_file():
            return None
        try:
            audio, sr = sf.read(str(info.reference), dtype="float32", always_2d=True)
            emb = self._embed_clip(audio.mean(axis=1), sr)
            self._anchors[label] = emb
            return emb
        except Exception:  # noqa: BLE001
            return None

    def render(self, output: str | Path | None = None, keep_work: bool = True, on_event=None) -> Path:
        """Render a dub; always unload every model/bridge, even on exception."""
        try:
            return self._render_impl(output=output, keep_work=keep_work, on_event=on_event)
        finally:
            self.close()

    def _render_impl(self, output: str | Path | None = None, keep_work: bool = True, on_event=None) -> Path:
        t0 = time.time()
        from .tts import DubTTS
        from .tts_xtts import make_tts
        from .emotion import rate_multiplier, temperature_for

        if not self.segments:
            self.load_project()
        ref_mode = getattr(self.settings, "ref_mode", "speaker")
        if ref_mode in ("line", "auto"):
            self.ensure_stems()
        if self.settings.separator == "none":
            bg = self._wav("original_44k.wav")
            bg = bg if bg.is_file() else None
        else:
            bg = self._wav("background_44k.wav")
            bg = bg if bg.is_file() else None

        clip_dir = self.work / "clips"
        clip_dir.mkdir(exist_ok=True)
        fit_dir = self.work / "fitted"
        fit_dir.mkdir(exist_ok=True)

        if self._tts is None:
            self._tts = make_tts(self.settings, 
                clip_dir,
                temperature=self.settings.tts_temperature,
                max_new_tokens=self.settings.tts_max_new_tokens,
            )

        limit = getattr(self.settings, "limit", None)
        offset = float(getattr(self.settings, "offset", 0.0) or 0.0)
        if offset and not limit:
            limit = 120.0

        def in_window(seg) -> bool:
            if not limit:
                return True
            return offset <= seg.start < offset + float(limit)

        todo = [
            s for s in self.segments
            if s.hi_text.strip() and not _skip_text(s.hi_text) and in_window(s)
        ]

        # lines with no speech under them are titles, signs or music -- dubbing them
        # puts voices into quiet scenes
        if getattr(self.settings, "skip_quiet_lines", True) and todo:
            try:
                import numpy as np
                import soundfile as sf

                from .media import choose_audio_stream  # noqa: F401  (kept for parity)
                wav = self._wav("vocals_16k.wav")
                if not wav.is_file():
                    wav = self._wav("source_16k.wav")
                if wav.is_file():
                    audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)
                    mono = audio.mean(axis=1)
                    floor = self._speech_floor() or 0.0
                    if floor > 0:
                        kept, dropped = [], []
                        for s in todo:
                            (dropped if self._is_silent(s, mono, sr, floor) else kept).append(s)
                        if dropped:
                            self.log(f"skipped {len(dropped)} line(s) with no speech "
                                     f"under them (signs, titles, music)")
                            todo = kept
            except Exception as exc:  # noqa: BLE001
                self.log(f"quiet-line check skipped ({type(exc).__name__})")
        self.log(
            f"generating Hindi speech for {len(todo)} lines ({len(self.speakers)} voices)"
            + (f", preview {offset:.0f}s..{offset + float(limit):.0f}s" if limit else "")
        )

        failures = 0
        voice_fallbacks = 0
        auto_swaps = 0
        reused = 0
        clone_retries = 0
        voice_low = 0
        style_fallbacks = 0
        error_streak = 0
        style_enabled = bool(getattr(self.settings, "style_match", True)
                             and getattr(self._tts, "supports_style", False))
        clone_check_on = bool(getattr(self.settings, "clone_check", True))
        from .emotions import style_prompt_for as _style_for
        for n, seg in enumerate(todo, 1):
            info = self.speakers.get(seg.speaker) or self.speakers.get("S1")
            ref = info.reference if info else None
            ref_text = info.reference_text if info else None
            temp = None
            if self.settings.use_emotion:
                from .emotions import params_for

                emo_ref = (info.emotion_refs or {}).get(seg.emotion) if info else None
                if emo_ref:
                    ref = emo_ref["reference"]
                    ref_text = emo_ref["reference_text"]
                temp, _rate = params_for(seg.emotion, self.settings.tts_temperature)
            style = _style_for(seg.emotion) if style_enabled else ""
            vp = (getattr(info, "voice_profile", "") if info else "") or ""
            if vp:
                from .config import ROOT
                vp_path = Path(vp) if Path(vp).is_file() else (ROOT / "voices" / vp)
                if vp_path.is_file():
                    ref = str(vp_path)
            elif ref_mode == "line":
                line_ref, line_txt = self._line_reference(seg)
                if line_ref:
                    ref, ref_text = line_ref, line_txt
            voice_type = (getattr(info, "voice_type", "auto") if info else "auto") or "auto"
            if voice_type != "auto":
                ref = self._voiced_reference(ref, voice_type)
            self._f0_cache = getattr(self, "_f0_cache", {})
            ref_f0 = None
            if ref:
                if str(ref) not in self._f0_cache:
                    self._f0_cache[str(ref)] = _f0_hz(str(ref))
                ref_f0 = self._f0_cache[str(ref)]

            # reuse a clip from an earlier render when the words did not change
            reuse = bool(getattr(self.settings, "reuse_clips", True))
            if reuse and seg.gen_path and Path(seg.gen_path).is_file() \
                    and seg.gen_text == seg.hi_text \
                    and (getattr(seg, "style_prompt", "") or "") == style \
                    and (not clone_check_on or float(getattr(seg, "voice_sim", 0.0) or 0.0) > 0):
                reused += 1
                _emit_ev(on_event, "line", n, len(todo), f"Cloned {n}/{len(todo)} (cached #{seg.id})")
                continue
            try:
                path = self._synth(seg.hi_text, seg, ref, ref_text, temperature=temp, style=style or None)
                # guard: an emotion voice must still sound like this character. If the clone
                # drifts to a different voice, fall back to the character's main reference.
                guard = float(getattr(self.settings, "voice_guard", 0.40))
                if (
                    self.settings.use_emotion
                    and guard > 0
                    and getattr(self.settings, "ref_mode", "speaker") != "line"
                    and ref != (info.reference if info else None)
                ):
                    anchor = self._anchor_for(seg.speaker)
                    if anchor is not None:
                        try:
                            audio, csr = sf.read(str(path), dtype="float32", always_2d=True)
                            sim = float(self._embed_clip(audio.mean(axis=1), csr) @ anchor)
                            if sim < guard:
                                fallback_ref = info.reference if info else None
                                fallback_txt = info.reference_text if info else None
                                path = self._synth(
                                    seg.hi_text, seg, fallback_ref, fallback_txt,
                                    temperature=temp, style=style or None,
                                )
                                voice_fallbacks += 1
                                seg.method = f"{seg.method}+voice_fallback"
                        except Exception:  # noqa: BLE001
                            pass
                gen_f0 = _f0_hz(str(path))
                if ref_f0 and gen_f0 and gen_f0 < ref_f0 * 0.75:
                    fb = info.reference if info else None
                    if fb and fb != ref:
                        try:
                            alt = self._synth(seg.hi_text, seg, fb,
                                              info.reference_text, temperature=temp,
                                              style=style or None)
                            alt_f0 = _f0_hz(str(alt))
                            if alt_f0 and alt_f0 > gen_f0 * 1.15:
                                path = alt
                                seg.method = (seg.method or "") + "+f0_guard"
                                voice_fallbacks += 1
                        except Exception:
                            pass

                seg.gen_path = str(path)
                seg.raw_gen_path = str(path)
                seg.gen_text = seg.hi_text
                seg.gen_dur = float(sf.info(str(path)).frames / sf.info(str(path)).samplerate)
                if ref_mode == "auto":
                    # keep the consistent per-character voice only if it actually resembles
                    # the actor in this line; otherwise clone from this line's own audio
                    target = self._line_origin_embedding(seg)
                    if target is not None:
                        thr = float(getattr(self.settings, "auto_voice_threshold", 0.55))
                        sim = self._similarity_to(path, target)
                        self._sims.append(round(float(sim), 3))
                        if sim < thr:
                            line_ref, line_txt = self._line_reference(seg)
                            if line_ref:
                                try:
                                    path = self._synth(
                                        seg.hi_text, seg, line_ref, line_txt,
                                        temperature=temp, style=style or None,
                                    )
                                    seg.gen_path = str(path)
                                    seg.gen_dur = float(
                                        sf.info(str(path)).frames / sf.info(str(path)).samplerate
                                    )
                                    auto_swaps += 1
                                    seg.method = f"{seg.method}+line_voice"
                                except Exception:  # noqa: BLE001
                                    pass
                # Style stability guard: an emotional style directive can occasionally
                # make VoxCPM2 run away (e.g. surprised on a short Hindi exclamation).
                # If the styled clip is far outside the original slot, retry neutral.
                if style:
                    try:
                        gd = sf.info(str(path)).frames / float(sf.info(str(path)).samplerate)
                        slot_d = max(0.3, float(seg.end - seg.start))
                        if gd > max(slot_d * 2.2, slot_d + 2.5) or gd < 0.20:
                            alt = self._synth(seg.hi_text, seg, ref, ref_text, temperature=temp, style=None)
                            ad = sf.info(str(alt)).frames / float(sf.info(str(alt)).samplerate)
                            if ad and ad < gd * 0.85:
                                path, style = alt, ""
                                style_fallbacks += 1
                                seg.method = f"{seg.method}+style_fallback"
                                self.log(f"line #{seg.id}: style ran {gd:.1f}s for a {slot_d:.1f}s slot -> neutral retry {ad:.1f}s")
                    except Exception:  # noqa: BLE001
                        pass
                # Automatic voice-cloning check: compare the generated line with the
                # speaker's WavLM anchor. Retry once with the main speaker reference
                # (and neutral style) if the clone drifted or the style changed timbre.
                if clone_check_on:
                    anchor = self._anchor_for(seg.speaker)
                    if anchor is not None:
                        try:
                            sim = self._similarity_to(path, anchor)
                            threshold = float(getattr(self.settings, "clone_check_threshold", 0.50) or 0.50)
                            if sim < threshold:
                                fb = info.reference if info else None
                                if fb and fb != ref:
                                    alt = self._synth(
                                        seg.hi_text, seg, fb, info.reference_text,
                                        temperature=temp, style=None,
                                    )
                                    sim2 = self._similarity_to(alt, anchor)
                                    if sim2 > sim:
                                        path, sim = alt, sim2
                                        style = ""
                                        seg.style_prompt = ""
                                        seg.method = f"{seg.method}+clone_retry"
                                        clone_retries += 1
                            seg.voice_sim = round(float(sim), 3)
                            if sim < threshold:
                                voice_low += 1
                                seg.method = f"{seg.method}+low_voice({sim:.2f})"
                                self.log(f"line #{seg.id}: voice similarity {sim:.2f} below {threshold:.2f} — review this line")
                        except Exception as exc:  # noqa: BLE001
                            self.log(f"clone check skipped for line #{seg.id}: {exc}")
                seg.style_prompt = style or ""
                seg.gen_path = str(path)
                seg.raw_gen_path = str(path)
                seg.gen_text = seg.hi_text
                seg.gen_dur = float(sf.info(str(path)).frames / float(sf.info(str(path)).samplerate))
            except Exception as exc:  # noqa: BLE001
                failures += 1
                error_streak += 1
                self.log(f"line #{seg.id} failed: {exc}")
                reason = (str(exc).strip().splitlines() or [type(exc).__name__])[0][:100]
                _emit_ev(on_event, "line", n, len(todo), f"Cloned {n}/{len(todo)} (skipped #{seg.id}: {reason})")
                if error_streak >= 3:
                    raise RuntimeError(f"{error_streak} consecutive lines failed — engine unavailable? Last error: {reason}") from exc
                continue
            error_streak = 0
            seg.status = "ok"
            _emit_ev(
                on_event,
                "line-audio",
                n,
                len(todo),
                f"Cloned {n}/{len(todo)} (#{seg.id} · {seg.emotion})",
                line_id=str(seg.id),
                audio=seg.gen_path or "",
                gen_dur=round(float(seg.gen_dur or 0.0), 3),
                speed=round(float(seg.speed or 1.0), 3),
            )
            if n % 10 == 0 or n == len(todo):
                self.log(f"  {n}/{len(todo)} lines")
                self.save_project()

        if failures:
            self.log(f"{failures} lines failed to synthesize and will be silent")
        if voice_fallbacks:
            self.log(
                f"{voice_fallbacks} line(s) had an emotion voice that did not match the character "
                f"-> fell back to the main reference"
            )
        if reused:
            self.log(f"reused {reused} cached line(s) from the previous render")
        if auto_swaps:
            self.log(
                f"{auto_swaps}/{len(todo)} line(s) did not match the actor -> re-cloned from that "
                f"line's own audio (auto voice mode)"
            )
        if style_fallbacks:
            self.log(f"style stability guard: {style_fallbacks} line(s) fell back to neutral delivery")
        if clone_check_on:
            self.log(
                f"voice-clone check: {clone_retries} line(s) re-cloned with the main speaker ref; "
                f"{voice_low} line(s) remain below {float(getattr(self.settings, 'clone_check_threshold', 0.50) or 0.50):.2f} (marked for review)"
            )

        # ---------------------------------------------------------- timing fit
        # Goal: the Hindi line should start and end with the Japanese line, so the
        # mouth stops moving when the audio stops. Three levers, in order:
        #   1. a global speed chosen from the episode's own median (not a fixed 1.2x)
        #   2. per-line atempo stretch toward the slot
        #   3. centering lines that are still too short, instead of leaving them
        #      start-aligned and ending early
        import statistics

        ordered = [s for s in todo if s.gen_path and Path(s.gen_path).is_file()]
        total = float(self.info.get("duration") or 0) or (max(s.end for s in self.segments) + 2.0)
        if offset:
            total -= offset
        if limit:
            total = min(total, float(limit))

        tail_pad = float(getattr(self.settings, "tail_pad", 0.18) or 0.0)
        plan = []
        pitch_count = 0
        pitch_total = 0.0
        for i, seg in enumerate(ordered):
            slot_start = seg.start
            next_start = ordered[i + 1].start if i + 1 < len(ordered) else (offset + total)
            slot_end = min(seg.end + tail_pad, max(next_start - 0.02, seg.end))
            target = max(0.30, slot_end - slot_start)
            if self.settings.use_emotion:
                from .emotions import params_for as _params_for

                _t, emo_rate = _params_for(seg.emotion, self.settings.tts_temperature)
                target = target / emo_rate
            trimmed = trim_silence(Path(seg.gen_path), fit_dir / f"trim_{Path(seg.gen_path).stem}.wav")
            # Automatic pitch match to the original actor's pitch for this line.
            try:
                matched = self._match_pitch(seg, Path(trimmed), fit_dir)
                if matched != Path(trimmed):
                    trimmed = matched
                    pitch_count += 1
                    pitch_total += abs(float(seg.pitch_shift or 0.0))
            except Exception as exc:  # noqa: BLE001
                self.log(f"pitch match skipped for line #{seg.id}: {exc}")
            if getattr(self.settings, "normalize_audio", True):
                trimmed = normalize_rms(
                    Path(trimmed), fit_dir / f"nrm_{Path(trimmed).stem}.wav",
                    target_db=float(getattr(self.settings, "target_rms_db", -20.0)),
                )
            dur = sf.info(str(trimmed)).frames / float(sf.info(str(trimmed)).samplerate)
            plan.append({"seg": seg, "clip": trimmed, "dur": dur, "target": target,
                         "slot_start": slot_start})
        if pitch_count:
            self.log(f"pitch match: shifted {pitch_count} line(s) toward the actor pitch "
                     f"(mean {pitch_total / max(1, pitch_count):.2f} semitones, max 3.0)")
        else:
            self.log("pitch match: all lines already close to the actor pitch")

        # 0) shorten instead of speed up: if a line runs long for its slot, try
        #    fewer words first -- atempo changes the timbre, different words do not
        if getattr(self.settings, "fit_by_rewording", True):
            from .hindi_style import compress

            rewritten = 0
            for p_ in plan:
                seg, target = p_["seg"], p_["target"]
                if target <= 0.4 or not seg.hi_text.strip():
                    continue
                ratio = p_["dur"] / target
                if ratio <= 1.10:
                    continue
                best_dur, best_text, best_clip = p_["dur"], seg.hi_text, p_["clip"]
                for level in (1, 2):
                    shorter = compress(best_text, level)
                    if not shorter or shorter == best_text:
                        continue
                    try:
                        cand = self._resynth(seg, shorter)
                    except Exception:  # noqa: BLE001
                        break
                    cand = trim_silence(Path(cand), fit_dir / f"rw_{Path(cand).stem}.wav")
                    try:
                        cand = self._match_pitch(seg, Path(cand), fit_dir)
                    except Exception:  # noqa: BLE001
                        pass
                    if getattr(self.settings, "normalize_audio", True):
                        cand = normalize_rms(
                            Path(cand), fit_dir / f"rw_n_{Path(cand).stem}.wav",
                            target_db=float(getattr(self.settings, "target_rms_db", -20.0)))
                    dur = sf.info(str(cand)).frames / float(sf.info(str(cand)).samplerate)
                    if dur < best_dur - 0.05:
                        best_dur, best_text, best_clip = dur, shorter, cand
                    if dur / target <= 1.06:
                        break
                if best_text != seg.hi_text:
                    seg.hi_text = best_text
                    p_["clip"], p_["dur"] = best_clip, best_dur
                    rewritten += 1
            if rewritten:
                self.log(f"fit by rewording: shortened {rewritten} line(s) so they need "
                         f"no speed-up (voice keeps its natural tone)")

        # All speech is generated (no TTS calls below): release the voice model
        # before the timeline assembly/mux so VRAM is not held after use.
        self.release_tts()

        # 1) adaptive global speed: make the median line fit its slot exactly
        base_speed = float(getattr(self.settings, "speech_speed", 1.0) or 1.0)
        if getattr(self.settings, "auto_speed", False) and plan:
            ratios = [p["dur"] / p["target"] for p in plan if p["target"] > 0.2]
            if ratios:
                median = statistics.median(ratios)
                base_speed = float(np.clip(median, 0.85, 1.50))
                self.log(
                    f"auto speech speed: Hindi runs {median:.2f}x the Japanese slot on this "
                    f"episode -> using {base_speed:.2f}x"
                )
        if abs(base_speed - 1.0) > 0.01:
            self.log(f"applying global speech speed {base_speed:.2f}x")

        placements: list[Placement] = []
        sync_rows = []
        muted = set(int(x) for x in (getattr(self, "muted_layers", []) or []))
        for p in plan:
            seg, clip, target = p["seg"], p["clip"], p["target"]
            if int(getattr(seg, "layer", 0) or 0) in muted:
                continue
            if self.settings.fit_timing:
                if abs(base_speed - 1.0) > 0.01:
                    clip = time_stretch(clip, fit_dir / f"spd_{clip.stem}.wav", base_speed)
                fitted, factor = fit_clip(
                    clip, target, fit_dir,
                    min_stretch=self.settings.min_stretch, max_stretch=self.settings.max_stretch,
                )
                seg.fit_factor = factor
            else:
                fitted = clip
            dur = sf.info(str(fitted)).frames / float(sf.info(str(fitted)).samplerate)

            # 3) honor manual dub_start if arranged on timeline, else centre short lines
            manual_start = getattr(seg, "dub_start", None)
            if manual_start is not None:
                start = float(manual_start)
            else:
                start = p["slot_start"]
                align = getattr(self.settings, "align", "auto")
                if align in ("auto", "center") and dur < target * 0.85:
                    start += (target - dur) / 2.0

            layer = int(getattr(seg, "layer", 0) or 0)
            placements.append(Placement(start=start - offset, path=str(fitted), original_dur=seg.dur, layer=layer))
            sync_rows.append({
                "id": seg.id, "speaker": seg.speaker, "emotion": seg.emotion,
                "slot_start": round(p["slot_start"], 2), "slot_dur": round(seg.dur, 2),
                "place_start": round(start, 2), "hindi_dur": round(dur, 2),
                "coverage": round(dur / max(target, 0.01), 2),
                "end_gap": round(max(0.0, (p["slot_start"] + seg.dur) - (start + dur)), 2),
            })

        if sync_rows:
            cov = sorted(r["coverage"] for r in sync_rows)
            early = sum(1 for r in sync_rows if r["end_gap"] > 0.30)
            long_lines = sum(1 for r in sync_rows if r["coverage"] > 1.10)
            self.log(
                f"sync: median coverage {statistics.median(cov):.2f}x slot, "
                f"{early}/{len(sync_rows)} lines end >0.3s early, {long_lines} overrun"
            )
            try:
                import csv

                with open(self.work / "sync_report.csv", "w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(sync_rows[0]))
                    writer.writeheader()
                    writer.writerows(sync_rows)
                self.log(f"sync report: {self.work / 'sync_report.csv'}")
            except Exception:  # noqa: BLE001
                pass

        self.log(f"mixing {len(placements)} clips over the background ...")
        _emit_ev(on_event, "line", len(todo), max(1, len(todo)), f"Mixing {len(placements)} clips over background...")
        bg_effective = float(self.settings.bg_gain)
        orig_audio = self._wav("source_44k_stereo.wav")
        voice_target_db = None
        music_target_db = None
        match_source = bool(getattr(self.settings, "match_source_levels", True))

        if match_source:
            try:
                orig_mono, osr = sf.read(str(orig_audio), dtype="float32", always_2d=True)
                orig_mono = orig_mono.mean(axis=1)
                total_src = orig_mono.size / osr
                gaps = gap_intervals(self.segments, total_src)
                music_target_db = measure_rms_db(orig_mono, osr, gaps)
                voice_wav = self._wav("vocals_44k.wav")
                if voice_wav.is_file():
                    voc_mono, vsr = sf.read(str(voice_wav), dtype="float32", always_2d=True)
                    voc_mono = voc_mono.mean(axis=1)
                    voice_target_db = measure_rms_db(
                        voc_mono, vsr, speech_intervals(self.segments)
                    )
                if music_target_db is not None and voice_target_db is not None:
                    self.log(
                        f"source levels: voice {voice_target_db:.1f} dBFS, music {music_target_db:.1f} dBFS "
                        f"-> matching the dub to these"
                    )
            except Exception as exc:  # noqa: BLE001
                self.log(f"source level measurement failed ({type(exc).__name__}: {exc})")

        if bg and match_source and orig_audio.is_file():
            try:
                # ONE global factor for the voice-free stem, so the music keeps the
                # source's own loudness. No per-window boosting, no ducking.
                stem_gain = 1.0
                try:
                    om, osr2 = sf.read(str(orig_audio), dtype="float32", always_2d=True)
                    sm, ssr2 = sf.read(str(bg), dtype="float32", always_2d=True)
                    o_db = 20 * np.log10(float(np.sqrt(np.mean(om.mean(axis=1) ** 2))) + 1e-12)
                    s_db = 20 * np.log10(float(np.sqrt(np.mean(sm.mean(axis=1) ** 2))) + 1e-12)
                    stem_gain = float(np.clip(10 ** ((o_db - s_db) / 20.0), 0.3, 4.0))
                    self.log(f"music kept untouched: global stem gain x{stem_gain:.2f}")
                except Exception:  # noqa: BLE001
                    stem_gain = 1.0
                bed = build_bed(
                    bg, orig_audio, self.segments,
                    total_duration=total, sr=self.settings.work_sr,
                    restore_gain=stem_gain,
                    stem_target_db=None,
                    offset=offset,
                )
                bed_path = write_mix(bed, self.work / "bed.wav", self.settings.work_sr)
                bg = bed_path
                self.log("background bed built: untouched source audio in gaps, stem under dialogue")
            except Exception as exc:  # noqa: BLE001
                self.log(f"bed build failed ({type(exc).__name__}: {exc}); using stem only")
        elif bg and getattr(self.settings, "restore_music", True):
            restore = self._music_restore_gain(bg)
            bg_effective *= restore
            self.log(f"music level restored x{restore:.2f}")
        mix, stats = assemble(
            placements,
            total_duration=total,
            sr=self.settings.work_sr,
            background=bg,
            bg_gain=bg_effective,
            speech_gain=self.settings.speech_gain,
            duck_db=float(getattr(self.settings, "duck_db", -4.0)),
            speech_target_db=voice_target_db if match_source else None,
        )
        mix_path = write_mix(mix, self.work / "dub_mix.wav", self.settings.work_sr)
        self.log(f"mix: {stats}")
        if getattr(self.settings, "skip_mux", False):
            self.save_project()
            self.log(f"mix saved, mux skipped -> {mix_path}")
            return mix_path

        suffix = self.video.suffix if self.video.suffix.lower() in (".mp4", ".mkv", ".mov") else ".mkv"
        is_preview = bool(limit)
        if output:
            final = Path(output)
            out_dir = final.parent
        elif is_preview:
            # partial dubs stay with the project, never pollute the output folder
            out_dir = self.work
            final = out_dir / f"{self.video.stem}.preview{suffix}"
        else:
            out_dir = OUTPUT_ROOT
            final = out_dir / f"{self.video.stem}.hindi{suffix}"
        out_dir.mkdir(parents=True, exist_ok=True)
        media.mux(self.video, mix_path, final, duration=limit if limit else None,
                  start_offset=offset if offset else None,
                  loudnorm=bool(getattr(self.settings, "final_loudnorm", True)))
        self.log(f"final video: {final}")
        if not is_preview:
            srt = self.work / f"{self.video.stem}.hi.srt"
            if srt.is_file():
                try:
                    shutil.copy2(srt, out_dir / srt.name)
                except OSError:
                    pass
            self.log(f"finished episode -> {final}")

        self.save_project()
        self.log(f"render finished in {(time.time()-t0)/60:.1f} min")
        if not keep_work:
            self.log("work directory kept (contains references, clips, project.json)")
        return final


def asdict_settings(settings: Settings) -> dict:
    return dict(settings.__dict__)


def _srt_ts(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")
