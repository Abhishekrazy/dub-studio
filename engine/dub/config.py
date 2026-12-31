"""Path and runtime configuration for the anime dubbing pipeline."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

def _default_root() -> Path:
    """The data root: the nearest folder above the code that holds the runtime.

    In this repo the engine lives in `<root>/rust-app/engine/`, so the root is
    the folder with `.venv`/`hf-cache`/`ffmpeg`; for a flat install it is the
    folder holding `engine.py` itself.
    """
    here = Path(__file__).resolve()
    parents = list(here.parents)
    # the runtime is the folder that holds the venv / caches
    for parent in parents:
        if (parent / ".venv").is_dir() or (parent / "hf-cache").is_dir():
            return parent
    # a flat install: engine.py sits directly in the data root
    for parent in parents:
        if parent.name.lower() == "engine":
            continue
        if (parent / "engine.py").is_file():
            return parent
    return Path(r"J:\Audio8-TTS")


ROOT = Path(os.environ.get("AUDIO8_ROOT", str(_default_root())))

# Keep every Hugging Face download inside the install folder, the same way the
# desktop app starts the engine. Without this a direct `dub_cli.py` run would
# look in %USERPROFILE%\.cache and pull a second copy of every model.
os.environ.setdefault("HF_HOME", str(ROOT / "hf-cache"))
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "hf-cache" / "hub"))

DUB_ROOT = Path(os.environ.get("AUDIO8_DUB_ROOT", str(ROOT / "dub_output")))
# finished episodes land here -- one file per episode, nothing else
OUTPUT_ROOT = Path(os.environ.get("AUDIO8_OUTPUT_ROOT", str(ROOT / "Dubbed")))


def voxcpm_ready() -> bool:
    """True only when VoxCPM2's isolated interpreter AND weights are on disk."""
    py = ROOT / ".venv-voxcpm" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.is_file():
        return False
    repo = ROOT / "voxcpm-cache" / "hub" / "models--openbmb--VoxCPM2"
    try:
        for weights in repo.glob("snapshots/*/model.safetensors"):
            if weights.stat().st_size < 1_000_000_000:
                continue
            vae = weights.parent / "audiovae.pth"
            if vae.is_file() and vae.stat().st_size > 100_000_000:
                return True
    except OSError:
        pass
    return False

# ffmpeg: prefer the local static build installed next to the app
_LOCAL_FFMPEG = ROOT / "ffmpeg" / "bin"


def ffmpeg_exe() -> str:
    local = _LOCAL_FFMPEG / "ffmpeg.exe"
    if local.is_file():
        return str(local)
    found = shutil.which("ffmpeg")
    if not found:
        raise RuntimeError(
            "ffmpeg not found. Run: "
            r".venv\Scripts\python.exe dub\fetch_ffmpeg.py"
        )
    return found


def ffprobe_exe() -> str:
    local = _LOCAL_FFMPEG / "ffprobe.exe"
    if local.is_file():
        return str(local)
    found = shutil.which("ffprobe")
    if not found:
        raise RuntimeError("ffprobe not found (install ffmpeg)")
    return found


class Settings:
    """Tunable pipeline settings (overridable from the CLI)."""

    def __init__(self, **kw):
        # audio
        self.work_sr = 44100          # final mix rate (matches the Audio8 codec)
        self.asr_sr = 16000           # whisper input rate
        # speech recognition
        self.asr_model = "openai/whisper-large-v3"
        self.source_lang: str | None = None   # None = auto-detect from the text
        self.audio_track: int | None = None   # 0-based track order, None = auto
        # diarization
        self.diarizer = "auto"                    # auto | sherpa | pyannote | wavlm
        self.diar_threshold = 0.65                # higher = fewer, larger speaker clusters
        self.faces = True                         # give every speaker a face avatar
        self.speakers: int | None = None          # force exactly N voices
        self.max_speakers = 8                     # cap when auto-detecting
        self.min_segment_for_reference = 2.5   # seconds
        self.max_reference_len = 8.0
        # separation
        self.separator = "demucs"      # demucs | none
        self.demucs_model = "htdemucs"   # htdemucs_ft collapsed the bed on dialogue-heavy anime
        self.bg_gain = 1.0
        # tts
        self.speech_gain = 1.0
        self.tts_temperature = 0.75
        self.tts_max_new_tokens = 1024
        # loudness: lines vary by ~14 dB without this
        self.normalize_audio = True
        self.target_rms_db = -20.0
        self.duck_db = 0.0           # 0 = leave the music alone; -4..-7 to duck under dialogue
        self.restore_music = True    # scale the Demucs bed back to the original loudness
        self.match_source_levels = True  # match the source's own voice/music dB instead of targets
        self.final_loudnorm = False  # loudnorm would re-raise everything above the source
        # voice matching
        self.skip_quiet_lines = True    # do not dub signs/titles/silence
        # audio8 | xtts | voxcpm (VoxCPM2 2B, 48 kHz clone).
        # Benchmark (Dec 2026): VoxCPM2 beat XTTS-v2 and Audio8 on Hindi WER and
        # speaker similarity, so make it default when its env + weights exist.
        # XTTS remains the fallback on installs without VoxCPM2.
        _has_voxcpm = voxcpm_ready()
        self.voice_engine = os.environ.get("AUDIO8_VOICE_ENGINE") or (
            "voxcpm" if _has_voxcpm else "xtts"
        )
        self.reuse_clips = True         # keep synthesised lines between renders
        self.pitch_match = True         # auto-shift generated pitch toward the actor/line pitch
        self.pitch_match_max_semitones = 3.0  # never chipmunk: at most a minor third
        self.style_match = True         # use emotion-guided VoxCPM2 style prompts
        self.clone_check = True         # verify every new line against the speaker voice
        self.clone_check_threshold = 0.50  # WavLM cosine re-clone below this with main speaker ref
        self.fit_by_rewording = True   # shorten the Hindi instead of speeding it up
        self.hindi_style = "everyday"   # standard | everyday | hinglish
        self.fetch_subs = True          # download subtitles when the file has none
        self.subtitle_path: str | None = None   # explicit .srt/.ass to dub from
        self.ref_mode = "line"           # line | auto | speaker — line matches the original actor best
        self.auto_voice_threshold = 0.55  # in "auto" mode, re-clone from the line below this
        self.ref_min_similarity = 0.55   # reject emotion clips that are a different person
        self.min_reference_sec = 1.8
        self.voice_guard = 0.40          # re-clone with the main voice if output drifts below this
        # cloned voices copy the reference's speaking rate, so a global speed-up is
        # usually needed for Hindi to fit Japanese timings
        self.speech_speed = 1.00
        # timing
        self.limit: float | None = None        # only dub the first N seconds (preview)
        self.fit_timing = True
        self.min_stretch = 0.95        # atempo floor: only tiny trims, never a slow voice
        self.max_stretch = 1.05        # atempo ceiling: reword instead of speeding up
        self.tail_pad = 0.18           # let lines run slightly past the last voiced frame
        self.align = "auto"            # auto|center|start — centre lines that cannot fill the slot
        self.auto_speed = False         # derive global speed from this episode's own ratio
        # translation        # "facebook/nllb-200-distilled-600M" | "indic-trans2" | "best-of-both"
        # | "hy-mt3" / "hy-mt3-1.8b" / "hy-mt3-7b" (Tencent Hy-MT3, 102 languages)
        _hy_cached = (ROOT / "hf-cache" / "hub" / "models--tencent--Hy-MT3-1.8B").is_dir()
        self.mt_model = os.environ.get("AUDIO8_MT_MODEL") or (
            "hy-mt3-1.8b" if _hy_cached else "facebook/nllb-200-distilled-600M"
        )
        self.gender_aware = True         # Hy-MT3 prompt uses speaker/listener gender context
        # emotion
        self.use_emotion = True          # tag lines + use emotion guidance automatically
        self.emotion_model = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
        for k, v in kw.items():
            setattr(self, k, v)

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

    def __repr__(self) -> str:
        return f"Settings({self.as_dict()})"
