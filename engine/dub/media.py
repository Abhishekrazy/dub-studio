"""Thin wrappers around ffmpeg / ffprobe."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from .config import ffmpeg_exe, ffprobe_exe


class FFmpegError(RuntimeError):
    pass


def _run(cmd: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or "").strip().splitlines()[-12:])
        raise FFmpegError(f"{Path(cmd[0]).name} failed ({proc.returncode}):\n{tail}")
    return proc


def probe(path: str | Path) -> dict:
    """Return duration, stream info for a media file."""
    out = _run([
        ffprobe_exe(), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ])
    data = json.loads(out.stdout or "{}")
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    audio_streams = [
        {
            "index": s.get("index"),
            "order": i,
            "codec": s.get("codec_name"),
            "channels": s.get("channels"),
            "language": (s.get("tags") or {}).get("language"),
            "title": (s.get("tags") or {}).get("title"),
            "default": bool((s.get("disposition") or {}).get("default")),
        }
        for i, s in enumerate(x for x in streams if x.get("codec_type") == "audio")
    ]
    subtitle_streams = [
        {
            "index": s.get("index"),
            "order": i,
            "codec": s.get("codec_name"),
            "language": (s.get("tags") or {}).get("language"),
            "title": (s.get("tags") or {}).get("title"),
        }
        for i, s in enumerate(x for x in streams if x.get("codec_type") == "subtitle")
    ]
    duration = float(data.get("format", {}).get("duration") or 0.0)
    if not duration and video:
        duration = float(video.get("duration") or 0.0)
    return {
        "path": str(path),
        "duration": duration,
        "has_video": video is not None,
        "video_codec": (video or {}).get("codec_name"),
        "width": (video or {}).get("width"),
        "height": (video or {}).get("height"),
        "has_audio": audio is not None,
        "audio_codec": (audio or {}).get("codec_name"),
        "sample_rate": (audio or {}).get("sample_rate"),
        "channels": (audio or {}).get("channels"),
        "audio_streams": audio_streams,
        "subtitle_streams": subtitle_streams,
    }


# which original language we are most likely to want, per source
_LANG_PRIORITY = {"ja": ("jpn", "ja"), "en": ("eng", "en"), "zh": ("chi", "zho", "zh"),
                  "ko": ("kor", "ko"), "hi": ("hin", "hi")}


def choose_audio_stream(info: dict, source_lang: str | None = None, forced_order: int | None = None) -> dict:
    """Pick which audio track to dub from.

    Priority: explicit order -> track tagged for the wanted language -> a Japanese
    track (anime almost always has one) -> the default-disposition track -> first.
    """
    streams = info.get("audio_streams") or []
    if not streams:
        return {"index": None, "order": 0, "language": None}
    if forced_order is not None:
        for s in streams:
            if s["order"] == forced_order:
                return s
        raise ValueError(f"audio track {forced_order} not found (file has {len(streams)})")

    wanted: tuple[str, ...] = ()
    if source_lang:
        wanted = _LANG_PRIORITY.get(source_lang.lower()[:2], (source_lang.lower(),))
    else:
        wanted = ("jpn", "ja")
    for code in wanted:
        for s in streams:
            if (s.get("language") or "").lower() == code:
                return s
    for s in streams:
        if s.get("default"):
            return s
    return streams[0]


def extract_audio(
    src: str | Path,
    dst: str | Path,
    sr: int = 16000,
    mono: bool = True,
    codec: str | None = None,
    stream_index: int | None = None,
) -> Path:
    """Decode an audio stream of `src` to a WAV at `sr`."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src)]
    if stream_index is not None:
        cmd += ["-map", f"0:{stream_index}"]
    else:
        cmd += ["-map", "0:a:0"]
    cmd += ["-vn", "-sn", "-dn", "-ar", str(sr), "-ac", "1" if mono else "2"]
    cmd += ["-c:a", codec] if codec else []
    cmd.append(str(dst))
    _run(cmd)
    return dst


def extract_clip(
    src: str | Path, dst: str | Path, start: float, duration: float, sr: int = 44100, mono: bool = True
) -> Path:
    """Cut [start, start+duration] out of the audio stream."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run([
        ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{max(0.0, start):.3f}", "-t", f"{max(0.05, duration):.3f}",
        "-i", str(src), "-vn", "-ar", str(sr), "-ac", "1" if mono else "2", str(dst),
    ])
    return dst


def _atempo_chain(factor: float) -> list[str]:
    """ffmpeg's atempo only accepts 0.5-2.0 per instance, so chain it."""
    factor = float(factor)
    if abs(factor - 1.0) < 1e-3:
        return []
    parts: list[str] = []
    remaining = factor
    while remaining > 2.0:
        parts.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        parts.append("atempo=0.5")
        remaining /= 0.5
    parts.append(f"atempo={remaining:.6f}")
    return parts


def time_stretch(src: str | Path, dst: str | Path, factor: float) -> Path:
    """Pitch-preserving time stretch. factor > 1 shortens the audio."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    chain = _atempo_chain(factor)
    if not chain:
        _run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), str(dst)])
        return dst
    _run([
        ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src), "-filter:a", ",".join(chain), str(dst),
    ])
    return dst


def pitch_shift(src: str | Path, dst: str | Path, semitones: float) -> Path:
    """Pitch-shift a clip by semitones while preserving duration and formants.

    Uses ffmpeg's rubberband filter (available in the bundled build). Positive
    semitones raise pitch; negative lowers it. Used for automatic pitch matching
    of cloned speech to the original actor's line/reference pitch.
    """
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    semis = float(np.clip(float(semitones), -12.0, 12.0))
    ratio = float(2.0 ** (semis / 12.0))
    _run([
        ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src), "-filter:a",
        f"rubberband=pitch={ratio:.6f}:formant=preserved",
        "-c:a", "pcm_s16le", str(dst),
    ])
    return dst


def mux(
    video: str | Path,
    audio: str | Path,
    dst: str | Path,
    audio_bitrate: str = "192k",
    copy_video: bool = True,
    loudnorm: bool = True,
    duration: float | None = None,
    start_offset: float | None = None,
) -> Path:
    """Combine the video stream from `video` with `audio`."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y"]
    if start_offset:
        cmd += ["-ss", f"{float(start_offset):.3f}"]
    cmd += ["-i", str(video), "-i", str(audio),
            "-map", "0:v:0", "-map", "1:a:0"]
    if duration:
        cmd += ["-t", f"{float(duration):.3f}"]
    cmd += ["-c:v", "copy"] if copy_video else ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]
    if loudnorm:
        # EBU R128 normalisation so the finished episode sits at a consistent level
        cmd += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]
    cmd += ["-c:a", "aac", "-b:a", audio_bitrate, "-ar", "48000", "-shortest"]
    cmd += ["-movflags", "+faststart"] if str(dst).lower().endswith(".mp4") else []
    cmd.append(str(dst))
    _run(cmd)
    return dst


def encode_wav_to_aac(src: str | Path, dst: str | Path, bitrate: str = "192k") -> Path:
    _run([
        ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src), "-c:a", "aac", "-b:a", bitrate, str(dst),
    ])
    return Path(dst)


def extract_subtitle(src: str | Path, dst: str | Path, stream_index: int | None = None) -> Path:
    """Copy one embedded subtitle stream out to its own file."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
           "-map", f"0:{stream_index}" if stream_index is not None else "0:s:0"]
    cmd += [str(dst)]
    _run(cmd)
    return dst
