"""Subtitle parsing: SRT and ASS/SSA -> timed cues."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Cue:
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def _ts_srt(value: str) -> float:
    """00:01:02,500 or 00:01:02.500 -> seconds"""
    value = value.strip().replace(",", ".")
    parts = value.split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    return float(value)


def _ts_ass(value: str) -> float:
    """0:01:02.50 -> seconds"""
    h, m, s = value.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


_TAG_RE = re.compile(r"<[^>]+>|\{[^}]*\}")
_ASS_OVERRIDE = re.compile(r"\{[^}]*\}")


def clean_text(text: str) -> str:
    """Strip subtitle markup, ASS overrides, and collapse whitespace."""
    text = text.replace("\\N", " ").replace("\\n", " ")
    text = _ASS_OVERRIDE.sub("", text)
    text = _TAG_RE.sub("", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def read_srt(path: str | Path) -> list[Cue]:
    raw = Path(path).read_text(encoding="utf-8-sig", errors="replace").replace("\r\n", "\n")
    cues: list[Cue] = []
    for block in re.split(r"\n\s*\n", raw):
        lines = [ln for ln in block.split("\n") if ln.strip() != ""]
        if not lines:
            continue
        time_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if time_idx is None:
            continue
        start_s, end_s = [p.strip() for p in lines[time_idx].split("-->")[:2]]
        try:
            start, end = _ts_srt(start_s), _ts_srt(end_s)
        except ValueError:
            continue
        text = clean_text(" ".join(lines[time_idx + 1:]))
        if text:
            cues.append(Cue(start, end, text))
    return cues


def read_ass(path: str | Path) -> list[Cue]:
    raw = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    cues: list[Cue] = []
    fields: list[str] | None = None
    in_events = False
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("[events]"):
            in_events = True
            continue
        if stripped.startswith("[") and in_events:
            in_events = False
        if not in_events:
            continue
        if stripped.lower().startswith("format:"):
            fields = [f.strip().lower() for f in stripped.split(":", 1)[1].split(",")]
            continue
        if not stripped.lower().startswith("dialogue:") or not fields:
            continue
        payload = stripped.split(":", 1)[1]
        parts = payload.split(",", len(fields) - 1)
        if len(parts) < len(fields):
            continue
        row = dict(zip(fields, parts))
        try:
            start = _ts_ass(row["start"])
            end = _ts_ass(row["end"])
        except (KeyError, ValueError):
            continue
        # skip comment/positioning junk but keep the words
        text = clean_text(row.get("text", ""))
        if not text:
            continue
        style = (row.get("style") or "").lower()
        if any(tok in style for tok in ("sign", "title", "op", "ed")):
            # keep signs out of dubbing (song/lyric/typesetting lines)
            if "song" in style or "lyric" in style:
                continue
        cues.append(Cue(start, end, text))
    return cues


def read_subtitle(path: str | Path) -> list[Cue]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".srt":
        cues = read_srt(path)
    elif suffix in (".ass", ".ssa"):
        cues = read_ass(path)
    elif suffix == ".vtt":
        cues = read_srt(_vtt_to_srt(path))
    else:
        raise ValueError(f"unsupported subtitle format: {suffix}")
    return merge_cues(cues)


def _vtt_to_srt(path: Path) -> Path:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    text = re.sub(r"^WEBVTT.*?\n\n", "", text, flags=re.S).replace(".", ",", 0)
    tmp = path.with_suffix(".srt.tmp")
    tmp.write_text(text, encoding="utf-8")
    return tmp


def merge_cues(cues: list[Cue], gap: float = 0.15, max_len: float = 20.0) -> list[Cue]:
    """Join cues that are adjacent (same/next line of one utterance)."""
    if not cues:
        return []
    cues = sorted(cues, key=lambda c: c.start)
    merged = [cues[0]]
    for cue in cues[1:]:
        prev = merged[-1]
        if cue.start - prev.end <= gap and (cue.end - prev.start) <= max_len:
            prev.end = max(prev.end, cue.end)
            prev.text = f"{prev.text} {cue.text}".strip()
        else:
            merged.append(cue)
    return merged


def find_sidecar(video: str | Path, suffixes=(".srt", ".ass", ".ssa")) -> Path | None:
    """Look for a subtitle file sitting next to the video with a matching stem."""
    video = Path(video)
    for suffix in suffixes:
        cand = video.with_suffix(suffix)
        if cand.is_file():
            return cand
    # common patterns: episode.eng.srt, episode.hi.ass, episode.en.srt
    stem = video.stem
    for suffix in suffixes:
        for p in sorted(video.parent.glob(f"*{suffix}")):
            if p.stem.startswith(stem) or stem in p.name:
                return p
    return None
