"""Timeline assembly: fit generated speech into original timings and mix with the background."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .media import time_stretch


@dataclass
class Placement:
    start: float
    path: str
    original_dur: float      # duration of the source (Japanese) line
    border: float = 0.0      # gap to the next line, used for fade-outs
    layer: int = 0           # audio track / layer (0 = primary, 1+ = simultaneous speakers)


def auto_assign_layers(segments, min_gap: float = 0.02) -> int:
    """Assign each segment to the lowest non-overlapping audio layer.

    When multiple speakers talk at the same time, they are placed on separate
    layers so `assemble()` mixes them simultaneously instead of truncating.
    Returns the total number of layers used.
    """
    ordered = sorted(
        segments,
        key=lambda s: float(s.get("dub_start") if isinstance(s, dict) and s.get("dub_start") is not None
                            else (getattr(s, "dub_start", None) if not isinstance(s, dict) and getattr(s, "dub_start", None) is not None
                                  else (s["start"] if isinstance(s, dict) else s.start))),
    )
    layer_ends: list[float] = []
    for seg in ordered:
        is_dict = isinstance(seg, dict)
        s_start = seg.get("dub_start") if is_dict else getattr(seg, "dub_start", None)
        if s_start is None:
            s_start = seg["start"] if is_dict else seg.start
        s_start = float(s_start)
        s_end = float(seg["end"] if is_dict else seg.end)
        gen_dur = float((seg.get("gen_dur") if is_dict else getattr(seg, "gen_dur", 0.0)) or 0.0)
        eff_end = max(s_end, s_start + gen_dur)

        placed_layer = None
        for idx, end_t in enumerate(layer_ends):
            if s_start >= end_t + min_gap:
                placed_layer = idx
                layer_ends[idx] = eff_end
                break
        if placed_layer is None:
            placed_layer = len(layer_ends)
            layer_ends.append(eff_end)

        if is_dict:
            seg["layer"] = placed_layer
        else:
            seg.layer = placed_layer
    return max(1, len(layer_ends))


def trim_silence(src: str | Path, dst: str | Path, keep: float = 0.04) -> Path:
    """Strip leading/trailing silence from a generated clip.

    TTS output usually carries a few hundred ms of padding; on dense dialogue that
    padding is the difference between fitting and being cut off mid-word.
    """
    import soundfile as sf

    audio, sr = sf.read(str(src), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if mono.size < int(0.05 * sr):
        return Path(src)
    frame = max(1, int(0.01 * sr))
    n = mono.size // frame
    if n < 3:
        return Path(src)
    rms = np.sqrt(np.mean(mono[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    peak = float(rms.max())
    if peak <= 1e-6:
        return Path(src)
    active = np.where(rms > max(peak * 0.02, 0.0015))[0]
    if active.size == 0:
        return Path(src)
    start = max(0, int((active[0] * frame) - keep * sr))
    end = min(mono.size, int(((active[-1] + 1) * frame) + keep * sr))
    if end - start < int(0.1 * sr):
        return Path(src)
    if start <= 0 and end >= mono.size:
        return Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), audio[start:end], sr, subtype="PCM_16")
    return dst


def fit_clip(
    src: Path,
    target_dur: float,
    tmp_dir: Path,
    min_stretch: float = 0.80,
    max_stretch: float = 1.35,
    tolerance: float = 0.04,
) -> tuple[Path, float]:
    """Time-stretch `src` toward `target_dur`. Returns (path, atempo factor used).

    atempo factor > 1 speeds the clip up (shorter); < 1 slows it down (longer).
    To fit a clip of duration G into a slot T the factor is G/T.
    """
    info = sf.info(str(src))
    gen_dur = info.frames / float(info.samplerate)
    if gen_dur <= 0.01 or target_dur <= 0.2:
        return src, 1.0

    factor = gen_dur / target_dur            # >1 => generated speech is too long, speed up
    factor = float(np.clip(factor, min_stretch, max_stretch))
    if abs(factor - 1.0) <= tolerance:
        return src, 1.0
    dst = tmp_dir / f"{src.stem}_fit{src.suffix}"
    time_stretch(src, dst, factor)
    return dst, factor


def _fade(audio: np.ndarray, sr: int, fade_in: float = 0.01, fade_out: float = 0.02) -> np.ndarray:
    n_in = min(int(sr * fade_in), len(audio) // 2)
    n_out = min(int(sr * fade_out), len(audio) // 2)
    if n_in > 0:
        audio[:n_in] *= np.linspace(0.0, 1.0, n_in, dtype=np.float32)
    if n_out > 0:
        audio[-n_out:] *= np.linspace(1.0, 0.0, n_out, dtype=np.float32)
    return audio


def normalize_rms(
    src: str | Path,
    dst: str | Path,
    target_db: float = -20.0,
    peak_db: float = -1.5,
) -> Path:
    """Level every generated line to a common RMS so no line is 14 dB louder than another."""
    import soundfile as sf

    audio, sr = sf.read(str(src), dtype="float32", always_2d=True)
    if audio.size == 0:
        return Path(src)
    rms = float(np.sqrt(np.mean(audio ** 2)) + 1e-12)
    if rms <= 1e-7:
        return Path(src)
    gain = 10 ** (target_db / 20.0) / rms
    peak = float(np.max(np.abs(audio))) * gain
    ceiling = 10 ** (peak_db / 20.0)
    if peak > ceiling:
        gain *= ceiling / peak
    out = np.clip(audio * gain, -1.0, 1.0).astype(np.float32)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), out, sr, subtype="PCM_16")
    return dst


def duck_gain(speech: np.ndarray, sr: int, duck_db: float = -7.0, hop_s: float = 0.02) -> np.ndarray:
    """Per-sample gain curve that lowers the music while someone is talking."""
    hop = max(1, int(hop_s * sr))
    n = speech.size // hop
    if n < 2 or duck_db >= 0:
        return np.ones(speech.size, dtype=np.float32)
    frames = speech[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    active = (20 * np.log10(rms + 1e-9) > -45.0).astype(np.float32)
    if active.sum() == 0:
        return np.ones(speech.size, dtype=np.float32)
    # smooth so the music does not pump: ~120 ms attack, ~300 ms release
    attack = max(1, int(0.12 / hop_s))
    release = max(attack, int(0.30 / hop_s))
    curve = np.convolve(active, np.ones(attack) / attack, mode="same")
    curve = np.convolve(curve, np.ones(release) / release, mode="same")
    curve = np.clip(curve, 0.0, 1.0)
    gain_db = duck_db * curve
    gain = (10 ** (gain_db / 20.0)).astype(np.float32)
    full = np.repeat(gain, hop)
    if full.size < speech.size:
        full = np.pad(full, (0, speech.size - full.size), mode="edge")
    return full[: speech.size]


def db_to_gain(db: float) -> float:
    return float(10 ** (float(db) / 20.0))


def measure_rms_db(audio: np.ndarray, sr: int, intervals: list[tuple[float, float]]) -> float | None:
    """RMS (dBFS) of `audio` over the given [(start, end)] intervals."""
    pieces = []
    for a, b in intervals:
        i, j = max(0, int(a * sr)), min(audio.size, int(b * sr))
        if j - i > int(0.05 * sr):
            pieces.append(audio[i:j])
    if not pieces:
        return None
    joined = np.concatenate(pieces)
    rms = float(np.sqrt(np.mean(joined ** 2) + 1e-12))
    return float(20 * np.log10(rms + 1e-12))


def speech_intervals(segments) -> list[tuple[float, float]]:
    return [(s.start, s.end) for s in segments if s.end > s.start]


def gap_intervals(segments, total: float, min_len: float = 0.6) -> list[tuple[float, float]]:
    """Intervals with no dialogue (where only music/SFX plays)."""
    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for s in sorted(segments, key=lambda x: x.start):
        if s.start - cursor >= min_len:
            gaps.append((cursor, s.start))
        cursor = max(cursor, s.end)
    if total - cursor >= min_len:
        gaps.append((cursor, total))
    return gaps


def build_bed(
    clean_bed: str | Path,
    original: str | Path,
    segments,
    total_duration: float,
    sr: int,
    restore_gain: float = 1.0,
    stem_target_db: float | None = None,
    offset: float = 0.0,
    attack_s: float = 0.08,
    release_s: float = 0.25,
) -> np.ndarray:
    """Background bed: full original audio in gaps, voice-free stem under dialogue.

    Demucs attenuates (and on some content nearly deletes) the music bed, which made
    the soundtrack inaudible. Where nobody is speaking there is no reason to use the
    stem at all -- use the untouched original there, and keep only the voice-free stem
    underneath the dialogue.
    """
    import soundfile as sf

    clean, csr = sf.read(str(clean_bed), dtype="float32", always_2d=True)
    orig, osr = sf.read(str(original), dtype="float32", always_2d=True)
    if csr != sr:
        import torch
        import torchaudio

        clean = torchaudio.functional.resample(torch.from_numpy(clean.T), csr, sr).numpy().T
    if osr != sr:
        import torch
        import torchaudio

        orig = torchaudio.functional.resample(torch.from_numpy(orig.T), osr, sr).numpy().T
    total = int(round(total_duration * sr))
    start = max(0, int(round(offset * sr)))

    def fit(a: np.ndarray) -> np.ndarray:
        a = a[start: start + total]          # select the window actually being dubbed
        if a.shape[1] == 1:
            a = np.repeat(a, 2, axis=1)
        if a.shape[0] < total:
            a = np.concatenate([a, np.zeros((total - a.shape[0], 2), dtype=np.float32)], axis=0)
        return a[:total]

    clean = fit(clean) * float(restore_gain)
    orig = fit(orig)

    # match the voice-free stem to the source's own music level (measured in the gaps)
    if stem_target_db is not None:
        gaps = gap_intervals(segments, total_duration + offset)
        gaps = [(max(0.0, a - offset), max(0.0, b - offset)) for a, b in gaps]
        stem_now = measure_rms_db(clean.mean(axis=1), sr, gaps)
        if stem_now is not None:
            gain = float(np.clip(db_to_gain(stem_target_db) / db_to_gain(stem_now), 0.05, 20.0))
            clean = clean * gain

    mask = np.zeros(total, dtype=np.float32)
    for seg in segments:
        a = max(0, int((seg.start - offset) * sr))
        b = min(total, int((seg.end - offset) * sr))
        if b > a:
            mask[a:b] = 1.0
    # smooth the mask so music does not switch abruptly
    hop = max(1, int(0.01 * sr))
    n = total // hop
    if n > 2:
        frames = mask[: n * hop].reshape(n, hop).mean(axis=1)
        up = np.convolve(frames, np.ones(max(1, int(attack_s / 0.01))) / max(1, int(attack_s / 0.01)), mode="same")
        down = np.convolve(frames, np.ones(max(1, int(release_s / 0.01))) / max(1, int(release_s / 0.01)), mode="same")
        smooth = np.clip(np.maximum(up, down), 0.0, 1.0)
        mask = np.repeat(smooth, hop)
        if mask.size < total:
            mask = np.pad(mask, (0, total - mask.size), mode="edge")
        mask = mask[:total]
    bed = orig * (1.0 - mask[:, None]) + clean * mask[:, None]
    return bed.astype(np.float32)


def assemble(
    placements: list[Placement],
    total_duration: float,
    sr: int,
    background: str | Path | None = None,
    bg_gain: float = 1.0,
    speech_gain: float = 1.0,
    trim_overlap: bool = True,
    duck_db: float = -7.0,
    speech_target_db: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Build a stereo mix of dubbed speech over the (voice-free) background."""
    total = int(round(total_duration * sr))
    speech = np.zeros(total, dtype=np.float32)

    ordered = sorted(placements, key=lambda p: (int(getattr(p, "layer", 0) or 0), p.start))
    # Map each placement to the next placement on the SAME layer so different layers
    # (simultaneous speakers) mix together without truncating each other.
    next_same_layer: dict[int, float] = {}
    for idx in range(len(ordered) - 1):
        cur_layer = int(getattr(ordered[idx], "layer", 0) or 0)
        nxt_layer = int(getattr(ordered[idx + 1], "layer", 0) or 0)
        if cur_layer == nxt_layer:
            next_same_layer[idx] = ordered[idx + 1].start

    stats = {"placed": 0, "skipped": 0, "trimmed": 0, "overrun": 0.0}

    for idx, place in enumerate(ordered):
        audio, file_sr = sf.read(place.path, dtype="float32", always_2d=True)
        mono = audio.mean(axis=1) if audio.ndim > 1 else audio
        if file_sr != sr:
            import torch
            import torchaudio

            mono = torchaudio.functional.resample(
                torch.from_numpy(mono), file_sr, sr
            ).numpy()

        start = int(round(place.start * sr))
        if start >= total:
            stats["skipped"] += 1
            continue

        # Do not run over the next line on the SAME layer: truncate with a short fade.
        if trim_overlap and idx in next_same_layer:
            next_start = int(round(next_same_layer[idx] * sr))
            limit = max(0, next_start - start)
            if limit > int(0.15 * sr) and len(mono) > limit:
                orig_len = len(mono)
                fade_n = min(int(0.06 * sr), limit // 2)
                mono = mono[:limit].copy()
                if fade_n > 0:
                    mono[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
                stats["trimmed"] += 1
                stats["overrun"] += (orig_len - limit) / sr

        mono = _fade(mono, sr)
        end = min(total, start + len(mono))
        speech[start:end] += mono[: end - start] * speech_gain
        stats["placed"] += 1

    # background bed
    if speech_target_db is not None and np.any(speech):
        active = np.abs(speech) > 1e-4
        if active.any():
            cur = float(np.sqrt(np.mean(speech[active] ** 2) + 1e-12))
            target = db_to_gain(speech_target_db)
            gain = float(np.clip(target / max(cur, 1e-6), 0.05, 20.0))
            speech *= gain
            stats["speech_gain_db"] = round(20 * np.log10(gain + 1e-12), 2)

    if background:
        bg, bg_sr = sf.read(str(background), dtype="float32", always_2d=True)
        if bg_sr != sr:
            import torch
            import torchaudio

            bg = torchaudio.functional.resample(
                torch.from_numpy(bg.T), bg_sr, sr
            ).numpy().T
        if bg.shape[0] < total:
            pad = np.zeros((total - bg.shape[0], bg.shape[1]), dtype=np.float32)
            bg = np.concatenate([bg, pad], axis=0)
        else:
            bg = bg[:total]
        bg = bg * bg_gain
    else:
        bg = np.zeros((total, 2), dtype=np.float32)

    if bg.shape[1] == 1:
        bg = np.repeat(bg, 2, axis=1)

    # duck the music under dialogue so quiet lines stay audible
    if duck_db < 0 and np.any(speech):
        gain = duck_gain(speech, sr, duck_db=duck_db)
        bg = bg * gain[:, None]
        stats["ducked_db"] = duck_db

    mix = bg.copy()
    mix[:, 0] += speech
    mix[:, 1] += speech

    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.97:
        mix *= 0.97 / peak
        stats["normalised"] = True
    stats["peak"] = peak
    return mix.astype(np.float32), stats


def write_mix(mix: np.ndarray, dst: str | Path, sr: int) -> Path:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), mix, sr, subtype="PCM_16")
    return dst


def temp_dir(parent: str | Path, name: str = "clips") -> Path:
    d = Path(parent) / name
    d.mkdir(parents=True, exist_ok=True)
    return d
