"""Build a synthetic 'anime episode' to test the dubbing pipeline end to end.

Creates a 20 s video with two distinct voices (one pitch-shifted) over a music bed,
plus a sidecar-free audio track, so ASR + diarization + separation all get exercised.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audio8_core import get_engine  # noqa: E402
from dub.config import ffmpeg_exe  # noqa: E402
import subprocess  # noqa: E402

WORK = Path(r"J:\Audio8-TTS\dub_output\_test_episode")
WORK.mkdir(parents=True, exist_ok=True)
SR = 44100

LINES = [
    (1.0, "A", "Where are we going now?"),
    (6.0, "B", "Just follow me and stay quiet."),
    (11.0, "A", "I think someone is following us."),
    (16.0, "B", "Then we need to run right now."),
]


def pitch_shift(src: Path, dst: Path, ratio: float) -> Path:
    # asetrate changes pitch; atempo restores the original duration
    subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
         "-af", f"asetrate={SR*ratio},aresample={SR},atempo={1/ratio:.6f}", str(dst)],
        check=True,
    )
    return dst


def music_bed(duration: float) -> np.ndarray:
    """Simple chord arpeggio so there is something for Demucs to keep."""
    t = np.linspace(0, duration, int(SR * duration), endpoint=False, dtype=np.float32)
    out = np.zeros_like(t)
    chords = [(220.0, 277.18, 329.63), (196.0, 246.94, 293.66), (174.61, 220.0, 261.63)]
    beat = 0.5
    for i in range(int(duration / beat) + 1):
        chord = chords[i % len(chords)]
        start = int(i * beat * SR)
        end = min(len(t), start + int(beat * 2 * SR))
        if start >= len(t):
            break
        seg_t = t[start:end] - t[start]
        env = np.exp(-3.0 * seg_t) * 0.09
        tone = sum(np.sin(2 * np.pi * f * seg_t) for f in chord) / 3.0
        out[start:end] += (tone * env).astype(np.float32)
    return out


def main() -> int:
    engine = get_engine().load()
    placed = []
    for start, voice, text in LINES:
        res = engine.synthesize(text, temperature=0.7, split=False)
        path = WORK / f"line_{voice}_{int(start)}.wav"
        engine.save(res, path)
        placed.append((start, voice, path, text))
        print(f"synth {voice} @{start}s: {res.duration:.2f}s  {text}")

    # make voice B audibly different so diarization has something to cluster
    for start, voice, path, text in list(placed):
        if voice == "B":
            shifted = WORK / f"line_{voice}_{int(start)}_shift.wav"
            pitch_shift(path, shifted, 1.18)
            for i, (s, v, p, txt) in enumerate(placed):
                if s == start and v == voice:
                    placed[i] = (s, v, shifted, txt)

    duration = 20.0
    total = int(SR * duration)
    speech = np.zeros(total, dtype=np.float32)
    for start, voice, path, text in placed:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        a = int(start * SR)
        b = min(total, a + len(mono))
        speech[a:b] += mono[: b - a]

    bed = music_bed(duration)
    mix = np.stack([speech + bed, speech + bed], axis=1)
    peak = float(np.max(np.abs(mix)))
    if peak > 0.95:
        mix *= 0.95 / peak
    audio_path = WORK / "episode_audio.wav"
    sf.write(str(audio_path), mix, SR)

    video_path = WORK / "ep_test.mkv"
    subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=0x101820:s=1280x720:r=24",
         "-i", str(audio_path), "-shortest",
         "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
         str(video_path)],
        check=True,
    )
    print(f"\nvideo: {video_path}")
    print("expected lines (source language):")
    for start, voice, path, text in placed:
        print(f"  {start:5.1f}s  {voice}  {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
