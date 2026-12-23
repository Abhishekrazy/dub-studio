"""Model inventory: what the studio needs, how big it is, and how to fetch it.

Everything lands inside the install folder (`<root>/hf-cache`), so an installer
can ship a 3 MB shell and pull the models on first run without touching
`%USERPROFILE%`.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from .config import ROOT  # the data root, not the engine folder

# label, repo id, approximate download size in GB (measured on a real install)
MODELS: list[tuple[str, str, float, bool]] = [
    # label, repo id, size in GB, required or optional engine
    ("Audio8 TTS 0.6B (voice engine)", "Edge0/Audio8-TTS-Realistic-0.6b", 2.43, True),
    ("Whisper large-v3 (speech to text)", "openai/whisper-large-v3", 5.75, True),
    ("NLLB 200 600M (translation)", "facebook/nllb-200-distilled-600M", 4.60, True),
    ("WavLM speaker embedding", "microsoft/wavlm-base-plus-sv", 0.75, True),
    ("Emotion model (wav2vec2)", "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
     1.32, True),
    ("IndicTrans2 (best Hindi translator)",
     "ai4bharat/indictrans2-en-indic-dist-200M", 1.11, False),
    ("Hy-MT3 1.8B (Tencent translator, 102 languages)",
     "tencent/Hy-MT3-1.8B", 3.58, False),
    ("Hy-MT3 7B (sharper, needs ~16 GB VRAM alone)",
     "tencent/Hy-MT3-7B", 15.2, False),
    ("Hy-MT3 30B-A3B (MoE, needs 48 GB+ VRAM)",
     "tencent/Hy-MT3-30B-A3B", 60.0, False),
    ("XTTS-v2 (alternative voice engine)", "tts-hub/XTTS-v2", 1.88, False),
    ("Vocos vocoder (used by XTTS)", "charactr/vocos-mel-24khz", 0.05, False),
    ("VoxCPM2 2B (48 kHz Hindi clone, optional)", "openbmb/VoxCPM2", 5.0, False),
    ("pyannote segmentation 3.0", "pyannote/segmentation-3.0", 0.01, False),
    ("pyannote diarization 3.1 (config)", "pyannote/speaker-diarization-3.1", 0.01, False),
]

# pytorch + the rest of the Python stack, for reference in the size panel
PYTHON_STACK_GB = round(8.7 + 8.0, 1)  # main venv + XTTS venv


def cache_dir() -> Path:
    """Where Hugging Face files go — inside the install folder when HF_HOME is set."""
    home = os.environ.get("HF_HOME")
    base = Path(home) if home else ROOT / "hf-cache"
    return base / "hub"


def _repo_cache_dir(repo_id: str) -> Path:
    """VoxCPM2 runs in its own env and keeps its cache in <root>/voxcpm-cache."""
    if repo_id == "openbmb/VoxCPM2":
        return ROOT / "voxcpm-cache" / "hub"
    return cache_dir()


def _repo_folder(repo_id: str) -> Path:
    return _repo_cache_dir(repo_id) / ("models--" + repo_id.replace("/", "--"))


# some weights are unpacked beside the app instead of the HF cache
EXTRA_DIRS: dict[str, list[Path]] = {
    "Edge0/Audio8-TTS-Realistic-0.6b": [ROOT / "models"],
}


def _installed_gb(repo_id: str) -> float:
    total = folder_size(_repo_folder(repo_id))
    for extra in EXTRA_DIRS.get(repo_id, []):
        total += folder_size(extra)
    return total


def folder_size(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for f in path.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            pass
    return total / 1e9


def status() -> list[dict]:
    """One row per model: is it on disk, how much does it really take."""
    rows = []
    for label, repo, estimate, required in MODELS:
        have = _installed_gb(repo)
        rows.append({
            "label": label,
            "repo": repo,
            "estimate_gb": estimate,
            "on_disk_gb": round(have, 2),
            "present": have > 0.05 or (estimate < 0.05 and have > 0),
            "required": required,
        })
    return rows


def totals() -> dict:
    rows = status()
    missing = [r for r in rows if not r["present"]]
    req_missing = [r for r in missing if r["required"]]
    return {
        "required_download_gb": round(sum(r["estimate_gb"] for r in rows if r["required"]), 1),
        "required_missing_gb": round(sum(r["estimate_gb"] for r in req_missing), 2),
        "required_missing": [r["label"] for r in req_missing],
        "required_ok": not req_missing,
        "download_gb": round(sum(r["estimate_gb"] for r in rows), 1),
        "missing_gb": round(sum(r["estimate_gb"] for r in missing), 1),
        "on_disk_gb": round(sum(r["on_disk_gb"] for r in rows), 1),
        "missing": [r["label"] for r in missing],
        "all_present": not missing,
        "python_stack_gb": PYTHON_STACK_GB,
        "cache": str(cache_dir()),
    }


def free_gb() -> float:
    try:
        return round(shutil.disk_usage(ROOT).free / 1e9, 1)
    except OSError:
        return 0.0


def download(progress=None, repos: list[str] | None = None) -> list[str]:
    """Fetch the missing models into the install folder. Returns what was fetched."""
    from huggingface_hub import snapshot_download

    os.environ.setdefault("HF_HOME", str(ROOT / "hf-cache"))
    rows = status()
    todo = [r for r in rows if not r["present"] and (repos is None or r["repo"] in repos)]
    done: list[str] = []
    for n, row in enumerate(todo, start=1):
        if progress:
            progress(f"[{n}/{len(todo)}] {row['label']}  (~{row['estimate_gb']:.2f} GB)")
        try:
            snapshot_download(repo_id=row["repo"], cache_dir=str(_repo_cache_dir(row["repo"])),
                              resume_download=True, max_workers=4)
        except TypeError:            # older huggingface_hub without resume_download
            snapshot_download(repo_id=row["repo"], cache_dir=str(_repo_cache_dir(row["repo"])))
        done.append(row["repo"])
        if progress:
            progress(f"    done: {row['label']}")
    return done


def summary_text() -> str:
    t = totals()
    lines = [f"models go to: {t['cache']}", ""]
    for r in status():
        mark = "ok " if r["present"] else "-- "
        lines.append(f"{mark}{r['label']:42} {r['estimate_gb']:6.2f} GB")
    lines.append("-" * 56)
    lines.append(f"{'models total':42} {t['download_gb']:6.2f} GB")
    lines.append(f"{'python stack (torch etc.)':42} {t['python_stack_gb']:6.2f} GB")
    lines.append(f"{'everything':42} "
                 f"{t['download_gb'] + t['python_stack_gb']:6.2f} GB")
    lines.append(f"free space on the install drive: {free_gb():.1f} GB")
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary_text())
