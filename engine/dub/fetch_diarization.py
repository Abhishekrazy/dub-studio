"""Install sherpa-onnx and fetch the ungated pyannote segmentation + speaker embedding models."""
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

DEST = Path(r"J:\Audio8-TTS\models\diarization")
DEST.mkdir(parents=True, exist_ok=True)

SEG_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
           "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2")
EMB_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
           "speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx")


def fetch(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print(f"already have {dst.name} ({dst.stat().st_size/1e6:.1f} MB)")
        return dst
    print(f"downloading {url} ...", flush=True)
    with urllib.request.urlopen(url, timeout=300) as r, open(dst, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    print(f"  -> {dst.name} {dst.stat().st_size/1e6:.1f} MB")
    return dst


seg_tar = fetch(SEG_URL, DEST / "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2")
emb = fetch(EMB_URL, DEST / "wespeaker_en_voxceleb_resnet34_LM.onnx")

seg_dir = DEST / "sherpa-onnx-pyannote-segmentation-3-0"
if not (seg_dir / "model.onnx").exists():
    print("extracting segmentation model ...")
    with tarfile.open(seg_tar, "r:bz2") as tf:
        tf.extractall(DEST)
    print("  extracted")

found = list(seg_dir.rglob("*.onnx"))
print("\nsegmentation files:", [str(p) for p in found])
missing = [str(p) for p in (found[:1] + [emb]) if not p.exists()]
sys.exit(1 if missing else 0)
