"""Find each voice's face: speaker avatars from the video.

Detection is SCRFD (from fal/AuraFace-v1), with the classic anime LBP cascade as
a fallback for stylised shots. Identity comes from AuraFace's ArcFace
(`glintr100.onnx`): 512-d embeddings that we cluster per episode, then match to
the audio speaker clusters by co-occurrence.

The point is not "who is this actor" (it is an anime), it is "which consistent
face keeps talking when speaker S3 talks", so the editor can see who S3 is.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np

from .config import ROOT

FACE_DIR = ROOT / "models" / "faces"
SCRFD = FACE_DIR / "scrfd_10g_bnkps.onnx"
ARCFACE = FACE_DIR / "glintr100.onnx"
ANIME_CASCADE = ROOT / "models" / "lbpcascade_animeface.xml"

# ArcFace's 112x112 template
_ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32
)


def _ffmpeg() -> str:
    from .config import ffmpeg_exe

    return ffmpeg_exe()


def frame_at(video: str | Path, seconds: float, width: int = 640) -> np.ndarray | None:
    """One BGR frame at `seconds`, decoded by ffmpeg (no OpenCV video backend)."""
    cmd = [
        _ffmpeg(), "-hide_banner", "-loglevel", "error",
        "-ss", f"{max(0.0, float(seconds)):.3f}", "-i", str(video),
        "-frames:v", "1", "-vf", f"scale={width}:-2",
        "-f", "image2pipe", "-vcodec", "png", "-",
    ]
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=30).stdout
    except Exception:  # noqa: BLE001
        return None
    if not raw:
        return None
    import cv2

    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


# --------------------------------------------------------------------- SCRFD
class Scrfd:
    """SCRFD-10G detector, decoded by hand (anchors 8/16/32, 2 per cell)."""

    def __init__(self, model: Path = SCRFD, size: int = 640, conf: float = 0.45):
        import onnxruntime as ort

        self.size, self.conf = size, conf
        self.session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.strides = [8, 16, 32]
        self.anchors = 2

    def _forward(self, img: np.ndarray):
        import cv2

        h, w = img.shape[:2]
        square = cv2.resize(img, (self.size, self.size))
        blob = square.astype(np.float32)
        blob = (blob - 127.5) / 128.0
        blob = blob.transpose(2, 0, 1)[None]
        outs = self.session.run(None, {self.input_name: blob})
        return outs, (w / self.size, h / self.size)

    def detect(self, img: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Returns [(bbox(4), kps(5,2), score), ...] in image coordinates."""
        outs, (sx, sy) = self._forward(img)
        dets: list[tuple[np.ndarray, np.ndarray, float]] = []
        # SCRFD emits [scores x3, bboxes x3, landmarks x3], one per stride
        for i, stride in enumerate(self.strides):
            sc = outs[i][:, 0]
            bb = outs[3 + i] * stride
            kp = outs[6 + i] * stride
            f = self.size // stride
            if sc.size != f * f * self.anchors:
                continue
            cols, rows = np.meshgrid(np.arange(f), np.arange(f))
            centers = np.stack([cols, rows], axis=-1).astype(np.float32).reshape(-1, 2) * stride
            centers = np.repeat(centers, self.anchors, axis=0)
            keep = sc >= self.conf
            if not keep.any():
                continue
            c, b, k = centers[keep], bb[keep], kp[keep]
            x1, y1 = (c[:, 0] - b[:, 0]) * sx, (c[:, 1] - b[:, 1]) * sy
            x2, y2 = (c[:, 0] + b[:, 2]) * sx, (c[:, 1] + b[:, 3]) * sy
            for j in range(c.shape[0]):
                pts = k[j].reshape(5, 2) + c[j]
                pts[:, 0] *= sx
                pts[:, 1] *= sy
                dets.append((np.array([x1[j], y1[j], x2[j], y2[j]]), pts, float(sc[keep][j])))
        return _nms(dets)


def _nms(dets, iou_thr: float = 0.4):
    boxes = np.array([d[0] for d in dets], dtype=np.float32)
    order = np.argsort([-d[2] for d in dets])
    keep = []
    while order.size:
        i = order[0]
        keep.append(dets[i])
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_o = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (
            boxes[order[1:], 3] - boxes[order[1:], 1])
        iou = inter / np.maximum(1e-6, area_i + area_o - inter)
        order = order[1:][iou <= iou_thr]
    return keep


# -------------------------------------------------------------------- anime
def detect_anime(img: np.ndarray, scale: float = 1.06) -> list[tuple[np.ndarray, None, float]]:
    """LBP anime-face cascade: no landmarks, just boxes (works on flat shading)."""
    import cv2

    if not ANIME_CASCADE.is_file():
        return []
    cas = cv2.CascadeClassifier(str(ANIME_CASCADE))
    if cas.empty():
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)          # the cascade was trained on equalised LBP
    faces = cas.detectMultiScale(gray, scaleFactor=scale, minNeighbors=4, minSize=(40, 40))
    return [(np.array([x, y, x + w, y + h], dtype=np.float32), None, 1.0) for x, y, w, h in faces]


# ------------------------------------------------------------------- ArcFace
class ArcFace:
    def __init__(self, model: Path = ARCFACE):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, img: np.ndarray, kps: np.ndarray | None) -> np.ndarray | None:
        import cv2

        if kps is None or len(kps) != 5:
            return None
        mat, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), _ARCFACE_DST,
                                             method=cv2.LMEDS)
        if mat is None:
            return None
        aligned = cv2.warpAffine(img, mat, (112, 112), borderValue=0.0)
        blob = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = (blob - 127.5) / 127.5
        blob = blob.transpose(2, 0, 1)[None]
        out = self.session.run(None, {self.input_name: blob})[0].reshape(-1)
        norm = np.linalg.norm(out)
        return out / norm if norm > 0 else None


def embed_box(arc: ArcFace, img: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """Fallback alignment for detectors without landmarks: square crop."""
    import cv2

    x1, y1, x2, y2 = [int(v) for v in box]
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    side = max(w, h)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    crop = img[y1:y1 + side, x1:x1 + side]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, (112, 112))
    blob = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
    blob = (blob - 127.5) / 127.5
    out = arc.session.run(None, {arc.input_name: blob.transpose(2, 0, 1)[None]})[0].reshape(-1)
    norm = np.linalg.norm(out)
    return out / norm if norm > 0 else None


# ------------------------------------------------------- speaker -> face
def _crop_face(img: np.ndarray, box: np.ndarray, pad: float = 0.35) -> np.ndarray | None:
    x1, y1, x2, y2 = [int(v) for v in box]
    side = int(max(1, max(x2 - x1, y2 - y1)))
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    p = int(side * pad)
    x1, y1 = max(0, cx - side // 2 - p), max(0, cy - side // 2 - p)
    crop = img[y1:y1 + side + 2 * p, x1:x1 + side + 2 * p]
    return crop if crop.size else None


def speaker_avatars(
    video: str | Path,
    segments: list,
    speaker_keys: list[str],
    out_dir: Path,
    log=print,
    per_speaker: int = 16,
    frames_per_line: int = 5,
    min_face: float = 0.0,
) -> dict[str, dict]:
    """Give each speaker a face, sampling only the lines that speaker owns.

    Because diarization already told us where the speech is, we decode a frame
    or two per line instead of scanning the whole episode: ~2 frames x 8 lines
    per speaker instead of thousands.

    Returns {speaker: {"avatar": path, "faces": n, "confidence": 0..1}}.
    """
    import cv2

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # a re-detect must not leave a stale face behind for a speaker it can't match
    for old in out_dir.glob("S*.jpg"):
        old.unlink(missing_ok=True)

    by_speaker: dict[str, list] = {}
    for seg in segments:
        key = getattr(seg, "speaker", "") or ""
        if key and key in speaker_keys:
            by_speaker.setdefault(key, []).append(seg)
    if not by_speaker:
        return {}

    arc = ArcFace()
    faces: list[dict] = []
    for speaker, segs in by_speaker.items():
        # longest lines first: most likely to be a clear close-up
        picks = sorted(segs, key=lambda s: -(s.end - s.start))[:per_speaker]
        for seg in picks:
            span = max(0.05, seg.end - seg.start)
            offsets = [(i + 1) / (frames_per_line + 1) for i in range(frames_per_line)]
            for frac in offsets:
                t = seg.start + span * frac
                img = frame_at(video, t)
                if img is None:
                    continue
                found = detect_anime(img) or Scrfd().detect(img)
                for box, kps, score in found:
                    x1, y1, x2, y2 = box
                    if (x2 - x1) < 28 or (y2 - y1) < 28:
                        continue          # too small to be recognisable
                    crop = _crop_face(img, box)
                    if crop is None:
                        continue
                    emb = arc.embed(img, kps) if kps is not None else None
                    if emb is None:
                        emb = embed_box(arc, img, box)
                    if emb is None:
                        continue
                    faces.append({
                        "speaker": speaker, "t": round(float(t), 2),
                        "emb": emb, "crop": crop, "area": float((x2 - x1) * (y2 - y1)),
                        "score": float(score),
                    })
        log(f"faces: {speaker} {len(faces)} so far")

    if not faces:
        return {}

    from sklearn.cluster import AgglomerativeClustering

    emb = np.stack([f["emb"] for f in faces])
    group_threshold = float(os.environ.get("AUDIO8_FACE_GROUP_THRESHOLD", "0.6"))
    raw_labels = AgglomerativeClustering(
        n_clusters=None, distance_threshold=group_threshold, metric="cosine", linkage="average"
    ).fit_predict(emb)
    # stable, human-readable group ids (G1 = the group seen most often)
    raw_counts = np.bincount(raw_labels)
    raw_order = sorted(range(len(raw_counts)), key=lambda l: -int(raw_counts[l]))
    gid_for = {int(raw): f"G{i + 1}" for i, raw in enumerate(raw_order)}
    group_ids = [gid_for[int(l)] for l in raw_labels]

    # Save every group: cover, contact sheet, members and which speakers
    # showed it. If two speaker ids land in one group they look like the same
    # character — that is the signal the editor needs before merging.
    groups_dir = out_dir / "groups"
    if groups_dir.exists():
        import shutil

        shutil.rmtree(groups_dir)
    groups_dir.mkdir(parents=True, exist_ok=True)
    group_list: list[dict] = []
    for raw in raw_order:
        gid = gid_for[int(raw)]
        idxs = [i for i in range(len(faces)) if int(raw_labels[i]) == raw]
        by = {}
        for i in idxs:
            by[faces[i]["speaker"]] = by.get(faces[i]["speaker"], 0) + 1
        speakers = sorted(by.items(), key=lambda kv: -kv[1])
        cover_idx = max(idxs, key=lambda i: faces[i]["area"])
        cover_path = groups_dir / f"{gid}.jpg"
        cv2.imwrite(str(cover_path), cv2.resize(faces[cover_idx]["crop"], (160, 160)))
        members = sorted(idxs, key=lambda i: -faces[i]["area"])
        gdir = groups_dir / gid
        gdir.mkdir(exist_ok=True)
        thumbs = []
        for n, i in enumerate(members[:18]):
            th = cv2.resize(faces[i]["crop"], (112, 112))
            cv2.imwrite(str(gdir / f"{n:02d}_t{int(faces[i]['t'])}.jpg"), th)
            thumbs.append(th)
        if thumbs:
            cols = 6
            rows = (len(thumbs) + cols - 1) // cols
            sheet = np.full((rows * 118, cols * 118, 3), 20, np.uint8)
            for n, th in enumerate(thumbs):
                r, c = divmod(n, cols)
                sheet[r * 118 + 3:r * 118 + 115, c * 118 + 3:c * 118 + 115] = th
            cv2.imwrite(str(groups_dir / f"{gid}_sheet.png"), sheet)
        group_list.append({
            "id": gid,
            "faces": len(idxs),
            "speakers": [k for k, _ in speakers],
            "speaker_counts": {k: n for k, n in speakers},
            "cover": str(cover_path),
            "sheet": str(groups_dir / f"{gid}_sheet.png"),
            "first": min(faces[i]["t"] for i in idxs),
            "last": max(faces[i]["t"] for i in idxs),
            "at": faces[cover_idx]["t"],
        })

    import json as _json

    (out_dir / "groups.json").write_text(
        _json.dumps({"threshold": group_threshold, "groups": group_list}, indent=1, ensure_ascii=False),
        encoding="utf-8",
    )

    # Per speaker: the face group that appears in that speaker's own lines.
    # Every candidate is saved as well — anime faces drift between shots, so the
    # editor can pick the right one by eye instead of trusting the top guess.
    results: dict[str, dict] = {}
    cand_dir = out_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    for old in cand_dir.glob("*.jpg"):
        old.unlink(missing_ok=True)
    total_by_group = {g["id"]: g["faces"] for g in group_list}
    candidates: dict[str, list[dict]] = {}
    for speaker in by_speaker:
        mine = [i for i, f in enumerate(faces) if f["speaker"] == speaker]
        if not mine:
            continue
        counts: dict[str, list[int]] = {}
        for i in mine:
            counts.setdefault(group_ids[i], []).append(i)
        ranked = sorted(counts.items(), key=lambda kv: -len(kv[1]))
        options = []
        for label, idxs in ranked:
            best = max(idxs, key=lambda i: faces[i]["area"])
            path = cand_dir / f"{speaker}_{label}.jpg"
            cv2.imwrite(str(path), cv2.resize(faces[best]["crop"], (160, 160)))
            options.append({
                "cluster": label,
                "group": label,
                "faces": len(idxs),
                "group_faces": total_by_group.get(label, len(idxs)),
                "share": round(len(idxs) / len(mine), 2),
                "avatar": str(path),
                "at": faces[best]["t"],
            })
        candidates[speaker] = options[:6]
        label, idxs = ranked[0]
        share = len(idxs) / len(mine)
        # too little evidence: leave it blank rather than show a wrong face
        if len(idxs) < 2 or share < 0.30:
            continue
        best = max(idxs, key=lambda i: faces[i]["area"])
        avatar = out_dir / f"{speaker}.jpg"
        cv2.imwrite(str(avatar), cv2.resize(faces[best]["crop"], (160, 160)))
        results[speaker] = {
            "avatar": str(avatar),
            "faces": len(idxs),
            "share": round(share, 2),
            "cluster": label,
            "group": label,
            "confidence": round(share, 2),
            "at": faces[best]["t"],
        }

    (out_dir / "candidates.json").write_text(_json.dumps(candidates, indent=1),
                                             encoding="utf-8")
    return results


def face_at(video: str | Path, seconds: float, out_path: Path) -> str | None:
    """Capture the biggest face in one frame (manual 'use this face' button)."""
    import cv2

    img = frame_at(video, seconds)
    if img is None:
        return None
    found = detect_anime(img) or Scrfd().detect(img)
    if not found:
        return None
    box, _kps, _score = max(found, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))
    crop = _crop_face(img, box)
    if crop is None:
        return None
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.resize(crop, (160, 160)))
    return str(out_path)
