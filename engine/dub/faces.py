"""Find each voice's face: speaker avatars from the video.

Detection is SCRFD (from fal/AuraFace-v1), with the classic anime LBP cascade as
a fallback for stylised shots. Identity comes from AuraFace's ArcFace
(`glintr100.onnx`): 512-d embeddings that we cluster per episode, then match to
the audio speaker clusters by co-occurrence.

The point is not "who is this actor" (it is an anime), it is "which consistent
face keeps talking when speaker S3 talks", so the editor can see who S3 is.
"""

from __future__ import annotations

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
