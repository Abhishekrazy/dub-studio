"""Speaker diarization backends.

Order of preference:
  sherpa   -- pyannote's segmentation-3.0 model exported to ONNX + WeSpeaker embeddings.
              Ungated, CPU, fast. Uses pyannote's actual diarization model.
  pyannote -- pyannote.audio's speaker-diarization-3.1 pipeline (needs the gated model
              terms accepted on huggingface.co and a token).
  wavlm    -- the original in-house WavLM embeddings + clustering fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODELS = Path(r"J:\Audio8-TTS\models\diarization")
SEG_MODEL = MODELS / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
EMB_MODEL = MODELS / "wespeaker_en_voxceleb_resnet34_LM.onnx"


@dataclass
class Turn:
    start: float
    end: float
    speaker: int

    @property
    def dur(self) -> float:
        return max(0.0, self.end - self.start)


class SherpaDiarizer:
    name = "sherpa"

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self._sd = None

    def available(self) -> bool:
        if not SEG_MODEL.is_file() or not EMB_MODEL.is_file():
            return False
        try:
            import sherpa_onnx  # noqa: F401
        except Exception:  # noqa: BLE001
            return False
        return True

    def _build(self, num_speakers: int | None):
        import sherpa_onnx

        cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(SEG_MODEL)
                )
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(EMB_MODEL)),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=int(num_speakers) if num_speakers else -1,
                threshold=float(self.threshold),
            ),
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        return sherpa_onnx.OfflineSpeakerDiarization(cfg)

    def diarize(self, wav_path: str | Path, num_speakers: int | None = None) -> list[Turn]:
        import soundfile as sf

        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        if sr != 16000:
            import torch
            import torchaudio

            mono = torchaudio.functional.resample(torch.from_numpy(mono), sr, 16000).numpy()
        sd = self._build(num_speakers)
        result = sd.process(mono)
        turns = [
            Turn(float(s.start), float(s.end), int(s.speaker))
            for s in result.sort_by_start_time()
        ]
        return turns


class PyannoteDiarizer:
    name = "pyannote"

    def __init__(self, token: str | None = None, model: str = "pyannote/speaker-diarization-3.1"):
        self.token = token
        self.model = model
        self._pipeline = None

    def available(self) -> bool:
        try:
            import pyannote.audio  # noqa: F401
        except Exception:  # noqa: BLE001
            return False
        return True

    def _load(self):
        if self._pipeline is not None:
            return self._pipeline
        import os

        from huggingface_hub import get_token
        from pyannote.audio import Pipeline

        tok = self.token or os.environ.get("HF_TOKEN") or get_token()
        if not tok:
            raise RuntimeError(
                "pyannote needs a Hugging Face token: set HF_TOKEN, and accept the terms at "
                "https://huggingface.co/pyannote/speaker-diarization-3.1"
            )
        # pyannote renamed this kwarg across versions (token -> use_auth_token),
        # so pass whichever one this build actually accepts.
        kwargs = {}
        try:
            import inspect

            params = inspect.signature(Pipeline.from_pretrained).parameters
            if "token" in params:
                kwargs["token"] = tok
            elif "use_auth_token" in params:
                kwargs["use_auth_token"] = tok
        except (TypeError, ValueError):
            kwargs["use_auth_token"] = tok
        # torch>=2.6 defaults torch.load to weights_only=True, which rejects the
        # official pyannote checkpoints (they pickle task metadata). These are
        # trusted, published models, so allow the legacy behaviour just here.
        import torch as _torch

        _orig_load = _torch.load

        def _trusted_load(*args, **kw):
            # lightning passes weights_only=None explicitly, which still means
            # "weights only" for torch>=2.6, so force the legacy behaviour.
            if kw.get("weights_only") is None:
                kw["weights_only"] = False
            return _orig_load(*args, **kw)

        _torch.load = _trusted_load
        try:
            self._pipeline = Pipeline.from_pretrained(self.model, **kwargs)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "Could not load pyannote/speaker-diarization-3.1. Accept the model terms at "
                "https://huggingface.co/pyannote/speaker-diarization-3.1 and "
                "https://huggingface.co/pyannote/segmentation-3.0, then retry. "
                f"({type(exc).__name__}: {exc})"
            ) from exc
        finally:
            _torch.load = _orig_load
        try:
            import torch

            if torch.cuda.is_available():
                self._pipeline.to(torch.device("cuda"))
        except Exception:  # noqa: BLE001
            pass
        return self._pipeline

    def diarize(self, wav_path: str | Path, num_speakers: int | None = None) -> list[Turn]:
        pipeline = self._load()
        kwargs = {}
        if num_speakers:
            kwargs["num_speakers"] = int(num_speakers)
        ann = pipeline(str(wav_path), **kwargs)
        if hasattr(ann, "itertracks"):
            return [
                Turn(float(seg.start), float(seg.end), hash(label) % 10_000)
                for seg, _track, label in ann.itertracks(yield_label=True)
            ]
        out: list[Turn] = []
        for turn, _track, label in ann.speaker_diarization.itertracks(yield_label=True):
            out.append(Turn(float(turn.start), float(turn.end), hash(label) % 10_000))
        return out


def get_diarizer(backend: str = "auto", threshold: float = 0.65):
    """Return an available diarizer, or (None, reason)."""
    backend = (backend or "auto").lower()
    if backend in ("auto", "sherpa"):
        d = SherpaDiarizer(threshold=threshold)
        if d.available():
            return d, "sherpa (pyannote segmentation-3.0 ONNX)"
        if backend == "sherpa":
            return None, "sherpa models missing — run dub\\fetch_diarization.py"
    if backend in ("auto", "pyannote"):
        d = PyannoteDiarizer()
        if d.available():
            return d, "pyannote.audio speaker-diarization-3.1"
        if backend == "pyannote":
            return None, "pyannote.audio is not installed (uv pip install pyannote.audio)"
    return None, "wavlm fallback (no pyannote backend available)"


def assign_speakers(segments, turns: list[Turn]) -> list[str]:
    """Assign each segment the speaker with the largest temporal overlap."""
    if not turns:
        return ["S1"] * len(segments)
    labels: list[str] = []
    last = None
    names: dict[int, str] = {}
    for seg in segments:
        best, best_overlap = None, 0.0
        for turn in turns:
            overlap = min(seg.end, turn.end) - max(seg.start, turn.start)
            if overlap > best_overlap:
                best, best_overlap = turn.speaker, overlap
        if best is None:
            # no overlap: inherit the previous speaker
            labels.append(last or "S1")
            continue
        if best not in names:
            names[best] = f"S{len(names) + 1}"
        last = names[best]
        labels.append(last)
    return labels
