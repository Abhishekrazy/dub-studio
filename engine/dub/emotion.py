"""Emotion analysis.

Audio8 TTS has no emotion conditioning input, so emotion is used indirectly:
arousal nudges speaking rate (via the timing fit) and sampling temperature.
That keeps the knob honest instead of pretending there is an emotion prompt.

The audeering model ships a custom regression head that is NOT part of
transformers (config.architectures = Wav2Vec2ForSpeechClassification), so loading
it with AutoModelForAudioClassification silently gives *random* weights. The head
is rebuilt here explicitly:
    hidden = mean_time(base(x)); h = tanh(dense(hidden)); out = out_proj(h)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class _RegressionHead:
    """Classifier head from the audeering checkpoint (dense -> tanh -> out_proj)."""

    def __new__(cls, state: dict):
        import torch

        head = torch.nn.Module()
        dense = torch.nn.Linear(1024, 1024)
        out_proj = torch.nn.Linear(1024, 3)
        with torch.no_grad():
            dense.weight.copy_(state["classifier.dense.weight"])
            dense.bias.copy_(state["classifier.dense.bias"])
            out_proj.weight.copy_(state["classifier.out_proj.weight"])
            out_proj.bias.copy_(state["classifier.out_proj.bias"])
        head.dense = dense
        head.out_proj = out_proj
        head.forward = lambda x: out_proj(torch.tanh(dense(x)))
        return head


class EmotionAnalyzer:
    """Dimension emotion model (arousal/dominance/valence) with a DSP fallback."""

    def __init__(self, model_id: str = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"):
        self.model_id = model_id
        self._model = None
        self._head = None
        self._fe = None
        self._device = None
        self._failed = False
        self.method = "unset"

    def load(self):
        if self._model is not None or self._failed:
            return self
        try:
            import torch
            from huggingface_hub import hf_hub_download
            from transformers import AutoFeatureExtractor, Wav2Vec2Model

            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"[emotion] loading {self.model_id} ...", flush=True)
            self._fe = AutoFeatureExtractor.from_pretrained(self.model_id)
            self._model = Wav2Vec2Model.from_pretrained(self.model_id).to(device).eval()
            ckpt = hf_hub_download(self.model_id, "pytorch_model.bin")
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            self._head = _RegressionHead(state).to(device).eval()
            self._device = device
        except Exception as exc:  # noqa: BLE001
            print(f"[emotion] model unavailable ({type(exc).__name__}: {exc}); using DSP estimate", flush=True)
            self._failed = True
        return self

    def analyze(self, waveform: np.ndarray, sr: int = 16000) -> dict:
        """Return {arousal, dominance, valence} ~0..1 plus the method used."""
        self.load()
        if self._model is not None:
            try:
                import torch

                inputs = self._fe(waveform, sampling_rate=sr, return_tensors="pt")
                inputs = {k: v.to(self._device) for k, v in inputs.items()}
                with torch.inference_mode():
                    hidden = self._model(**inputs).last_hidden_state.mean(dim=1)
                    vals = self._head(hidden)[0].float().cpu().numpy()
                self.method = "model"
                return {
                    "arousal": float(np.clip(vals[0], 0, 1)),
                    "dominance": float(np.clip(vals[1], 0, 1)),
                    "valence": float(np.clip(vals[2], 0, 1)),
                    "method": "model",
                }
            except Exception:  # noqa: BLE001
                pass
        result = self._dsp(waveform, sr)
        self.method = "dsp"
        return result

    @staticmethod
    def _dsp(waveform: np.ndarray, sr: int) -> dict:
        """Cheap arousal proxy: loudness dynamics + spectral centroid."""
        if waveform.size < sr // 4:
            return {"arousal": 0.5, "dominance": 0.5, "valence": 0.5, "method": "dsp"}
        frame = int(0.05 * sr)
        n = waveform.size // frame
        if n < 2:
            return {"arousal": 0.5, "dominance": 0.5, "valence": 0.5, "method": "dsp"}
        frames = waveform[: n * frame].reshape(n, frame)
        rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-9)
        loud = float(np.mean(rms))
        dyn = float(np.std(rms) / (np.mean(rms) + 1e-9))
        spec = np.abs(np.fft.rfft(frames[: min(n, 40)], axis=1))
        freqs = np.fft.rfftfreq(frame, 1 / sr)
        centroid = float(np.mean((spec * freqs).sum(1) / (spec.sum(1) + 1e-9)))
        arousal = float(
            np.clip(0.35 * min(loud * 4, 1.0) + 0.35 * min(dyn, 1.0) + 0.3 * min(centroid / 3000, 1.0), 0, 1)
        )
        return {"arousal": arousal, "dominance": arousal, "valence": 0.5, "method": "dsp"}


def rate_multiplier(arousal: float, strength: float = 0.12) -> float:
    """Map arousal to a small speed nudge: excited lines read slightly faster."""
    return float(np.clip(1.0 + strength * (arousal - 0.5) * 2.0, 1.0 - strength, 1.0 + strength))


def temperature_for(arousal: float, base: float = 0.75, strength: float = 0.15) -> float:
    return float(np.clip(base + strength * (arousal - 0.5) * 2.0, 0.55, 1.05))
