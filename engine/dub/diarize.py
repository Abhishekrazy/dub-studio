"""Speaker diarization via speaker embeddings + clustering (no gated models needed)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Speaker:
    label: str
    reference_path: str | None = None
    reference_text: str | None = None
    segments: int = 0
    total_dur: float = 0.0


class Diarizer:
    """WavLM speaker-embedding extractor (microsoft/wavlm-base-plus-sv)."""

    def __init__(self, model_id: str = "microsoft/wavlm-base-plus-sv", device: str | None = None):
        self.model_id = model_id
        self._device = device
        self._model = None
        self._fe = None

    def load(self):
        if self._model is not None:
            return self
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector

        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[diarize] loading {self.model_id} ...", flush=True)
        self._fe = AutoFeatureExtractor.from_pretrained(self.model_id)
        self._model = WavLMForXVector.from_pretrained(self.model_id).to(device).eval()
        self._device = device
        return self

    def embed(self, waveform: np.ndarray, sr: int = 16000) -> np.ndarray:
        """L2-normalised x-vector for a mono waveform at 16 kHz."""
        self.load()
        import torch
        import torch.nn.functional as F

        if waveform.size == 0:
            return np.zeros(512, dtype=np.float32)
        # keep it short enough for the model's attention budget
        max_samples = sr * 10
        if waveform.size > max_samples:
            centre = waveform.size // 2
            half = max_samples // 2
            waveform = waveform[max(0, centre - half): centre + half]
        inputs = self._fe(waveform, sampling_rate=sr, return_tensors="pt", padding=True)
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.inference_mode():
            emb = self._model(**inputs).embeddings
        emb = F.normalize(emb, p=2, dim=-1)
        return emb[0].float().cpu().numpy()


def cluster_speakers(
    embeddings: np.ndarray,
    max_speakers: int = 8,
    min_cluster_size: int = 1,
    n_speakers: int | None = None,
) -> np.ndarray:
    """Cluster speaker embeddings.

    If `n_speakers` is given the cast size is taken as known and exactly that many
    clusters are produced. Otherwise k is chosen by silhouette score, which tends to
    under-split dense casts.
    """
    n = len(embeddings)
    if n == 0:
        return np.array([], dtype=int)
    if n == 1:
        return np.array([0])

    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    if n_speakers:
        k = max(1, min(int(n_speakers), n))
        if k == 1:
            return np.zeros(n, dtype=int)
        model = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
        return model.fit_predict(embeddings)

    max_k = min(max_speakers, n - 1)
    best_labels, best_score = np.zeros(n, dtype=int), -1.0
    for k in range(2, max_k + 1):
        model = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
        labels = model.fit_predict(embeddings)
        if len(set(labels)) < 2:
            continue
        try:
            score = silhouette_score(embeddings, labels, metric="cosine")
        except ValueError:
            continue
        if score > best_score:
            best_labels, best_score = labels, score
    if best_score < 0.05:  # not enough structure to justify splitting
        return np.zeros(n, dtype=int)

    # enforce minimum cluster size by folding tiny clusters into the nearest big one
    if min_cluster_size > 1:
        counts = np.bincount(best_labels)
        for label, count in enumerate(counts):
            if count >= min_cluster_size:
                continue
            idx = np.where(best_labels == label)[0]
            others = [l for l in np.argsort(-counts) if l != label and counts[l] >= min_cluster_size]
            if not others:
                continue
            target = others[0]
            target_centre = embeddings[best_labels == target].mean(axis=0)
            for i in idx:
                sims = {o: float(embeddings[i] @ embeddings[best_labels == o].mean(axis=0)) for o in others}
                best_labels[i] = max(sims, key=sims.get) if sims else target
    return best_labels


def relabel_by_first_appearance(labels: np.ndarray) -> list[str]:
    """Turn arbitrary cluster ids into S1, S2, ... ordered by first appearance."""
    mapping: dict[int, str] = {}
    out: list[str] = []
    for raw in labels:
        key = int(raw)
        if key not in mapping:
            mapping[key] = f"S{len(mapping) + 1}"
        out.append(mapping[key])
    return out
