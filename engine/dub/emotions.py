"""Emotion taxonomy for the dub pipeline.

Audio8 TTS accepts no emotion token, so emotion cannot be *instructed*. What it can
do is clone prosody from a reference clip. The pipeline therefore stores, for every
character, the clips where they sounded happy/angry/afraid/etc., and clones the
emotional delivery from the matching clip for lines tagged with that emotion.

Labels are derived from a dimensional speech-emotion model (arousal/dominance/valence)
mapped onto a circumplex. That is a heuristic labelling, not a trained 16-way
classifier — treat the tags as "closest plausible emotion", not ground truth.
"""

from __future__ import annotations

import math

# the 16 requested emotions + neutral fallback
EMOTIONS = [
    "neutral", "happy", "excited", "proud", "curious", "surprised", "confused",
    "calm", "bored", "tired", "sad", "cry", "worried", "shy", "scared", "angry", "sick",
]

# per-emotion TTS nudge: (temperature delta, rate multiplier)
PARAMS = {
    "neutral":   (0.00, 1.00),
    "happy":     (0.08, 1.03),
    "excited":   (0.12, 1.06),
    "proud":     (0.06, 0.99),
    "curious":   (0.05, 1.02),
    "surprised": (0.12, 1.04),
    "confused":  (0.04, 0.97),
    "calm":      (-0.05, 0.97),
    "bored":     (-0.10, 0.94),
    "tired":     (-0.08, 0.95),
    "sad":       (-0.06, 0.95),
    "cry":       (0.02, 0.93),
    "worried":   (0.02, 1.01),
    "shy":       (-0.04, 0.96),
    "scared":    (0.10, 1.04),
    "angry":     (0.08, 1.05),
    "sick":      (-0.06, 0.94),
}


def classify(arousal: float, dominance: float, valence: float) -> str:
    """Map (arousal, dominance, valence) in 0..1 onto the emotion list.

    Circumplex logic: arousal separates active/passive, valence separates
    pleasant/unpleasant, and low dominance disambiguates fear/shyness/sadness
    from anger/pride.
    """
    a = float(max(0.0, min(1.0, arousal)))
    d = float(max(0.0, min(1.0, dominance)))
    v = float(max(0.0, min(1.0, valence)))

    high_a = a >= 0.62
    mid_a = 0.42 <= a < 0.62
    low_a = a < 0.42
    pos = v >= 0.60
    neg = v < 0.42
    low_d = d < 0.45

    if high_a and pos:
        return "excited" if a >= 0.75 else "happy"
    if high_a and neg:
        if low_d:
            return "scared"
        return "angry"
    if high_a and not pos and not neg:
        return "surprised" if d >= 0.5 else "confused"

    if mid_a and pos:
        return "proud" if v >= 0.72 else "curious"
    if mid_a and neg:
        return "worried" if d >= 0.45 else "confused"
    if mid_a:
        return "curious" if v >= 0.5 else "confused"

    # low arousal
    if pos:
        return "calm"
    if neg:
        if v < 0.25:
            return "cry"
        if low_d:
            return "sad"
        return "sad"
    if v < 0.45 and low_d:
        return "sick"
    return "tired" if a < 0.30 else "bored"


def params_for(emotion: str, base_temperature: float = 0.75) -> tuple[float, float]:
    """Return (temperature, rate_multiplier) for an emotion tag."""
    dt, rate = PARAMS.get(emotion, PARAMS["neutral"])
    return float(max(0.55, min(1.05, base_temperature + dt))), float(rate)


def describe(emotion: str) -> str:
    """Short human hint used in the UI."""
    return {
        "happy": "bright, smiling", "excited": "fast, energetic", "proud": "full, steady",
        "curious": "questioning", "surprised": "sharp intake", "confused": "hesitant",
        "calm": "soft, even", "bored": "flat, slow", "tired": "sluggish",
        "sad": "low, slow", "cry": "tearful, breaking", "worried": "tense",
        "shy": "quiet, halting", "scared": "shaky, fast", "angry": "loud, forceful",
        "sick": "weak, unwell", "neutral": "plain",
    }.get(emotion, "plain")


# English style directives for VoxCPM2 Controllable Voice Cloning. They are
# prepended inside parentheses to the target Hindi text; the reference clip
# still supplies the timbre. Neutral sends no prefix (the model's natural voice).
STYLE_PROMPTS = {
    "happy": "cheerful, smiling, happy tone, slightly faster",
    "excited": "excited, energetic, fast, bright tone",
    "proud": "confident, proud, full and steady voice",
    "curious": "curious, questioning, attentive tone",
    "surprised": "surprised, sharp, animated tone",
    "confused": "confused, hesitant, unsure tone",
    "calm": "calm, soft, gentle and relaxed voice",
    "bored": "bored, flat, slow and unimpressed tone",
    "tired": "tired, weary, slow and breathy voice",
    "sad": "sad, sorrowful, soft and slow voice",
    "cry": "crying, tearful, breaking voice",
    "worried": "worried, tense, anxious tone",
    "shy": "shy, quiet, hesitant and soft voice",
    "scared": "scared, shaky, frightened and fast voice",
    "angry": "angry, forceful, loud and intense tone",
    "sick": "sick, weak, unwell, low-energy voice",
}


def style_prompt_for(emotion: str) -> str:
    """Return an English VoxCPM2 style directive for an emotion, or ''."""
    return STYLE_PROMPTS.get((emotion or "neutral").strip().lower(), "")
