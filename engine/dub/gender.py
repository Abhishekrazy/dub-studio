"""Gender context for Hindi dialogue translation.

Hindi first-person adjectives/participles agree with the SPEAKER's gender,
while second-person forms agree with the LISTENER's gender. NLLB and unprompted
MT default to masculine. This module derives the gender metadata used by the
prompted Hy-MT3 translator.
"""
from __future__ import annotations

_MALE = {"male", "m", "man", "boy", "पुरुष", "लड़का"}
_FEMALE = {"female", "f", "woman", "girl", "स्त्री", "महिला", "लड़की"}


def normalise_gender(value) -> str:
    v = str(value or "").strip().lower()
    if v in _MALE:
        return "male"
    if v in _FEMALE:
        return "female"
    return ""


def _get(obj, key: str, default=None):
    """Read a field from either a project-dict segment or a pipeline dataclass."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def speaker_gender(spk: str, speakers: dict) -> str:
    info = speakers.get(str(spk)) or {}
    return normalise_gender(_get(info, "gender") or _get(info, "voice_type"))


def guess_listener_gender(segments: list, index: int, speakers: dict) -> str:
    """Best-effort addressee gender for a dialogue line.

    Manual ``listener_gender`` override ("male"/"female") wins. Otherwise use
    the nearest different speaker before/after this line (conversations
    alternate). If both sides exist and agree, use that; on conflict prefer
    the previous speaker, since a reply usually addresses the prior line.
    Returns "" when unknown (prompt then uses neutral wording).
    """
    seg = segments[index]
    explicit = normalise_gender(_get(seg, "listener_gender"))
    if explicit:
        return explicit
    cur = str(_get(seg, "speaker", "") or "")
    prev_g = ""
    next_g = ""
    for j in range(index - 1, -1, -1):
        other = str(_get(segments[j], "speaker", "") or "")
        if other and other != cur:
            prev_g = speaker_gender(other, speakers)
            if prev_g:
                break
    for j in range(index + 1, len(segments)):
        other = str(_get(segments[j], "speaker", "") or "")
        if other and other != cur:
            next_g = speaker_gender(other, speakers)
            if next_g:
                break
    if prev_g and next_g and prev_g == next_g:
        return prev_g
    return prev_g or next_g or ""


def translation_meta(segments: list, index: int, speakers: dict) -> dict:
    seg = segments[index]
    return {
        "text": str(_get(seg, "src_text", "") or "").strip(),
        "speaker_gender": speaker_gender(str(_get(seg, "speaker", "") or ""), speakers),
        "listener_gender": guess_listener_gender(segments, index, speakers),
        "speaker": _get(seg, "speaker", "") or "",
    }
