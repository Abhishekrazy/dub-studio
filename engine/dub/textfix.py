"""Text clean-up: remove words that got transcribed twice.

Whisper splits long speech into regions with small overlaps, so a word at the seam
can appear at the end of one line and the start of the next. Translating both makes
the Hindi say it twice. There are also occasional repetition loops ("MOVE MOVE").
"""

from __future__ import annotations

import re


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def trim_boundary_overlap(prev: str, nxt: str, min_chars: int = 4, max_chars: int = 40) -> str:
    """Remove the duplicated head of `nxt` that already ended `prev`."""
    a, b = _norm(prev), _norm(nxt)
    limit = min(len(a), len(b), max_chars)
    for k in range(limit, min_chars - 1, -1):
        if a[-k:] == b[:k]:
            rest = b[k:].lstrip(" ,.;:!?、。")
            # keep it only if something meaningful survives
            if len(re.findall(r"\w", rest)) >= 2:
                return rest
            return ""
    return b


def collapse_repeats(text: str, min_unit: int = 4, max_unit: int = 60) -> str:
    """Collapse an immediately repeated phrase ('ABCABC' / 'word word word') to one copy."""
    t = _norm(text)
    for _ in range(3):
        changed = False
        for size in range(min_unit, min(len(t) // 2, max_unit) + 1):
            for i in range(0, len(t) - 2 * size + 1):
                unit = t[i:i + size]
                j = i + size
                reps = 1
                while t[j:j + size] == unit:
                    reps += 1
                    j += size
                if reps >= 2 and len(unit.strip()) >= min_unit:
                    t = t[:i] + unit + t[j:]
                    changed = True
                    break
            if changed:
                break
        if not changed:
            break
    # final pass: "A B A B" -> "A B" (space-separated halves)
    words = t.split()
    if len(words) >= 2 and len(words) % 2 == 0:
        half = len(words) // 2
        if words[:half] == words[half:]:
            t = " ".join(words[:half])
    return _norm(t)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def clean_lines(texts: list[str], log=None) -> list[str]:
    """Deduplicate a transcript, preserving list length (dropped lines become "").

    Keeping the length means the caller's timings stay aligned with their text.
    """
    out: list[str] = []
    fixed_loops = trimmed = dropped = 0
    for raw in texts:
        text = _norm(raw)
        if not text:
            out.append("")
            continue
        collapsed = collapse_repeats(text)
        if collapsed != text:
            fixed_loops += 1
            text = collapsed
        if out and out[-1]:
            trimmed_text = trim_boundary_overlap(out[-1], text)
            if trimmed_text != text:
                trimmed += 1
                text = trimmed_text
            if not text:
                dropped += 1
                out.append("")
                continue
            a, b = _tokens(out[-1]), _tokens(text)
            if a and b and len(a & b) / len(a | b) > 0.85:
                dropped += 1
                if len(text) > len(out[-1]):
                    out[-1] = text
                out.append("")
                continue
        out.append(text)
    if log:
        log(f"text clean-up: {fixed_loops} repetition loops collapsed, "
            f"{trimmed} boundary overlaps trimmed, {dropped} duplicate lines dropped")
    return out
