"""Fetch subtitles for an episode when the file has none.

Order: OpenSubtitles REST (needs a free API key) -> Podnapisi (keyless).
Both are best-effort: any failure just returns None and the pipeline falls
back to Whisper ASR.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

UA = "Audio8DubStudio/1.0 (local)"
TIMEOUT = 12

# filled in by the last attempt so the caller can show a useful reason
LAST_ERROR = ""

# ISO-639-1 -> the codes these services use
LANG_CODES = {
    "ja": ("ja", "jpn"), "en": ("en", "eng"), "zh": ("zh", "chi"),
    "ko": ("ko", "kor"), "es": ("es", "spa"), "fr": ("fr", "fre"),
    "de": ("de", "ger"), "it": ("it", "ita"), "pt": ("pt", "por"),
    "ru": ("ru", "rus"), "ar": ("ar", "ara"), "hi": ("hi", "hin"),
}

_EPISODE_RE = re.compile(r"[Ss](\d{1,2})[ ._-]*[Ee](\d{1,3})")
_SEASON_RE = re.compile(r"[Ss]eason[ ._-]?(\d{1,2})", re.I)


def parse_name(path: Path) -> dict:
    """Guess title / season / episode from a release filename."""
    stem = path.stem
    season = episode = None
    m = _EPISODE_RE.search(stem)
    if m:
        season, episode = int(m.group(1)), int(m.group(2))
    else:
        m = _SEASON_RE.search(stem)
        if m:
            season = int(m.group(1))
        e = re.search(r"\b(?:ep|e)[ ._-]?(\d{1,3})\b", stem, re.I)
        if e:
            episode = int(e.group(1))
    title = re.split(r"[Ss]\d{1,2}[ ._-]?[Ee]\d{1,3}|\b(?:1080p|720p|480p|2160p|BluRay|WEB-?DL|"
                     r"x265|x264|HEVC|AAC|Dual|Audio)\b", stem, maxsplit=1)[0]
    title = re.sub(r"[._]+", " ", title).strip(" -")
    return {"title": title or stem, "season": season, "episode": episode}


def _get(url: str, headers: dict | None = None, data: bytes | None = None):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})}, data=data)
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return resp.read()


def _save(payload: bytes, dest: Path) -> Path | None:
    """Save .srt/.ass, unpacking a zip when needed."""
    global LAST_ERROR
    if payload[:2] == b"PK":
        tmp = dest.with_suffix(".zip")
        tmp.write_bytes(payload)
        try:
            with zipfile.ZipFile(tmp) as zf:
                names = [n for n in zf.namelist()
                         if n.lower().endswith((".srt", ".ass", ".ssa"))]
                if not names:
                    return None
                inner = zf.read(names[0])
        finally:
            tmp.unlink(missing_ok=True)
        payload = inner
    text = payload.decode("utf-8", errors="replace")
    if "-->" not in text and "[Events]" not in text:
        low = text[:400].lower()
        if "court-orders" in low or "<iframe" in low or "<meta name=" in low:
            LAST_ERROR = ("download blocked by the ISP (returned a web page instead of a "
                          "subtitle) — use a VPN, or pick the .srt file manually")
        else:
            LAST_ERROR = "the provider returned something that is not a subtitle file"
        return None
    dest.write_bytes(payload)
    LAST_ERROR = ""
    return dest


def _opensubtitles(video: Path, lang: str, dest: Path) -> Path | None:
    key = os.environ.get("OPENSUBTITLES_API_KEY", "").strip()
    if not key:
        key_file = Path(r"J:\Audio8-TTS\.opensubtitles_key")
        if key_file.is_file():
            key = key_file.read_text(encoding="utf-8").strip()
    if not key:
        return None
    info = parse_name(video)
    codes = LANG_CODES.get(lang, (lang,))
    params = {"query": info["title"], "languages": ",".join(codes)}
    if info.get("season"):
        params["season_number"] = info["season"]
    if info.get("episode"):
        params["episode_number"] = info["episode"]
    global LAST_ERROR
    url = "https://api.opensubtitles.com/api/v1/subtitles?" + urllib.parse.urlencode(params)
    headers = {"Api-Key": key, "Accept": "application/json"}
    try:
        data = json.loads(_get(url, headers))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            LAST_ERROR = "OpenSubtitles rejected the API key (check it in Advanced options)"
        elif exc.code == 406:
            LAST_ERROR = ("OpenSubtitles rate limit / daily quota reached — try again later "
                          "or pick the .srt file manually")
        elif exc.code == 429:
            LAST_ERROR = "OpenSubtitles: too many requests"
        else:
            LAST_ERROR = f"OpenSubtitles API error {exc.code}"
        return None
    results = data.get("data") or []
    if not results:
        return None
    files = (results[0].get("attributes") or {}).get("files") or []
    if not files:
        return None
    body = json.dumps({"file_id": files[0].get("file_id")}).encode()
    dl = json.loads(_get("https://api.opensubtitles.com/api/v1/download", headers, body))
    link = dl.get("link")
    if not link:
        return None
    return _save(_get(link), dest)


def _podnapisi(video: Path, lang: str, dest: Path) -> Path | None:
    info = parse_name(video)
    query = info["title"]
    if info.get("season") and info.get("episode"):
        query += f" S{info['season']:02d}E{info['episode']:02d}"
    codes = LANG_CODES.get(lang, (lang,))
    for code in codes:
        url = ("https://www.podnapisi.net/subtitles/search/old?"
               + urllib.parse.urlencode({"sK": query, "sJ": code, "sXML": "1"}))
        try:
            xml = _get(url).decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            continue
        pids = re.findall(r"<pid>(\d+)</pid>", xml)
        if not pids:
            continue
        for pid in pids[:2]:
            try:
                payload = _get(f"https://www.podnapisi.net/subtitles/{pid}/download")
            except Exception:  # noqa: BLE001
                continue
            saved = _save(payload, dest)
            if saved:
                return saved
    return None


def fetch(video: str | Path, lang: str | None, work_dir: str | Path) -> Path | None:
    """Try to download subtitles for `video` in `lang` (default: ja)."""
    global LAST_ERROR
    video = Path(video)
    if not video.is_file():
        return None
    lang = (lang or "ja").lower()[:2]
    # anime rarely has Japanese subs online, so fall back to English / any of these
    wanted: list[str] = []
    for code in (lang, "en", "ja"):
        if code and code not in wanted:
            wanted.append(code)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    dest = work / "downloaded_subtitles.srt"
    for provider in (_opensubtitles, _podnapisi):
        for code in wanted:
            try:
                got = provider(video, code, dest)
            except urllib.error.HTTPError as exc:
                if exc.code == 406:
                    LAST_ERROR = ("OpenSubtitles rate limit / daily quota reached "
                                  "(406) — try later or pick the .srt manually")
                elif exc.code in (401, 403):
                    LAST_ERROR = "OpenSubtitles rejected the API key"
                else:
                    LAST_ERROR = f"OpenSubtitles HTTP {exc.code}"
                got = None
            except Exception:  # noqa: BLE001
                got = None
            if got and got.is_file() and got.stat().st_size > 64:
                return got
    if not LAST_ERROR:
        LAST_ERROR = f"no {lang} subtitles found online"
    return None
