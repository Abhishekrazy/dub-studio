"""Dub Studio MCP server (stdio, JSON-RPC 2.0).

Lets an MCP client (Claude Desktop, Cursor, DSH, ...) drive Dub Studio: list
projects, inspect a project, run pipeline stages, re-translate, fix a line,
manage face groups and speakers.

    .venv\\Scripts\\python.exe rust-app\\engine\\mcp_server.py

Uses only the standard library; every tool is routed through the same
`engine.py --job` JSON-lines contract the desktop app uses, so behaviour and
validation are identical. Nothing is sent to the network by this server.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dub.config import DUB_ROOT, ROOT  # noqa: E402

ENGINE = HERE / "engine.py"
SERVER_VERSION = "0.3.34"
PROTOCOL = "2024-11-05"
SUPPORTED_PROTOCOLS = {PROTOCOL}


def _engine_python() -> str:
    """Use the engine's own venv when present, whatever interpreter runs MCP."""
    for rel in (Path(".venv") / "Scripts" / "python.exe",
                Path(".venv") / "bin" / "python",
                Path(".venv") / "bin" / "python3"):
        cand = ROOT / rel
        if cand.is_file():
            return str(cand)
    return sys.executable

# ---------------------------------------------------------------- schemas
PROJECT = {"type": "string", "description": "Project id (folder name under dub_output)"}
STAGE = {
    "type": "string",
    "description": "Pipeline stage",
    "enum": ["probe", "separate", "extract", "diarize", "refs", "translate",
             "emotion", "dubmix", "timing", "mux"],
}


def _schema(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or [],
            "additionalProperties": False}


TOOLS = [
    {
        "name": "list_projects",
        "description": "List all Dub Studio projects with id, display name, line count and video path.",
        "inputSchema": _schema({}),
        "annotations": {"title": "List projects", "readOnlyHint": True},
    },
    {
        "name": "get_project",
        "description": "Show a project: language, duration, settings, speakers (with face avatars) and optionally lines. Read-only.",
        "inputSchema": _schema({
            "project": PROJECT,
            "include_lines": {"type": "boolean", "default": False,
                              "description": "Include the dialogue lines (default: summary only)"},
            "line_limit": {"type": "integer", "default": 40, "minimum": 1, "maximum": 500},
            "search": {"type": "string", "description": "Only lines whose source/Hindi text contains this text"},
        }, ["project"]),
        "annotations": {"title": "Get project", "readOnlyHint": True},
    },
    {
        "name": "get_stages",
        "description": "List the pipeline stage ids and human labels.",
        "inputSchema": _schema({}),
        "annotations": {"title": "List stages", "readOnlyHint": True},
    },
    {
        "name": "list_models",
        "description": "List the AI models Dub Studio uses, with size, presence on disk and required flag.",
        "inputSchema": _schema({}),
        "annotations": {"title": "List models", "readOnlyHint": True},
    },
    {
        "name": "list_voices",
        "description": "List saved reusable voices (voice profiles).",
        "inputSchema": _schema({}),
        "annotations": {"title": "List voices", "readOnlyHint": True},
    },
    {
        "name": "get_face_groups",
        "description": "Return the face groups for a project: each group has id (G1..), face count, speaker tags and cover image path.",
        "inputSchema": _schema({"project": PROJECT}, ["project"]),
        "annotations": {"title": "Get face groups", "readOnlyHint": True},
    },
    {
        "name": "run_stage",
        "description": "Run one pipeline stage on a project (can be long: translate/dubmix/timing/mux may take many minutes). Returns the final events and any error.",
        "inputSchema": _schema({
            "project": PROJECT, "stage": STAGE,
            "settings": {"type": "object", "description": "Optional overrides passed to the stage (e.g. asr_model, source_lang)"},
        }, ["project", "stage"]),
        "annotations": {"title": "Run pipeline stage", "readOnlyHint": False, "destructiveHint": True},
    },
    {
        "name": "auto_dub",
        "description": "Smart one-click Auto-Dub for an existing project: reuses stems/lines/speakers/translations, fills missing stages, then renders with automatic emotion style, pitch matching and voice-clone check. Can take many minutes.",
        "inputSchema": _schema({
            "project": PROJECT,
            "retranslate_all": {"type": "boolean", "default": False,
                                "description": "Re-translate every line with gender-aware Hy-MT3 (overwrites existing Hindi)"},
            "stop_before_render": {"type": "boolean", "default": False,
                                   "description": "Prepare/translate only and stop for review before dubbing"},
            "settings": {"type": "object", "description": "Optional overrides, e.g. {\"voice_engine\":\"voxcpm\",\"pitch_match\":true,\"use_emotion\":true}"},
        }, ["project"]),
        "annotations": {"title": "Auto-Dub episode", "readOnlyHint": False, "destructiveHint": True},
    },
    {
        "name": "open_video",
        "description": "Create/open a project from a video file in Studio mode (probe + demux only; no transcription until run_stage).",
        "inputSchema": _schema({
            "video": {"type": "string", "description": "Absolute path to a video file"},
            "source_lang": {"type": "string", "description": "Optional: auto | ja | en | ..."},
            "hindi_style": {"type": "string", "description": "Optional: standard | everyday | hinglish"},
            "voice_engine": {"type": "string", "description": "Optional: audio8 | xtts | indicf5 | voxcpm"},
        }, ["video"]),
        "annotations": {"title": "Open video", "readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "retranslate",
        "description": "Re-translate a project (or one line) to Hindi or English. Can be slow; writes the new text into project.json.",
        "inputSchema": _schema({
            "project": PROJECT,
            "line_id": {"type": "string", "description": "Optional line id; omit for the whole project"},
            "lang": {"type": "string", "enum": ["hi", "en"], "default": "hi"},
            "lang_code": {"type": "string", "description": "Optional source language, e.g. ja, en"},
            "hindi_style": {"type": "string", "description": "standard | everyday | hinglish"},
            "settings": {"type": "object", "description": "e.g. {\"mt_model\": \"hy-mt3-1.8b\"}"},
        }, ["project"]),
        "annotations": {"title": "Re-translate", "readOnlyHint": False, "destructiveHint": True},
    },
    {
        "name": "update_line",
        "description": "Edit one dialogue line: hi_text, src_text, en_text, speaker, start/end seconds, reviewed, status. Only supplied fields change.",
        "inputSchema": _schema({
            "project": PROJECT,
            "line_id": {"type": "string"},
            "hi_text": {"type": "string"},
            "listener_gender": {"type": "string", "enum": ["", "male", "female"],
                                "description": "Who the line is spoken to (for Hindi 'you' gender); empty = auto-infer"},
            "src_text": {"type": "string"},
            "en_text": {"type": "string"},
            "speaker": {"type": "string"},
            "start": {"type": "number"},
            "end": {"type": "number"},
            "reviewed": {"type": "boolean"},
            "status": {"type": "string"},
            "redub": {"type": "boolean", "description": "After saving, regenerate this line's audio with the new translation"},
        }, ["project", "line_id"]),
        "annotations": {"title": "Update line", "readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "rediarize",
        "description": "Re-run speaker diarization on a project. Optional: force number of speakers or threshold.",
        "inputSchema": _schema({
            "project": PROJECT,
            "speakers": {"type": "integer", "minimum": 1},
            "threshold": {"type": "number", "minimum": 0.1, "maximum": 0.99},
        }, ["project"]),
        "annotations": {"title": "Re-diarize", "readOnlyHint": False, "destructiveHint": True},
    },
    {
        "name": "find_faces",
        "description": "Detect faces only inside each speaker's own lines and rebuild face groups. Long-ish (about 1 minute).",
        "inputSchema": _schema({"project": PROJECT}, ["project"]),
        "annotations": {"title": "Find speaker faces", "readOnlyHint": False, "destructiveHint": True},
    },
    {
        "name": "pick_face",
        "description": "Give a speaker the face of a face group (G1..Gn) or one of their candidate groups.",
        "inputSchema": _schema({
            "project": PROJECT, "speaker": {"type": "string"}, "group": {"type": "string"},
        }, ["project", "speaker", "group"]),
        "annotations": {"title": "Pick speaker face", "readOnlyHint": False},
    },
    {
        "name": "capture_face",
        "description": "Capture the biggest face visible at a timestamp (seconds) of the video and give it to a speaker.",
        "inputSchema": _schema({
            "project": PROJECT, "speaker": {"type": "string"},
            "time": {"type": "number", "minimum": 0, "description": "Seconds into the video"},
        }, ["project", "speaker", "time"]),
        "annotations": {"title": "Capture face at time", "readOnlyHint": False},
    },
    {
        "name": "merge_face_groups",
        "description": "Merge face group source into target (same character split across anime shots). Persists to groups.json and candidates.json.",
        "inputSchema": _schema({
            "project": PROJECT, "source": {"type": "string"}, "target": {"type": "string"},
        }, ["project", "source", "target"]),
        "annotations": {"title": "Merge face groups", "readOnlyHint": False},
    },
    {
        "name": "merge_speakers",
        "description": "Merge speaker `source` into `target` (move all its lines and drop the duplicate id).",
        "inputSchema": _schema({
            "project": PROJECT, "source": {"type": "string"}, "target": {"type": "string"},
        }, ["project", "source", "target"]),
        "annotations": {"title": "Merge speakers", "readOnlyHint": False, "destructiveHint": True},
    },
]
TOOL_NAMES = {t["name"] for t in TOOLS}


# ---------------------------------------------------------------- engine call
def run_engine(spec: dict, timeout: int = 300) -> list[dict]:
    """Run one engine job and return its JSON lines. Raises on engine error."""
    job = spec.copy()
    fd, name = tempfile.mkstemp(prefix="dub_mcp_", suffix=".json")
    os.close(fd)
    try:
        Path(name).write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        env = os.environ.copy()
        env.setdefault("HF_HOME", str(ROOT / "hf-cache"))
        env.setdefault("HF_HUB_CACHE", str(ROOT / "hf-cache" / "hub"))
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.run(
            [_engine_python(), str(ENGINE), "--job", name],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
    finally:
        try:
            os.unlink(name)
        except OSError:
            pass
    events: list[dict] = []
    for raw in proc.stdout.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            events.append(json.loads(raw))
        except json.JSONDecodeError:
            events.append({"type": "log", "msg": raw})
    errors = [e for e in events if e.get("type") == "error"]
    if proc.returncode != 0 and not errors:
        tail = (proc.stderr or "").strip().splitlines()[-8:]
        events.append({"type": "error", "msg": "\n".join(tail) or f"engine exited {proc.returncode}"})
    return events


def call_tool(name: str, args: dict) -> tuple[str, bool]:
    """Returns (text, is_error)."""
    args = args or {}
    project = str(args.get("project") or "")
    if name == "list_projects":
        events = run_engine({"op": "episodes"}, timeout=60)
        res = _last(events)
        return json.dumps(res, ensure_ascii=False), False

    if name == "get_project":
        events = run_engine({"op": "script", "project": project}, timeout=120)
        ev = _last(events)
        if ev.get("type") == "error":
            return ev.get("msg", "project error"), True
        lines = ev.pop("lines", []) or []
        ev.pop("deleted_lines", None)
        total = len(lines)
        if not args.get("include_lines"):
            ev["lines_count"] = total
            ev["lines"] = []
        else:
            search = str(args.get("search") or "").strip().lower()
            if search:
                lines = [l for l in lines if search in (str(l.get("src_text") or "") + " " + str(l.get("hi_text") or "")).lower()]
            limit = int(args.get("line_limit") or 40)
            ev["lines_count"] = total
            ev["lines_matching"] = len(lines)
            ev["lines"] = lines[:limit]
            ev["lines_truncated"] = len(lines) > limit
        return json.dumps(ev, ensure_ascii=False), False

    if name == "get_stages":
        return json.dumps(_last(run_engine({"op": "stage", "stage": "stages"}, timeout=60)), ensure_ascii=False), False

    if name == "list_models":
        return json.dumps(_last(run_engine({"op": "models"}, timeout=60)), ensure_ascii=False), False

    if name == "list_voices":
        return json.dumps(_last(run_engine({"op": "voices"}, timeout=60)), ensure_ascii=False), False

    if name == "get_face_groups":
        p = DUB_ROOT / project / "avatars" / "groups.json"
        if not p.is_file():
            return f"no face groups for {project} yet — run find_faces first", True
        data = json.loads(p.read_text(encoding="utf-8"))
        return json.dumps({"project": project, **data}, ensure_ascii=False), False

    ops = {
        "run_stage": "stage",
        "auto_dub": "auto_dub",
        "retranslate": "retranslate",
        "update_line": "update_segment",
        "rediarize": "rediarize",
        "find_faces": "faces",
        "pick_face": "pick_face",
        "capture_face": "capture_face",
        "merge_face_groups": "merge_face_groups",
        "merge_speakers": "merge_speakers",
        "open_video": "new_project",
    }
    if name in ops:
        spec = {"op": ops[name]}
        timeout = 300
        if name == "run_stage":
            spec.update(project=project, stage=args.get("stage"))
            if isinstance(args.get("settings"), dict):
                # stage reads specific fields; pass through known keys
                for k in ("asr_model", "source_lang", "prefer_subs"):
                    if k in args["settings"]:
                        spec[k] = args["settings"][k]
            timeout = 7200
        elif name == "auto_dub":
            spec["project"] = project
            for k in ("retranslate_all", "stop_before_render"):
                if k in args:
                    spec[k] = bool(args[k])
            if isinstance(args.get("settings"), dict):
                spec["settings"] = args["settings"]
            timeout = 7200
        elif name == "retranslate":
            spec["project"] = project
            for k in ("line_id", "lang", "lang_code", "hindi_style", "settings"):
                if args.get(k) not in (None, ""):
                    spec[k] = args[k]
            timeout = 3600
        elif name == "update_line":
            spec["project"] = project
            spec["line_id"] = str(args.get("line_id") or "")
            for k in ("hi_text", "src_text", "en_text", "speaker", "start", "end", "reviewed", "status", "listener_gender", "redub"):
                if k in args:
                    spec[k] = args[k]
        elif name == "rediarize":
            spec["project"] = project
            for k in ("speakers", "threshold"):
                if args.get(k) is not None:
                    spec[k] = args[k]
            timeout = 3600
        elif name == "find_faces":
            spec["project"] = project
            timeout = 1800
        elif name == "pick_face":
            spec.update(project=project, speaker=args.get("speaker"), cluster=args.get("group"))
        elif name == "capture_face":
            spec.update(project=project, speaker=args.get("speaker"), time=args.get("time"))
        elif name == "merge_face_groups":
            spec.update(project=project, source=args.get("source"), target=args.get("target"))
        elif name == "merge_speakers":
            spec.update(project=project, **{"from": args.get("source"), "into": args.get("target")})
        elif name == "open_video":
            spec["video"] = args.get("video")
            spec["studio"] = True
            for k in ("source_lang", "hindi_style", "voice_engine"):
                if args.get(k):
                    spec[k] = args[k]
            timeout = 300
        events = run_engine(spec, timeout=timeout)
        errors = [e for e in events if e.get("type") == "error"]
        if errors:
            return json.dumps({"error": errors[-1].get("msg"), "events": _tail(events)},
                              ensure_ascii=False), True
        # compact reply: final events + last few progress lines
        done = [e for e in events if e.get("type") in ("done", "project-created", "avatares", "avatars", "groups-merged", "speakers-merged", "avatar")]
        return json.dumps({"ok": True, "events": _tail(events), "final": done[-8:]}, ensure_ascii=False, default=str), False

    return f"unknown tool: {name}", True


def _last(events: list[dict]) -> dict:
    for e in reversed(events):
        if e.get("type") != "log":
            return e
    return events[-1] if events else {"type": "error", "msg": "engine produced no output"}


def _tail(events: list[dict], n: int = 8) -> list[dict]:
    # keep last progress/done events, cap the payload
    keep = [e for e in events if e.get("type") in ("stage", "line", "done", "stage-done", "auto-done", "error", "avatars", "groups-merged", "speakers-merged", "avatar", "project-created", "segment-updated")]
    return keep[-n:]


# ---------------------------------------------------------------- MCP stdio
def _send(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _error(req_id, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def main() -> int:
    # Console may be cp1252; make sure UTF-8 JSON never crashes the protocol.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            method = req.get("method")
            params = req.get("params") or {}
            if method == "initialize":
                requested = params.get("protocolVersion")
                version = requested if requested in SUPPORTED_PROTOCOLS else PROTOCOL
                _send({"jsonrpc": "2.0", "id": req_id, "result": {
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "dub-studio", "version": SERVER_VERSION},
                }})
            elif method in ("notifications/initialized", "initialized"):
                continue
            elif method == "ping":
                _send({"jsonrpc": "2.0", "id": req_id, "result": {}})
            elif method == "tools/list":
                _send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
            elif method == "tools/call":
                name = params.get("name")
                if name not in TOOL_NAMES:
                    _send({"jsonrpc": "2.0", "id": req_id, "result": {
                        "content": [{"type": "text", "text": f"unknown tool: {name}"}], "isError": True}})
                    continue
                text, is_err = call_tool(name, params.get("arguments") or {})
                _send({"jsonrpc": "2.0", "id": req_id, "result": {
                    "content": [{"type": "text", "text": text}], "isError": is_err}})
            elif method == "resources/list":
                _send({"jsonrpc": "2.0", "id": req_id, "result": {"resources": []}})
            elif method == "prompts/list":
                _send({"jsonrpc": "2.0", "id": req_id, "result": {"prompts": []}})
            elif req_id is not None:
                _send(_error(req_id, -32601, f"method not found: {method}"))
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(traceback.format_exc())
            if req_id is not None:
                _send(_error(req_id, -32603, f"{type(exc).__name__}: {exc}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
