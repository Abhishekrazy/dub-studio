# Dub Studio MCP server

`engine/mcp_server.py` is a standard **stdio MCP server** (JSON-RPC 2.0, protocol
2024-11-05). It lets an AI client drive Dub Studio with the same engine that the
desktop app uses — no network, no extra dependencies beyond the Python engine.

## Connect a client

Claude Desktop / Cursor / any MCP client that accepts command + args:

```json
{
  "mcpServers": {
    "dub-studio": {
      "command": "J:\\Audio8-TTS\\.venv\\Scripts\\python.exe",
      "args": ["J:\\Audio8-TTS\\rust-app\\engine\\mcp_server.py"]
    }
  }
}
```

On macOS/Linux the command is `<root>/.venv/bin/python3` and the script path is
`<root>/rust-app/engine/mcp_server.py`.

Run it by hand to check it starts:

```powershell
J:\Audio8-TTS\.venv\Scripts\python.exe J:\Audio8-TTS\rust-app\engine\mcp_server.py
```

The data root is found the same way as the engine (`AUDIO8_ROOT`, else the
folder holding `.venv` / `hf-cache`). `HF_HOME` is pinned to `<root>/hf-cache`.
Each tool call launches `<root>/.venv`'s Python against the absolute
`engine/engine.py` path with the working directory set to `<root>`, so the MCP
client may start it from any directory.

**Packaging note:** the MSI/NSIS installers currently ship only the Rust shell.
The MCP server lives with the Python engine, so it is available in source/dev
checkouts (or wherever the engine folder is deployed), not inside the tiny
installer by itself. See [AUDIT.md](AUDIT.md).

## Tools

| Tool | What it does |
|---|---|
| `list_projects` | project ids, line counts, video paths |
| `get_project` | language, duration, settings, speakers/faces; optional lines with `include_lines`, `line_limit`, `search` |
| `get_stages` | stage ids + labels |
| `list_models` | model inventory, disk presence, required flag |
| `list_voices` | saved reusable voice profiles |
| `get_face_groups` | face groups from `avatars/groups.json` (ids `G1..`, faces, speaker tags, cover) |
| `open_video` | create a project from a video (probe + demux only) |
| `run_stage` | run one pipeline stage: `probe`, `separate`, `extract`, `diarize`, `refs`, `translate`, `emotion`, `dubmix`, `timing`, `mux` |
| `auto_dub` | one-click smart Auto-Dub for an existing project: fills missing stages, then dubs with automatic emotion style, pitch matching and voice-clone check |
| `retranslate` | re-translate a project or one line (hi/en), e.g. with `"settings": {"mt_model": "hy-mt3-1.8b"}` |
| `update_line` | edit `hi_text`, `src_text`, `speaker`, `start`/`end`, `reviewed`, `status` on one line |
| `rediarize` | re-run speaker diarization (optional `speakers`, `threshold`) |
| `find_faces` | sample faces only inside each speaker's lines and rebuild face groups |
| `pick_face` | give a speaker a face group `G#` |
| `capture_face` | capture the biggest face at a timestamp for a speaker |
| `merge_face_groups` | fold face group `source` into `target` |
| `merge_speakers` | fold speaker `source` into `target` (moves all lines) |

Long tools (`run_stage`, `retranslate`, `rediarize`, `find_faces`) block until the
engine finishes and can take minutes; give your client a generous tool timeout.
Read-only tools are annotated `readOnlyHint`; mutating tools say so in their
schema. Destructive operations (delete project/segment) are intentionally not
exposed.

Example client calls:

```json
{"method":"tools/call","params":{"name":"get_project","arguments":{"project":"...","include_lines":true,"line_limit":20}}}
{"method":"tools/call","params":{"name":"retranslate","arguments":{"project":"...","line_id":"12","hindi_style":"everyday","settings":{"mt_model":"hy-mt3-1.8b"}}}}
{"method":"tools/call","params":{"name":"run_stage","arguments":{"project":"...","stage":"dubmix"}}}
```

## Implementation notes

- Each tool call runs `engine.py --job <temp.json>` in a subprocess and collects
  its JSON-lines events, so behaviour is identical to the app's own buttons.
- Errors come back as MCP `isError: true` with the engine's message.
- `tools/list`, `initialize`, `ping`, `resources/list`, `prompts/list` are
  implemented; server capability is `tools`.
