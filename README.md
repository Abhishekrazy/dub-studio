# Dub Studio

A native Windows dubbing workbench that turns a Japanese (or English) episode into a **Hindi dub**
with cloned voices, synced timings and the original background music intact.

The window is pure Rust (`eframe` + `egui`, no WebView2, no Electron). The heavy lifting — Whisper,
speaker diarization, translation, voice cloning — runs in a local Python engine that talks to the UI
over JSON lines.

```
rust-app/                 <- this repo
├── src/                  Rust UI, playback, job control
│   ├── app.rs            screens: Batch, Studio, Settings, Logs
│   ├── engine.rs         spawns engine.py, streams its JSON events
│   ├── media.rs          ffmpeg wrapper + rodio playback
│   ├── theme.rs          light/dark design tokens
│   └── translit.rs       English -> Devanagari typing for the Hindi field
├── engine/               Python engine (the actual dubbing pipeline)
│   ├── engine.py         JSON-lines entry point (--job job.json)
│   ├── dub/              pipeline: demux, ASR, diarization, translate, TTS, fit, mix
│   ├── app.py            optional Gradio web UI for plain text-to-speech
│   └── requirements.txt
├── installer/            WiX (MSI) and NSIS (setup.exe) definitions
├── scripts/              build-windows.ps1 / build-unix.sh
└── docs/PIPELINE.md      stage-by-stage pipeline reference
```

## How it works

| # | Stage | What runs |
|---|---|---|
| 1 | Demux | ffmpeg — audio out, video untouched |
| 2 | Voice/music split | Demucs |
| 3 | Speech → text | sidecar subtitles if present, else Whisper large-v3 |
| 4 | Who speaks when | WavLM speaker embeddings + clustering |
| 5 | Reference clip per character | re-transcribed best clip |
| 6 | Translate → Hindi | **Hy-MT3**, NLLB-200, or IndicTrans2 (see [docs/PIPELINE.md](docs/PIPELINE.md#translators)) |
| 7 | Hindi speech | **VoxCPM2 2B** (default when installed, 48 kHz), XTTS-v2 (fallback), or Audio8-TTS 0.6B — zero-shot cloning + automatic emotion style, pitch matching and voice-clone check. Models are released from VRAM after the render |
| — | **Auto-Dub** | Top-bar **Auto-Dub** opens options: **Auto-Dub Now** or **Translate & Review First**; gender-aware Hy-MT3 translation, emotion style, pitch matching, voice-clone check; edit any line in Stage 4 and **Save & Re-dub** |
| 8 | Fit + mix | pitch-preserving time stretch, then mix over the Demucs bed |
| 9 | Mux | ffmpeg — new audio track over the untouched video |

## Requirements

- **Windows 10/11** x64 (the build scripts target Windows; the Rust side also compiles on
  macOS/Linux, the engine is untested there)
- **Rust** 1.85+ (`rustup`), MSVC build tools
- **Python 3.11/3.12** with the engine dependencies: `pip install -r engine/requirements.txt`
  (≈8 GB, mostly PyTorch)
- **ffmpeg** on `PATH` or in `<root>/ffmpeg/bin`
- A CUDA GPU with ~8 GB VRAM is the comfortable minimum; CPU works but is very slow
- ~20 GB disk for models (downloaded into `<root>/hf-cache` on first use)

## Build

```powershell
cd rust-app
cargo test
.\scripts\build-windows.ps1
```

Outputs:

- `target\release\audio8-dub-app.exe` — portable binary
- `target\release\bundle\msi\Dub Studio_<ver>_x64_en-US.msi` — Windows Installer
- `target\release\bundle\nsis\Dub Studio_<ver>_x64-setup.exe` — smaller per-user setup

Bump `version` in `Cargo.toml` before a release so the installers get fresh names.

The MSI/NSIS scripts need WiX 3.14 and NSIS; the paths in `scripts/build-windows.ps1` point at the
copies shipped with the Tauri CLI (`%LOCALAPPDATA%\tauri\WixTools314`, `%LOCALAPPDATA%\tauri\NSIS`).

### Code signing (self-signed, v0.3.36)

`build-windows.ps1` signs `audio8-dub-app.exe`, the MSI and the NSIS setup EXE with SHA-256 using a
local self-signed certificate (`CN=Dub Studio (Self-Signed), O=Dub Studio`) with a non-exportable
private key. The first build creates the certificate in `Cert:\CurrentUser\My` and exports only its public part to
`certs\DubStudio-SelfSigned.cer`; private keys stay in the certificate store. Pass `-NoSign` to build
unsigned, or install the Windows SDK (`signtool.exe`) to sign.

To make Windows treat the publisher as verified on this PC, run once:

```powershell
.\scripts\trust-self-signed.ps1
```

This adds the public certificate to the current user's `Root` and `TrustedPublisher` stores. A
self-signed certificate does not replace a publicly trusted OV/EV certificate: PCs that have not
trusted this certificate, and Windows SmartScreen reputation checks, can still warn about
downloads. See [docs/SIGNING.md](docs/SIGNING.md) for details and removal instructions.

## Running from source

The app looks for the data root (`.venv`, `hf-cache`, `ffmpeg`, `dub_output`, `Dubbed`) by walking up
from the executable; override it with `AUDIO8_ROOT`.

```powershell
# 1. python env next to the repo
python -m venv ..\.venv
..\.venv\Scripts\pip install -r engine\requirements.txt

# 2. the app
cargo run --release

# or the engine on its own
..\.venv\Scripts\python.exe engine\engine.py --job job.json
```

`engine.py` speaks JSON lines on stdout: `{"type": "stage" | "line" | "done" | "error" | "warning", ...}`.
Non-fatal `warning` events (such as Hy-MT3 falling back to NLLB) appear in the
full-width banner below the step bar, with **Copy error** and **Dismiss** buttons.

## MCP server

`engine/mcp_server.py` exposes Dub Studio to any MCP client (Claude Desktop,
Cursor, DSH) over stdio — inspect projects, run stages, re-translate, edit lines,
manage face groups and speakers. No extra packages needed.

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

See [docs/MCP.md](docs/MCP.md) for the 17 tools and examples. **Packaging note:** the
MSI/NSIS installers currently ship only the Rust shell and need an existing engine
folder/Python venv at the data root. The MCP server is part of that engine folder
(`rust-app/engine` in a source/dev checkout); it is not installed by the shell-only
installers. See [docs/AUDIT.md](docs/AUDIT.md) for the full gap list.

## Models

Downloaded on demand into `<root>/hf-cache` (VoxCPM2 into `<root>/voxcpm-cache`),
never into your user profile:

| Model | Purpose | Size |
|---|---|---|
| VoxCPM2 2B | default 48 kHz Hindi clone when `.venv-voxcpm` is installed | 5.0 GB |
| Audio8-TTS-Realistic-0.6b | voice engine | 2.4 GB |
| Whisper large-v3 | speech to text | 5.8 GB |
| WavLM base+ | speaker embeddings | 0.8 GB |
| Hy-MT3 1.8B / NLLB-200 | translation | 3.6 / 4.6 GB |
| XTTS-v2 + Vocos | fallback voice engine | 1.9 GB |

Voice-engine benchmark (4 real episode lines, WER + speaker similarity + VRAM):
[docs/BENCHMARK.md](docs/BENCHMARK.md). Automatic dubbing features, model research
and next steps: [docs/AUTOMATION.md](docs/AUTOMATION.md). TTS and ASR models are
released from VRAM after each render/preview; bridges also self-exit after 120 s idle.

## License

No license file yet — all rights reserved until one is added.
