# Dub Studio — capability audit (Dec 2026, v0.3.27)

A code-grounded list of what the dubbing app does **not** do well yet, ordered by
how much each gap hurts a real episode. This is a working audit, not marketing.

## P0 — blocks a real user

1. **The installer is only the Rust shell.**
   `Dub Studio_<ver>_x64-setup.exe` / `.msi` do not contain the Python engine, the
   `.venv` (PyTorch ≈ 8 GB), ffmpeg or models (≈ 20 GB). On a fresh PC it opens and
   says engine not found. There is also no engine-pack bootstrap, code signing or
   auto-update. This is the single biggest product gap.
2. **Voice cloning is still the weakest output stage.**
   The default is XTTS-v2 (2023, 24 kHz); Audio8-TTS 0.6B is the other option.
   VoxCPM2 2B (Apache-2.0, 30 languages incl. Hindi, 48 kHz, ~5.7 GB VRAM) is now
   installed and exposed as an **opt-in** `voice_engine = voxcpm`. It uses
   reference-only cloning (its prompt/continuation mode looped on Japanese→Hindi
   in testing). No listening A/B, ASR intelligibility or speaker-similarity score
   against XTTS was obtained yet, so it is not the default and not called better.
3. **No real lip-sync.**
   "Lip-sync" is timing fit (global speed + atempo + centre) and a playback
   monitor. There is no forced alignment at word/phoneme level, no viseme/mouth
   animation or per-line manual stretch waveform. Speech stretched far beyond
   about 1.5× sounds rushed. Songs/OP/ED are not dubbed.
4. **Overlapping speech is not separated per character.**
   Each segment gets one voice; a quieter simultaneous speaker leaks into the
   music bed or gets the dominant speaker's voice.

## P1 — makes the work slower / less accurate

5. **Speaker diarization on anime is still noisy.** Auto diarization can split a
   character into two ids (S2/S5/S6) or merge different ones; face groups are
   heuristic and need manual merging. Per-line reassignment exists, but there is
   no "split this speaker at the selected lines" action, only merge/relabel.
6. **Translation is line-by-line with no episode context.** Hy-MT3 quality is a
   clear step over NLLB, but there is no glossary (character names, honorifics),
   no scene/context window, no per-character register, no back-translation or
   confidence signal. Target is Hindi only. Hy-MT3 7B does not fit 16 GB with
   Whisper; 30B-A3B needs 48 GB+.
7. **No audio polish stage.** No EBU R128 / platform loudness presets, dereverb,
   de-ess, residual-bleed suppression beyond Demucs, or music/voice remix export
   controls beyond a few gains. The `.venv-voxcpm` env and its model cache are
   manual extras.
8. **ASR and fonts:** Whisper can hallucinate over music; non-speech filtering is
   heuristic. Hindi/Japanese candidate faces and audio use system fonts that may
   be missing on another OS.

## P2 — engineering / maintenance

9. **Thin automated test coverage:** 3 Rust unit tests (translit/media), no
   Python test suite, no CI workflow in the repo after the native rewrite, no
   LICENSE file yet (all rights reserved).
10. **No undo/redo stack, project snapshots or crash recovery**, only per-line
    restore for deleted lines. A long render failure loses manual edits unless
    the project file was saved.
11. **No MCP surface before this release** (now `engine/mcp_server.py`, 16 tools,
    stdio). No in-app MCP status/config helper yet; docs only.

## Is a UI update needed? Yes — targeted, not a redesign

The monochrome native shell is fine. Fix information architecture instead:

1. **Stage 3 is overloaded.** It now carries speaker search, speaker picker,
   face capture/candidates, merge, 33 face-group cards in a horizontal strip,
   character fields, voice source and the line table. Split "Cast & Faces" into a
   dock/tab: two-pane cast list + selected person's faces/voice; filter face
   groups by "appears in >1 speaker" so duplicates surface instantly. Ditch the
   tiny horizontal scroll for a wrapping grid/modal contact sheet.
2. **First-run setup screen** is needed: Python env + engine pack + model sizes +
   disk space + download/resume, instead of a generic engine-not-found banner.
3. **Waveform/timeline editor** per line (trim/stretch marks, playhead, waveform)
   would make timing fixes far faster than number fields + stretch slider.
4. **Global review queue:** Ctrl+F search across source/Hindi, filters
   unreviewed / changed / failed, bulk speaker reassignment, keyboard shortcuts
   (play/pause, next/prev line, mark reviewed).
5. **MCP / automation card in Settings:** show server command, copy JSON config
   for the current install path, connection status and exposed tools.
6. **Long-job feedback:** per-stage ETA, cancel and retry per line, and resume
   after failure. Current progress bar is coarse for multi-minute TTS/model loads.

## What to do next (cheap → expensive)

| Priority | Change | Effort |
|---|---|---|
| 1 | Engine-pack bootstrap in installer; signed builds | high |
| 2 | Ship VoxCPM2 env instructions in Setup tab; A/B voice preview per speaker | medium |
| 3 | Cast/Faces tab + multi-occurrence filter; MCP config card | medium |
| 4 | Glossary + context-aware translation (Hy-MT3 prompts); per-character register | medium |
| 5 | Waveform editor + forced alignment timestamps | high |
| 6 | CI tests (engine ops + MCP protocol) | low |
