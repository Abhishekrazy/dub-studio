# Anime dubbing to Hindi — automated pipeline

Turns an anime episode (**Japanese, English, or Chinese** audio) into a **Hindi-dubbed video**
with the original background music and sound effects preserved and each character's voice cloned.

Everything runs locally on this machine — no cloud APIs, no per-episode limits.

---

## Three ways to run it

### 1. Drag and drop (fastest)

Drag an episode — or a **folder** of episodes — onto **`Dub Episode (drag and drop).bat`**
(or the desktop shortcut *"Dub Episode (drag anime here)"*). It runs the whole pipeline
(prepare → render → cleanup), prints progress, and opens the output folder when done.

Double-click it with nothing attached and it will ask for a path, or offer the Studio instead.

### 2. Studio (browser UI)

Double-click **`run_dub_ui.bat`** (desktop shortcut: *"Audio8 Dub Studio"*) →
<http://127.0.0.1:7861> opens automatically.

Soft-cream UI -- Tailwind CDN plus a custom design system in `dub_ui_theme.py` that still looks
right offline: ivory canvas, raised cream cards, deep-teal pill buttons, gold accents, inset
pill tabs, a **4-step workflow strip** (Episode -> Settings -> Dub -> Review), a dashed
**drag-and-drop upload zone**, a monospace progress pane and a friendly **Recent episodes**
picker. Field labels are small-caps, every control has a visible focus ring, and the surface
is light-only on purpose (the OS dark-mode preference is ignored).

| Tab | What it does |
|---|---|
| **Dub** | **▶ Run everything** (prepare + render + cleanup in one click, with live progress), or run the two phases separately; settings for characters, diarizer, voice source, translator, music level, ducking, temperature, emotion, auto-speed, centring; preview window; buttons to open the work/output folders |
| **Script** | edit Hindi text and emotion tag per line, then save |
| **Studio** | vocal-activity visualiser, emotion-coloured timeline, **A/B original vs dub**, spectrograms, sync report |
| **Cleanup** | disk usage per episode + delete intermediates |

Long jobs run in a worker thread, so the page stays responsive while it works.

### 3. Command line

```bat
cd /d J:\Audio8-TTS

run_dub.bat "J:\anime\ep01.mkv"                       rem full dub
run_dub.bat "J:\anime\ep01.mkv" --prepare-only        rem script only (editable)
run_dub.bat "J:\anime\ep01.mkv" --render-only         rem re-render after editing
run_dub.bat --batch "J:\anime\*.mkv" --cleanup        rem a whole season
```

Output: `J:\Audio8-TTS\dub_output\<episode>\<episode>.hindi.mkv` plus a Hindi `.hi.srt`.

### Disk usage and cleanup

A 24-minute episode uses **~1.5 GB** of intermediates (Demucs stems, 44.1 kHz stereo copies, per-line
TTS clips, fitted clips). After rendering:

```bat
run_dub.bat ep01.mkv --cleanup              rem free it automatically after rendering
run_dub.bat ep01.mkv --cleanup-only         rem clean an episode already rendered
run_dub.bat ep01.mkv --cleanup-only --purge-references   rem also drop the voice clips
```

Kept by default: `project.json`, the `.hi.srt`, the final video, and `references/` (so you can re-render
without redoing Demucs/ASR). `timeline.npz` (~100 KB) is kept so the UI visualiser still works after cleanup.

---

## Duplicated words, and music that went missing

**Words spoken twice.** Whisper transcribes long speech in overlapping regions, so a word at the seam
lands at the end of one line *and* the start of the next; repetition loops (`MOVE MOVE`) appear too.
`dub/textfix.py` now trims boundary overlap, collapses intra-line loops, and drops near-duplicate
lines before translation. On your episode: **3 loops collapsed, 3 overlaps trimmed, 1 line dropped**
(0 remaining afterwards, 388 → 387 lines).

**Music almost inaudible.** Two causes, both fixed:

1. `htdemucs_ft` **collapsed the whole mix into the "vocals" stem** on this dialogue-heavy anime —
   the bed measured **−48.7 dBFS** against a −22.9 dBFS source, i.e. ~26 dB of music deleted.
   `htdemucs` keeps it balanced (**−25.9 dBFS**) and runs 3× faster (25 s vs 85 s for 24 min), so it is
   now the default.
2. The bed is rebuilt as a **hybrid**: untouched original audio in the gaps (full-fidelity music/SFX,
   nothing to remove there) and the voice-free stem under dialogue, crossfaded. Ducking is now −4 dB
   instead of −7 dB, and the Demucs bed is level-matched to the source (+1.13× on your episode).

Measured after the fix, in three gaps: music sits at **−17 to −19 dBFS**, i.e. back at the source's
music-to-dialogue balance instead of being 10–16 dB under it.

---

| Backend | What it is | Needs |
|---|---|---|
| **`sherpa`** *(default)* | **pyannote's segmentation-3.0 model** exported to ONNX + WeSpeaker VoxCeleb embeddings — the same diarizer pyannote uses, ungated, CPU | nothing (34 MB of models, fetched once) |
| `pyannote` | pyannote.audio `speaker-diarization-3.1` end-to-end pipeline on GPU | accepting the gated model terms + token |
| `wavlm` | original in-house WavLM x-vector + clustering fallback | nothing |

The gated pyannote repos currently return **401** for this machine's token — the model terms have not
been accepted on huggingface.co. So the default is `sherpa`, which runs pyannote's *actual*
segmentation model, ungated.

Fetch the models once:

```bat
.venv\Scripts\python.exe dub\fetch_diarization.py
```

To switch to the full pyannote pipeline: accept the terms at
<https://huggingface.co/pyannote/speaker-diarization-3.1> and
<https://huggingface.co/pyannote/segmentation-3.0>, then `uv pip install pyannote.audio` and pass
`--diarizer pyannote`.

**Effect on your episode:** the old embedding clustering put **387 of 388 lines in one cluster**. Real
diarization finds **10 speakers** at `--diar-threshold 0.65`:

```
S4:115  S3:76  S1:65  S8:62  S7:30  S2:25  S6:9  S10:4  S5:1  S9:1   (lines)
```

Plain `--ref-mode speaker` matching rose from **0.619 → 0.752** mean similarity (8/23 → 18/23 lines
≥0.7); `--ref-mode line` still leads at **0.834 / 20/23**.

Tuning: `--diar-threshold` (0.5 → many small clusters, 0.75 → 5 clusters, 0.85 → 3) and
`--speakers N` when you know the cast size.

## Visual UI (browser)

`run_dub_ui.bat`, or the **"Audio8 Dub Studio"** desktop shortcut → <http://127.0.0.1:7861>.
Everything is there: prepare/render with **live progress**, diarizer + voice-source pickers, emotion,
ducking, auto-speed, the **Studio** tab (vocal-activity visualiser, A/B original-vs-dub for any window,
spectrograms, sync report) and **Cleanup**. Long jobs run in a worker thread and stream into the
Progress box, so the page stays responsive.

---

## What each stage does

| # | Stage | Model / tool | Why |
|---|---|---|---|
| 1 | Demux | ffmpeg | extract audio, keep the video stream untouched |
| 2 | Voice/background split | **Demucs** `htdemucs_ft` | keep BGM + SFX, discard the original voices |
| 3 | Text | sidecar `.srt`/`.ass` if present, else **Whisper large-v3** | auto-detects JA / EN / ZH |
| 3b | Timing refinement | energy VAD | Whisper snaps edits to silence midpoints; this tightens lines to real speech |
| 4 | Who speaks when | **WavLM** speaker embeddings + clustering | no gated models, no HF token needed |
| 5 | Reference voice per character | best ~4-9 s clip, **re-transcribed** | cloning needs a clean clip + its exact transcript |
| 6 | Translate → Hindi | **NLLB-200** (local), or **Hy-MT3** | runs offline on the GPU; see [Translators](#translators) |
| 7 | Hindi speech | **Audio8-TTS-Realistic-0.6b** | zero-shot cloning of each character |
| 8 | Fit + mix | atempo time-stretch + numpy | speech is stretched into the original line duration |
| 9 | Mux | ffmpeg | new audio track over the untouched video |

### Why the subtitle text matters
If an episode ships with subtitles, the pipeline uses them instead of ASR — faster and usually more
accurate. If the `.ass` contains typesetting/song styles they're skipped.

### Translators

| `mt_model` value | Engine | Notes |
|---|---|---|
| `facebook/nllb-200-distilled-600M` | NLLB-200 | fallback when Hy-MT3 1.8B is not cached; 1.2 GB VRAM, offline, sometimes drops short lines ("待って！"); cannot follow gender instructions reliably |
| `facebook/nllb-200-1.3B` | NLLB-200 | sharper, ~3 GB |
| `indic-trans2` | IndicTrans2 | English→Hindi only; most natural Hindi for English sources |
| `best-of-both` | IndicTrans2 + NLLB | runs both, keeps the better-sounding line (slowest) |
| `hy-mt3` / `hy-mt3-1.8b` | **Hy-MT3 1.8B** | Tencent, Nov 2026, 102 languages, Apache-2.0. ~3.6 GB download, 3.3 GB VRAM |
| `hy-mt3-7b` | Hy-MT3 7B | better still, but ~15 GB VRAM — it cannot share a 16 GB card with Whisper |
| `hy-mt3-30b-a3b` | Hy-MT3 30B-A3B | 48 GB+ cards / MoE serving only |

Hy-MT3 is a prompted model, not a seq2seq one: `dub/translate.py` builds its chat prompt
("Translate the following text into Hindi…") and generates. It handles Japanese **and** English
directly, so one instance covers a mixed subtitle track. Tencent ships it under **Apache-2.0**,
so commercial use is fine.

Measured on this machine (RTX 5070 Ti 16 GB), Mob Psycho S01E01, 387 lines:

| | Hy-MT3 1.8B | NLLB-200 600M |
|---|---|---|
| Whole episode (387 lines) | **226 s** including model load (~0.6 s/line amortised) | not measured end-to-end |
| 6-line batch, cold | 5.5 s/line | 3.0 s/line |
| VRAM while loaded | 3.3 GB allocated | 1.2 GB |

So NLLB is cheaper per line on tiny batches; Hy-MT3 wins on a whole episode because the pipeline
feeds it 12 lines at a time.

Quality spot-check on 6 hand-picked lines (not a benchmark):

| Source | Hy-MT3 1.8B | NLLB-200 600M |
|---|---|---|
| お前、本当にそう思ってるのか？ | तू, क्या तू सचमुच ऐसा ही सोचता है? | क्या आप वास्तव में ऐसा सोचते हैं? |
| 待って！まだ終わってない！ | रुको! अभी खत्म नहीं हुआ है! | यह अभी खत्म नहीं हुआ है! |

Hy-MT3 keeps the rough お前→तू register and translates the whole line; NLLB switches to formal
आप and drops 待って. On the 387-line episode: 0 lines left in Latin script, 0 empty.
When the Hy-MT3 1.8B cache exists (this machine has it), Settings defaults to `hy-mt3-1.8b`.
Hy-MT3 loads from a **validated local cache snapshot first** (`config.json` must have
`model_type` + weights present) instead of resolving the Hub repo id each time; this
avoids transient `Unrecognized model in tencent/Hy-MT3-1.8B` errors. If Hy-MT3 still
fails to load during Auto-Dub, the translate stage automatically falls back to NLLB
and logs that gender-aware forms are unavailable, instead of aborting the episode.
The lookup resolves the cache's `refs/main` snapshot first, retries transient config
reads and weight checks, and reports why a candidate was rejected. That rejection
reason appears in the error/warning banner if the loader falls back.
If no validated snapshot exists yet (fresh PC), it uses the normal Hugging Face
loading path, which can download the model on demand. The full fallback reason is
shown in the app's dismissible error/warning banner under the step bar, with a
one-click **Copy error** button. If loading fails, the error lists `HF_HOME`,
`HF_HUB_CACHE` and every searched cache path.

**Gender-aware translation (v0.3.34):** Hindi first-person adjectives/participles
agree with the speaker's gender, and second-person ones agree with the listener.
`dub/gender.py:translation_meta()` supplies:
- `speaker_gender` from the speaker's `gender` field (editable in Stage 3 — the
  automatic value is a median-pitch guess and can be wrong for borderline voices);
- `listener_gender` from `Segment.listener_gender` ("male"/"female" override,
  editable per line in Stage 4 as `to: Auto/Male/Female`), otherwise inferred
  from the nearest different speaker before/after this line (a reply usually
  addresses the previous speaker).
`HyMT3Translator.translate_batch_contextual()` puts these in the prompt with
Hindi agreement rules and examples (female speaker "मैं थकी हुई थी" vs male
"मैं थका हुआ था"; female listener "तुम आई हो" vs male "तुम आए हो").
Probe results: female speaker → "मैं थकी हुई थी और अब खुश हूँ"; male speaker →
"मैं थका हुआ था"; female listener → "तुम देर से आई हो"; male listener →
"तुम देर से आए हो". If a gender is unknown, the prompt asks for neutral wording.
NLLB is unchanged and still defaults to masculine forms; use Hy-MT3 for gender-aware
translation. Whole-project `retranslate` and single-line `translate_segment` now use
this context-aware path when Hy-MT3 is available. If automatic speaker gender looks
wrong (e.g. a male teacher labelled female), fix it in Stage 3 → Speaker Editor,
then re-translate; the prompt follows the metadata, so wrong metadata still gives
consistent but wrong gender.

**Edit → Re-dub workflow:** Stage 4 rows have `to: Auto/Male/Female` listener
selection, `↻ Translate` (gender-aware single-line retranslate), and primary
**Save & Re-dub** (`update_segment` with `redub:true` → saves edited Hindi/English,
runs automatic style + pitch matching and emits fresh `line-audio`/QA fields).
The header has **Re-Translate All (Gender-Aware)** (overwrites existing Hindi using
Hy-MT3 1.8B). Top-bar **Auto-Dub** now opens a dialog with:
- **Translate & Review First** — runs prepare/emotion/gender-aware translate and
  stops before dubbing, switches to Stage 4 for editing;
- **Auto-Dub Now** — dubs using current translations; after editing, unchanged
  lines reuse cached audio and only edited translations are re-voiced;
- checkbox **Re-translate ALL lines with gender-aware Hy-MT3 1.8B** (warns that
  manual Hindi edits will be overwritten). Smart Auto-Dub selects hy-mt3-1.8b when
  its cache exists.

`AUDIO8_ALLOW_CPU_OFFLOAD=1` runs a model that does not fit anyway (slow); without it the loader
refuses and says how much VRAM is short.

How to switch it on:

```powershell
# one run
.venv\Scripts\python.exe dub_cli.py ep01.mkv --mt-model hy-mt3-1.8b
# every run in this shell / the app launched from it
$env:AUDIO8_MT_MODEL = "hy-mt3-1.8b"
```

Or set `"mt_model": "hy-mt3-1.8b"` in a project's `settings` — the stage panel and
`engine.py --job {"op":"stage","stage":"translate"}` both read it from there.

Every line is translated on the fly; there is no phrase table or canned
translation behind it. `hindi_style` still applies on top, so *Everyday Hindi*
and *Hinglish* work unchanged (with Hy-MT3 the everyday word-swap is skipped,
because the model already writes natural Hindi and patching it word by word only
makes it more literal).

### Voice engines (Hindi cloning)

| `voice_engine` | Engine | Notes |
|---|---|---|
| `voxcpm` | **VoxCPM2 2B** (OpenBMB, 2026) | **Default when installed.** Apache-2.0, 30 languages incl. Hindi, 48 kHz. Benchmark (4 real lines): mean WER 11.2%, speaker cosine 0.761, 7.0 s/line, ~6.7 GB VRAM peak. 5.0 GB weights under `<root>/voxcpm-cache`. |
| `xtts` | XTTS-v2 | fallback at 24 kHz. Benchmark: WER 28.9%, cosine 0.754, 10.5 s/line, ~3.2 GB peak. |
| `audio8` | Audio8-TTS 0.6B | original local engine. Benchmark: WER 35.4%, cosine 0.711, 20.1 s/line, ~6.1 GB peak. |

Full method, per-line numbers and limitations: [BENCHMARK.md](BENCHMARK.md).
`Settings.voice_engine` defaults to `voxcpm` only when `voxcpm_ready()` finds
the isolated interpreter plus complete `model.safetensors` + `audiovae.pth`
weights; otherwise it stays on `xtts`. `make_tts()` also falls back to XTTS if
an explicitly selected `voxcpm` is no longer installed. Override with
`AUDIO8_VOICE_ENGINE=voxcpm|xtts|audio8`. Existing projects keep their saved
`settings.voice_engine`; pick **VoxCPM2 (48 kHz Clone)** in Settings → Voice
Engine to switch one.

VoxCPM2 runs in its own environment:

```powershell
python -m venv .venv-voxcpm
.venv-voxcpm\Scripts\python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.venv-voxcpm\Scripts\python -m pip install -r rust-app\engine\requirements-voxcpm.txt
```

Its weights live in `<root>/voxcpm-cache/hub`. `dub/voxcpm_server.py` is a
localhost HTTP bridge (.venv-voxcpm cannot import the main env); `dub/tts_voxcpm.py`
speaks to it at `127.0.0.1:7872`. Needs ~6.5 GB free VRAM and ~8 GB free RAM when
the bridge loads; if GPU memory is held by another app, the load fails fast with
`voxcpm-cache/bridge.log` in the error.

It uses **reference-only cloning** (`reference_wav_path`). VoxCPM2's prompt/continuation
mode with a Japanese reference transcript + Hindi target looped in testing, so it is
not exposed. The bad-case retry loop is disabled (`retry_badcase=False`). VoxCPM2 has
no per-call speed argument — the pipeline's existing atempo fitting handles timing
exactly as with XTTS. A reference clip is required per speaker.

### Releasing GPU memory after use

No voice model is left pinned after a job:

- `Dubber.render()` is a try/finally wrapper around `_render_impl()`: it calls
  `release_tts()` right after the last TTS/rewording call (before timeline
  assembly/mux), and `close()` in `finally` on both success and exceptions.
- `dub/tts_xtts.py` and `dub/tts_voxcpm.py` POST `/shutdown` to their bridge,
  wait for the port to close, and kill the bridge process tree if needed. Each
  bridge also self-exits after 120 s without requests (`AUDIO8_BRIDGE_IDLE`).
  Logs: `logs/xtts_bridge.log`, `voxcpm-cache/bridge.log`.
- `engine.py` has a `finally` cleanup for every job (`shutdown_engines()` +
  `audio8_core.unload_engine()` + CUDA empty cache), including errors/cancels.
  Single-line preview (`line_audio`) and queued regeneration close their engine
  explicitly as well.
- Verified: VoxCPM2 through the real engine `line_audio` path peaked +6.0 GB and finished
  39 MB below the starting nvidia-smi reading, with port 7872 closed and no
  bridge process left. XTTS test went from 1.9 GB → 3.7 GB during load → 1.8 GB
  after close, with port 7871 closed. Full benchmark close times: VoxCPM2 3.4 s,
  XTTS 2.0 s, Audio8 0.4 s (`docs/BENCHMARK.md`).

### Automatic quality passes (v0.3.32)

- **Auto-Dub:** top-bar **Auto-Dub** / Stage 5 **Auto-Dub Episode** / MCP `auto_dub`
  calls `op_auto_dub`. It reuses existing stems, lines, speakers, references and
  Hindi translations; runs only missing stages through `prepare`-equivalent steps,
  persists after each stage, releases each stage's model, then renders and muxes.
  `smart=true` turns on `use_emotion`, `pitch_match`, `style_match`, `clone_check`.
- **Emotion style:** `analyze_emotion` tags lines (`emotions.classify`).
  VoxCPM2 receives `style_prompt_for(emotion)` as an English parenthesised directive
  in front of the Hindi text (`dubbing style` supports_style=True). If a styled clip
  runs wildly beyond its slot (`> max(2.2×slot, slot+2.5s)`) the engine retries once
  without style and keeps the shorter neutral take.
- **Pitch matching:** `Dubber._match_pitch` targets the original actor's median F0
  from `vocals_44k.wav` for that segment (fallback speaker reference). Generated F0
  from autocorrelation; difference ≥0.3 semitone is shifted with ffmpeg
  `rubberband=pitch=…:formant=preserved`, capped at ±3 semitones. Fields stored per
  segment: `pitch_target_f0`, `pitch_gen_f0`, `pitch_shift`. Runs in the render plan
  and for rewording candidates; `op_line_audio` also applies style + pitch.
- **Voice-clone check:** after each new line, WavLM cosine to speaker anchor
  (`wavlm-base-plus-sv`). If below `clone_check_threshold` (0.50), retry once with
  the main speaker reference and neutral style; keep the retry only if similarity
  improves; persist `voice_sim` and tag `+low_voice(<score>)` if still low. Stage 5
  status hover shows voice match, pitch shift and style; low voice status turns red.
- New settings defaults: `use_emotion=True`, `style_match=True`, `pitch_match=True`,
  `pitch_match_max_semitones=3.0`, `clone_check=True`, `clone_check_threshold=0.50`.
  Old projects without these keys inherit defaults; `use_emotion` saved false stays
  false for manual renders but Auto-Dub's smart mode enables it and persists it.
- Research, model comparison and further automation roadmap:
  [AUTOMATION.md](AUTOMATION.md).

Other candidates checked: Qwen3-TTS 0.6B Base lists no Hindi; ZONOS3-Mini (Nov 2026)
documents installing Transformers from source; IndicF5 is Indic-focused and older;
Chatterbox Multilingual is older. VoxCPM2 covers Hindi and installs from PyPI.

### Speaker faces and face groups

Stage 3 can give every speaker a face, decoded only inside that speaker's own
lines (no full-video scan). The **whole Stage 3 page is one vertical scroll**
(header, Refresh/toolbar, tabs, roster/editor/table), not just a small inner pane.
The stage has three tabs:

- **Cast & Lines**: a wrapping **Speakers & Faces** roster shows every cast
  member with a 40 px face thumbnail (or an `S#` placeholder when no face was
  found) and line count. Every line in the table shows the assigned speaker's
  face beside the speaker dropdown.
- **Speaker Editor & Faces**: large selected-speaker face preview (132 px),
  capture/file/saved-voice actions, a **Merge this speaker into another…**
  shortcut, 108 px **Pick a Face for S#** candidate cards (match %), all face
  groups as a 104 px wrapping grid, face-group merge controls, and
  name/gender/voice-source/actions for the selected speaker.
- **Merge Speakers** (dedicated workflow): step 1 shows the selected source /
  removed speaker with face, line count and a source dropdown; step 2 is a
  searchable grid of target face cards (click the speaker to KEEP); step 3 shows
  `source → target` with new line total and requires **Review merge …** then
  **Confirm merge …** (or Cancel). After confirmation the `speakers-merged`
  event triggers an automatic `script` refresh — the roster, line counts,
  selected speaker and right dock update live without reopening the project.
  The top **Refresh** button reloads cast/faces/lines manually at any time.

- **Find Faces** samples up to 16 lines x 5 frames per speaker, detects faces
  (anime LBP cascade, SCRFD fallback) and embeds them with ArcFace.
- Faces are clustered into **Face Groups** `G1…Gn` (largest first). Each group
  has a cover, a contact sheet and its speaker tags — e.g. `S2×5 S6×3` means
  both speakers showed the same face.
- Click a group card to assign its face to the selected speaker, or pick from
  that speaker's candidates.
- **Merge Face Groups** folds one group into another when anime art or expression
  split the same person; speakers whose avatar came from the absorbed group
  switch to the target's cover. **Merge speakers** still folds speaker ids.
- Manual controls: **Capture at preview** (face on screen at the inspector
  START), **Face from file…**, and **Use saved voice's face**.
- The clustering threshold defaults to `0.6` cosine distance and can be overridden
  with `AUDIO8_FACE_GROUP_THRESHOLD` (0.45 is tight, 0.75 over-merges).
- **Find Faces re-detects from scratch**, so manual group merges and picked
  avatars are reset by a new face pass — merge/pick after the last Find Faces.

Output lives in `<project>/avatars/`: `S*.jpg`, `candidates.json`,
`groups.json`, `groups/G*.jpg`, `groups/G*_sheet.png`, `groups/G*/`.

### Timing and lip sync

The Hindi line must start **and end** with the Japanese line, otherwise the mouth keeps flapping after
the voice stops. The pipeline fits each line in three steps:

1. **Adaptive global speed.** After generating audio it measures how long Hindi runs versus the Japanese
   slot across the episode (Mob Psycho S01E01: **1.69×**), and applies one global speed so the *median*
   line lands exactly on its slot. This replaces the old fixed 1.2×, which made short lines finish early.
2. **Per-line stretch** (pitch-preserving atempo) toward that line's slot, capped at 0.65×–1.55×.
3. **Centring.** If a line still cannot fill its slot, it is centred rather than left start-aligned — so it
   no longer starts early *and* ends early.

Every render writes **`sync_report.csv`** with, per line: slot duration, placed Hindi duration, coverage
(`hindi/slot`, where 1.00 is perfect) and `end_gap` (seconds the mouth moves with no sound). View it in
the UI under **Studio → Sync report**.

Measured before/after on your episode (same 23 lines): median coverage **1.00× slot**, median end gap
**0.00 s**, lines ending >0.3 s early **1** (was most of them), mid-word trims **3/23** (was 21/47).

Two honest limits: this is **timing alignment, not viseme-level lip sync** — 2D anime mouth flaps are
coarse, so matching line start/end is the practical target. And when Hindi is genuinely ~2× longer than
the Japanese, the speed-up needed can reach 1.5×, which sounds rushed; the real fix is a shorter script
(edit `hi_text`), which no automatic step can decide for you.

---

## Voice matching, and why some lines sounded like a different person

Two separate faults were making voices wrong:

1. **Emotion voices were borrowed from the wrong speaker.** Diarization lumps the narrator and
   several characters into one cluster, so an "angry" clip could be the *next-episode preview
   narrator*. Now every emotion clip must pass a speaker-similarity test against that character's
   main reference (cosine ≥ `--ref-sim`, default 0.55) or it is rejected — 2 of 10 were rejected on
   your episode.
2. **One reference per character is fragile.** If the cluster's chosen clip is the narrator, all
   387 lines get the narrator's voice. So the default is now **`--ref-mode line`**: each line is
   cloned from *that line's own Japanese audio*, with its own transcript — guaranteeing the actor
   and the emotion they performed.

Measured against the original speaker's embedding on the same 23 lines:

| Mode | Mean similarity | ≥0.7 | Speed needed | Lines ending early |
|---|---|---|---|---|
| `speaker` (old default) | 0.619 | 8/23 | 1.50× | 1/23 |
| `auto` (hybrid) | 0.744 | 14/23 | 1.35× | 1/23 |
| **`line` (new default)** | **0.834** | **20/23** | **1.17×** | **0/23** |

`auto` is the consistency-focused compromise: keep one voice per character, but re-clone any line
that does not resemble the actor. `speaker` gives the most consistent voice but the worst matching.

## Loudness: the music is now left alone

The rule is: **the original music keeps its own loudness; only the vocals are new.**

- **No `loudnorm`.** The EBU R128 pass was the main culprit — it re-normalised the whole mix to
  −16 LUFS, lifting the music above the source. It is now off by default (`--loudnorm` to re-enable).
- **No ducking by default.** `--duck-db 0`. Pass `--duck-db -4` if you *want* the music to step back
  under dialogue.
- **Gaps use the untouched source audio**, so music/SFX there is bit-for-bit the original level.
  Measured: **0.0 dB delta** against the source in a dialogue-free window.
- The voice-free stem under dialogue gets **one global factor** (×1.41) — no per-window boosting, which
  is what previously blew the music up.
- The Hindi bus is matched to the source's own voice level (measured with the vocals stem, −25.6 dBFS
  on your episode), so the dub sits where the Japanese voice sat.

Two bugs fixed on the way: the bed builder was slicing the **first 60 s** of the source instead of the
preview window, and a per-window music-level target could multiply the stem by up to 20×.

**Trade-off to know:** because the music is no longer ducked, in scenes where the source music is
louder than the dialogue the Hindi can sit under it. If that happens, either
`--speech-gain 1.5` (raise the dub) or `--duck-db -4` (let the music step back). Measured on your
episode the source music is actually **4 dB louder than the source voice** in some scenes.

---

Generated lines varied by **13.8 dB** (stdev 4.4) — some shouts 14 dB above a whisper.

- Every line is now level-normalised to −20 dBFS RMS with a −1.5 dB peak ceiling:
  **spread 13.8 dB → 3.6 dB** (stdev 0.9).
- The music/SFX bed **ducks 7 dB under dialogue** so quiet lines stay intelligible (`--duck-db`,
  0 disables).
- The finished mix gets an **EBU R128 pass** (`loudnorm I=-16 TP=-1.5`); measured mean −20.3 dB,
  peak −1.4 dB.

---

**Audio8 TTS has no emotion input.** It accepts only text, a reference clip, and sampling parameters, so
you cannot *instruct* "say this angrily". There is exactly one real lever: **cloning copies the prosody of
the reference clip**. So the pipeline builds emotion-specific voices instead:

1. Every line is tagged with one of **17 emotions** — `neutral, happy, excited, proud, curious, surprised,
   confused, calm, bored, tired, sad, cry, worried, shy, scared, angry, sick` — by a speech-emotion model
   (`audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`, arousal/dominance/valence) mapped through a
   circumplex onto that list.
2. For each character, the pipeline keeps the clips where they actually *sounded* angry / happy / afraid /
   tearful, and clones **that** clip as the voice for lines with that tag.
3. Temperature and speaking rate get a small per-emotion nudge (±0.12 temp, 0.93–1.06× rate).

So an angry line is cloned from the actor's own angry delivery — which is the only way to get genuine
match with the original performance.

Measured on Mob Psycho S01E01: 388 lines tagged → `surprised 94, angry 85, excited 78, curious 36, happy 28,
confused 24, worried 21, sad 11, bored 7, cry 3, sick 1`, and the main character got **10 distinct emotion
voices** (angry 8.0 s, happy 7.0 s, sad 3.7 s, …).

**Caveats:** the 17 labels are a heuristic mapping of three continuous dimensions, not a trained 16-way
classifier — treat tags as "closest plausible emotion". The distribution skews to high-arousal labels on
anime dialogue, so skim the Script tab and fix tags you disagree with (that's why the table is editable).
Emotion also multiplies work: each distinct (voice, emotion) pair needs its own reference transcription.

If you want genuinely angry or tearful deliveries, the practical route is to clone a *different
reference clip* for those scenes (a shout vs. a whisper) rather than relying on the knobs.

---

## Options

| Flag | Default | Notes |
|---|---|---|
| `--subs PATH` | auto-detect | force a specific subtitle file |
| `--source-lang ja` | auto from text script | skip language detection |
| `--audio-track N` | auto (prefers `jpn`) | which audio track to dub, 0-based |
| `--speakers N` | auto | **force the exact cast size** — auto under-splits |
| `--rediarize` | off | redo only speaker assignment on an existing project (~30 s) |
| `--reemotion` | off | redo only emotion tags + emotion voice clips (~40 s) |
| `--cleanup` / `--cleanup-only` | off | delete intermediates after render / without rendering |
| `--purge-references` | off | with cleanup, also delete extracted voice clips |
| `--limit N` / `--offset S` | — | dub only N seconds starting at S (preview a scene) |
| `--no-separation` | off | skip Demucs (faster, but original voices stay under the dub) |
| `--demucs-model` | `htdemucs_ft` | `htdemucs` is ~4× faster and slightly rougher |
| `--mt-model` | `nllb-200-distilled-600M` | `facebook/nllb-200-1.3B` gives better Hindi; `hy-mt3-1.8b` is the new Tencent translator (see [Translators](#translators)) |
| `--no-fit` | off | don't stretch to original timing (lines may drift) |
| `--auto-speed` / `--no-auto-speed` | on | derive one global speed from the episode's median Hindi/slot ratio |
| `--align auto\|center\|start` | auto | centre lines that cannot fill their slot (stops early endings) |
| `--speech-speed` | 1.20 | fixed speed, used only with `--no-auto-speed` |
| `--diarizer auto\|sherpa\|pyannote\|wavlm` | auto | speaker diarization backend |
| `--diar-threshold` | 0.65 | higher = fewer, larger speaker clusters |
| `--ref-mode line\|auto\|speaker` | line | `line` = clone each line from its own audio (best matching) |
| `--ref-sim` | 0.55 | min speaker similarity for an emotion clip to be used |
| `--voice-guard` | 0.40 | re-clone with the main voice if output drifts below this (0=off) |
| `--duck-db` | -7 | dB the music drops under dialogue (0 = no ducking) |
| `--no-normalize` | off | skip per-line loudness levelling |
| `--no-loudnorm` | off | skip the final EBU R128 pass |
| `--emotion` | off | arousal-aware rate/temperature |
| `--temperature` | 0.75 | TTS expressiveness |
| `--bg-gain` / `--speech-gain` | 1.0 | mix balance |

---

## Speed expectations

Measured on the RTX 5070 Ti for a ~24-minute episode (roughly):

| Stage | Time |
|---|---|
| Demucs `htdemucs_ft` | ~10–20 min |
| Whisper large-v3 | ~2–4 min |
| NLLB translation | ~1–3 min |
| Audio8 TTS (~300 lines) | ~25–35 min |
| Mix + mux | < 1 min |

Budget **~45–60 min per episode**. Start a batch and leave it running.

---

## Known limitations (be realistic)

- **Speaker separation is the weakest link on real anime.** Auto-detection collapses a dense cast: measured
  on Mob Psycho S01E01, 387 of 388 lines landed in one cluster, and forcing `--speakers 6` only produced
  degenerate 1-line clusters. Per-character cloning needs a long clean reference per character, which this
  clustering does not reliably deliver on anime audio. A trained diarizer (pyannote
  `speaker-diarization-3.1`) would fix this but needs a HF token + accepting model terms.
- **Hindi runs ~1.5–2× longer than the Japanese slots** (median ratio 2.06× on a dense scene). The pipeline
  trims TTS padding, applies 1.20× global speed-up and up to 1.5× extra stretch, but ~45% of lines still hit
  the ceiling and fade at the next line. Real dubs fix this by **rewriting the script shorter** — edit
  `hi_text` in `project.json` and run `--render-only`.
- **Overlapping dialogue** is not separated per-character; each segment gets one voice. Scenes with
  simultaneous speakers will pick the dominant one, and the quieter voice can leak into the background stem.
- **Cross-lingual cloning** uses a Japanese reference clip to speak Hindi. Voice identity transfers well,
  but pronunciation/accent of Hindi is the model's, not the original actor's.
- **Residual bleed**: Demucs is trained on music, so a little original dialogue can survive in the
  background stem, especially over music. Lower `--bg-gain 0.85` to mask it.
- **Noisy ASR**: Whisper still invents lines over music; the pipeline drops known hallucination phrases,
  repeated-token loops, duplicates and >30 s segments, but always skim the `.hi.srt` before rendering.
- **Quality varies** far more for a full episode than for the model card's benchmark lines. Always spot-check
  an episode before batch-rendering a season.
- **Songs/OP/ED** are not dubbed (no singing support). They stay in the background stem.

---

## Files

| Path | Purpose |
|---|---|
| `dub_cli.py` | the entry point |
| `dub\pipeline.py` | orchestrator (stages, project.json) |
| `dub\media.py` | ffmpeg helpers (demux, atempo, mux) |
| `dub\subs.py` | SRT/ASS/VTT parsing + sidecar discovery |
| `dub\asr.py` | Whisper + language detection |
| `dub\diarize.py` | speaker embeddings + clustering |
| `dub\translate.py` | translators: NLLB-200, IndicTrans2, Hy-MT3 |
| `dub\tts.py` | Audio8 cloning wrapper |
| `dub\timeline.py` | time-stretch fit, assembly, mixing |
| `dub\emotion.py` | arousal scoring (model + DSP fallback) |
| `dub\emotions.py` | 17-emotion taxonomy, circumplex mapping, per-emotion TTS params |
| `dub_ui.py` | visual UI (Dub / Script / Studio / Cleanup) |
| `run_dub.bat`, `run_dub_ui.bat` | launchers |
| `dub\make_test_episode.py` | builds a synthetic test episode |
| `dub_output\<episode>\project.json` | editable per-line script + speaker data |
| `dub_output\<episode>\references\S*.wav` | extracted character voices |

---

## Troubleshooting

- **"ModuleNotFoundError: no module named demucs/sklearn"** — the venv lost a package:
  `uv pip install --python J:\Audio8-TTS\.venv\Scripts\python.exe demucs==4.0.1 scikit-learn`
- **Demucs "unsupported operation: more than one element..."** — mono input to Demucs 4.0.1 under torch 2.6+.
  The pipeline already feeds stereo; only hand-run Demucs commands hit this.
- **Dubbing starts early / lines overrun** — a subtitle file with wrong timing. Check `<ep>.hi.srt`.
- **Lines sound rushed** — the Hindi is longer than the Japanese slot; edit `hi_text` shorter in
  `project.json` and run `--render-only`.
- **A character got two voices or two characters merged** — raise/lower `--speakers N`.

---

## Where the output goes

Finished episodes are written to a **clean, separate folder**:

```
J:\Audio8-TTS\Dubbed\<episode name>.hindi.mkv     <- the video
J:\Audio8-TTS\Dubbed\<episode name>.hi.srt        <- the Hindi subtitle
```

Nothing else is ever placed there — one video plus its subtitle per episode, so the
folder stays easy to browse. There is a desktop shortcut **"Dubbed Anime"** that opens it
directly, and the Studio's *Open output folder* button points at it too.

Previews (partial dubs from *Seconds + Start*) stay in the project folder as
`<episode>.preview.mkv` and never appear in `Dubbed\`.

Working files (references, clips, project.json, sync report) stay in
`J:\Audio8-TTS\dub_output\<episode>\` and can be deleted from the Cleanup tab.

## GPU memory

The pipeline unloads every model and releases the VRAM as soon as a job finishes
(`Dubber.close()`), including the Audio8 TTS engine, which lives in a module-level
singleton and would otherwise pin ~5.5 GB. This keeps Windows from paging on a
long-lived Studio session.

Set `AUDIO8_KEEP_GPU=1` before launching if you would rather keep the models resident
for a long batch (faster back-to-back runs, but the memory stays allocated).

## Dubbing a whole season (Batch tab)

Open the **Batch** tab, paste either a folder or a glob, press **Scan folder** to see what
it found, then **Dub every episode**:

```
D:\anime\Mob Psycho S01              <- every .mkv / .mp4 / .mov inside
D:\anime\Mob Psycho S01\*.mkv        <- or an explicit glob
```

Episodes run one after another in natural order (S01E02 before S01E10). Each one gets its
own progress line (`Episode 3/12 — generating Hindi speech`), and the table shows
`queued -> dubbing -> done` plus the output file. A failed episode is recorded and the
batch carries on with the next one.

**Skip already dubbed** (on by default) ignores anything that already has a file in
`Dubbed\`, so re-running a season only redoes what is missing.

The same thing from the command line:

```
dub_cli.bat --batch "D:\anime\Mob Psycho S01\*.mkv"
```

## Dual-audio files (which track gets dubbed)

Anime releases often carry a Japanese track *and* an English dub. The **Audio track** dropdown
lists the real tracks of the loaded file — language, title, codec, channel count:

```
Auto — prefer Japanese
Track 1 · jpn · Japanese · aac 2ch · default
Track 2 · eng · English dub · aac 1ch
```

Press **Detect audio tracks** after choosing a file to refresh the list (it also refreshes
automatically when a file is dropped).

In the **Batch** tab the choice is a *policy* applied to every episode — `Track 1`, `Track 2`, …
Episodes that do not have that many tracks fall back to automatic selection, so a season with a
mix of dual- and single-audio files still runs end to end.

CLI: `--audio-track 1` (0-based).

## Subtitle sources (best first)

1. **A subtitle file you pick** — *Advanced options → Subtitle file* (`.srt/.ass/.ssa/.vtt`).
2. **A sidecar file** next to the video (`Episode.srt` / `.ass`) — automatic.
3. **A subtitle track inside the mkv** — automatic (Japanese preferred).
4. **Downloaded** — OpenSubtitles with a free API key (paste it in *Advanced options →
   OpenSubtitles API key*, it is stored in `.opensubtitles_key`), then Podnapisi (keyless).
5. **Whisper ASR** — the fallback when none of the above exist.

Subtitles make the whole job faster and more accurate than ASR, and they keep the
original line breaks. Turn downloading off with the checkbox if you never want a
network call.

## Hindi style

*Advanced options → Hindi style*:

| Style | What you get |
|---|---|
| **Everyday Hindi** (default) | Devanagari, but bookish NLLB wording swapped for words people actually say (प्रतीक्षा→इंतज़ार, सहायता→मदद, कृपया→प्लीज़) |
| Standard Hindi | the translator's raw output |
| **Hinglish (Roman)** | the same everyday Hindi written in Latin letters — the dub *and* the subtitle use it |

Example of the Hinglish output:

```
mujhe lagta hai ki koi hamari peeche aa raha hai.
to humein turant bhagane ki zaroorat hai.
bahut bahut shukriya.
```

## Timing

The progress panel counts elapsed time while it works, and the final line reports
`Finished in 4 m 12 s`. Every batch row also shows how long that episode took.

### OpenSubtitles notes

- A free API key gives roughly **5 downloads per day** and throttled searches; past that the
  API answers `406` and the log says so (`rate limit / daily quota reached`).
- Some ISPs block the **download** host (the API itself stays reachable). If the log says
  `download blocked by the ISP (returned a web page instead of a subtitle)`, use a VPN or
  download the `.srt` manually and load it in *Advanced options → Subtitle file*.
- Embedded subtitle tracks inside the mkv are always tried first, are instant, and cost
  nothing — for anime that usually means you never need the online lookup at all.
