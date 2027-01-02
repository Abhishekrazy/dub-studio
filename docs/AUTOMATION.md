# Automatic Dubbing — model research & v0.3.32 automation

Focus: **dubbing only** (voice cast, translation fit, emotional/pitch-matched speech and final mix); no lip-sync animation in this scope.

## 1. Model research (checked December 30, 2026)

| Model | Size / fit | Language + expression control | License | Decision |
|---|---|---|---|---|
| **VoxCPM2** ([HF](https://huggingface.co/openbmb/VoxCPM2) · [repo](https://github.com/OpenBMB/VoxCPM)) | 2B, ~5.7 GB peak measured, ~6.7 GB incl. runtime, 48 kHz | 30 languages incl. Hindi + Japanese; **Controllable Voice Cloning** via a natural-language style prefix in parentheses; voice design; reference-only cloning | Apache-2.0 | **Already installed; used for automatic style/emotion matching.** |
| **Fish Audio S2-Pro** ([HF](https://huggingface.co/fishaudio/s2-pro)) | Slow AR 4B + Fast 400M; SGLang engine | 80+ languages incl. Hindi (not a top-tier language); inline `[tag]` prosody/emotion control, e.g. `[angry]`, `[pitch up]`, `[whisper]` | Fish Audio **Research License — non-commercial**, gated | Not integrated: non-commercial license + 4B/SGLang stack + uncertain Hindi quality. |
| **Fish Audio Drama 3** ([HF](https://huggingface.co/fishaudio/drama-3)) | 35B MoE, 3B active, FP8; SGLang-Omni / vLLM-Omni | Multi-speaker, voice clone, natural-language/event tags, emotion | Fish Audio Community License | Not integrated: far above 16 GB consumer GPU. |
| **Mistral Voxtral-4B-TTS-2603** ([HF](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603)) | 4B BF16, single GPU ≥16 GB per card, vLLM-Omni | 9 languages incl. **Hindi**; expressive prosody/emotional range; 20 preset voices + voice adaptation | **CC-BY-NC-4.0** non-commercial, gated | Not integrated: needs ≥16 GB VRAM alone and non-commercial license. |
| **Qwen3-TTS 1.7B VoiceDesign** ([HF](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign)) | 1.7B | Strong natural-language timbre/emotion/prosody control | Apache-2.0 | Not chosen: only 10 major languages (Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian) — **no Hindi**. |
| **IndicParler-TTS** ([HF](https://huggingface.co/ai4bharat/indic-parler-tts)) | — | Indian languages / descriptive prompts | — | Could not verify: model card requires gated access (HTTP 401). Candidate to test if access is granted. |
| **ZONOS3-Mini** ([HF](https://huggingface.co/Zyphra/ZONOS3-Mini)) | 100M active, Apache-2.0, 43 languages incl. Hindi | Voice cloning + prompt emotion/pace control | Apache-2.0 | Future candidate; card requires Transformers from source (riskier stack than VoxCPM2). |
| **XTTS-v2 / Audio8-TTS / Chatterbox / IndicF5** | old baseline | — | — | Benchmarked VoxCPM2 ahead of XTTS/Audio8 on our 4-line Hindi set (WER 11.2% vs 28.9% / 35.4%). |

**Bottom line:** no openly-licensed 16 GB-friendly model was a clear step above VoxCPM2 for Hindi + expressive cloning. VoxCPM2 already exposes controllable style cloning; the missing pieces were orchestration, deterministic pitch matching and a voice-identity check. These are now built into the software.

## 2. What v0.3.32 does automatically

### One-click Auto-Dub
- **Top menubar → Auto-Dub** (or **Stage 5 → Auto-Dub Episode**), plus MCP tool `auto_dub`.
- Smart pruning: reuses existing stems, lines, speakers, references and any existing Hindi translations. Runs only missing stages:
  `probe → separate → extract/timing → diarize → analyze_emotion → refs (only if missing) → translate (only missing lines) → render (dub + mix + mux)`.
- Smart mode also selects **VoxCPM2** when it is installed (needed for emotion style directives, and our Hindi benchmark winner); an explicit `settings.voice_engine` override is applied afterwards.
- **Failure handling:** a skipped line now includes its actual reason in the progress line (`skipped #11: <error>`). Three consecutive line failures abort with a clear error instead of silently marking the whole episode skipped. The XTTS bridge now launches through the XTTS venv's real base interpreter with a clean isolated env, avoiding `No Python at …` launcher failures when Rust launches the engine. Hy-MT3 loads from a validated local snapshot first (fixes transient `Unrecognized model in tencent/Hy-MT3-1.8B` Hub-resolution errors); if it still fails during Auto-Dub, translation falls back to NLLB and logs that gender-aware forms are unavailable instead of aborting.
- **Hy-MT3 lookup hardening (v0.3.37):** the local snapshot resolver now reads the cache's `refs/main` revision directly, retries transient config reads and model-weight checks, and records the exact rejection reason. If the loader still has to fall back to NLLB, that snapshot-check reason is included in the full warning banner. A fresh cache with no validated snapshot still uses the normal Hugging Face download path.
- **Full error/warning banner (v0.3.36):** engine `error` events and non-fatal `warning` events (for example the Hy-MT3 → NLLB translation fallback) now appear in a dismissible, full-width alert directly below the 7-step task bar. The message is wrapped monospace text in a scrollable box, and **Copy error** copies the complete text in one click (it shows `Copied ✓`). Warnings do not stop the running job; the top progress pill changes to `Warning — see banner`. Starting a new operation clears the old banner, and **Dismiss** hides it without clearing the log.
- Persists after every stage, closes/unloads each stage's model before the next stage and releases the TTS bridge after render. Failures stop with an explicit `Auto-Dub failed at <stage>: ...` error.

### Emotion / style matching
- `use_emotion` now defaults **True**. Each line is tagged by the audeering dimensional model (`angry`, `happy`, `sad`, `excited`, `scared`, `calm`, etc.).
- For VoxCPM2, `dub.emotions.style_prompt_for(emotion)` maps the tag to an English controllable-cloning directive inside parentheses, e.g. `(angry, forceful, loud and intense tone)` or `(cheerful, smiling, happy tone, slightly faster)`.
- **Style stability guard:** if a styled line runs far beyond its slot (e.g. 18.1 s for a 3.7 s line in our test), Auto-Dub retries that line without the style directive, and uses the neutral clip if shorter.
- Other engines still use their emotion reference clips + temperature/rate nudges as before.
- Toggle: `style_match` / `use_emotion` in project settings.

### Pitch matching
- `pitch_match` defaults **True**. Uses ffmpeg `rubberband=pitch=<ratio>:formant=preserved` (bundled ffmpeg has it): changes pitch while preserving duration and formants.
- Target pitch is measured from the **original actor's actual line** in `vocals_44k.wav` (so emotional high/low deliveries are preserved); falls back to the speaker reference if the line is unavailable.
- Generated clip F0 is measured across 40 ms autocorrelation frames; if the difference is ≥0.3 semitone, it is shifted up/down, **capped at ±3 semitones** (`pitch_match_max_semitones`) to avoid chipmunk/robotic results.
- Pitch matching also runs for auto-shortened (rewording) candidates and single-line previews.
- Per-line fields stored in `project.json`: `pitch_target_f0`, `pitch_gen_f0`, `pitch_shift`.

### Voice-cloning check & retry
- `clone_check` defaults **True**. Every newly synthesised line is embedded with the same WavLM x-vector model (`wavlm-base-plus-sv`) and compared with the speaker's reference anchor.
- Below `clone_check_threshold` (default **0.50** cosine): retry once with the speaker's main reference and **neutral style**; keep the retry if similarity improves; if still low, persist `voice_sim` and mark `method` with `+low_voice(<score>)` and log a warning for review.
- Stored per line: `voice_sim`; Stage 5 status shows the voice-match/pitch/style info on hover (red status if below 0.50).

### Voice engine benchmark context (v0.3.29, same project)
4 real Mob Psycho lines, RTX 5070 Ti: VoxCPM2 WER **11.2%**, speaker cosine **0.761**, 7.0 s/line; XTTS-v2 28.9%, 0.754, 10.5 s; Audio8 35.4%, 0.711, 20.1 s. Details: [BENCHMARK.md](BENCHMARK.md).

### Gender-aware translation + review/redub (v0.3.34)

- Auto-Dub now opens an options dialog: **Translate & Review First** stops after
  preparation (including emotion/translation) and jumps to Stage 4; **Auto-Dub Now**
  voices the current translations; optional **Re-translate ALL lines with
  gender-aware Hy-MT3 1.8B** (warns before overwriting Hindi edits). Re-running
  Auto-Dub after editing only re-voices changed translations (cache invalidation
  by `gen_text`), then remixes/muxes.
- Smart mode selects Hy-MT3 1.8B when cached (default in Settings when present).
  `dub/gender.py` + `HyMT3Translator.translate_batch_contextual()` include speaker
  gender and listener/addressee gender in the prompt. First-person Hindi agrees
  with speaker; second-person agrees with listener. Unknown gender asks for neutral
  wording. NLLB remains but cannot follow gender prompts.
- Speaker gender comes from Stage 3 (voice-based guess, editable). Listener gender:
  per-line override `to: Auto / Male / Female` in Stage 4 (`listener_gender` saved
  in project), otherwise auto-inferred from the nearest different speaker before or
  after the line.
- Probe: female speaker → “मैं थकी हुई थी और अब खुश हूँ”, male → “मैं थका हुआ था”;
  female listener → “तुम देर से आई हो”, male → “तुम देर से आए हो”. Wrong metadata
  will produce wrong agreement, so check Stage 3 genders before retranslating.
- Stage 4 **Save & Re-dub** sends `update_segment` with `redub:true`: saves edited
  Hindi/English/listener-gender, runs `op_line_audio` with style + pitch matching
  and updates the line clip. Stage 4 header **Re-Translate All (Gender-Aware)**
  runs `retranslate` with Hy-MT3 and listener/speaker context; single-line
  `translate_segment` also uses the contextual prompt when Hy-MT3 is available.
- Integrated test on 10 Ron Clark lines: S2 line 5 (female speaker metadata) →
  “सी.जे. कहती हैं कि मैं सीख नहीं पाती…”, S5 line 11 → “तुम जानती हो… मैं बहुत
  भूलने वाली हूँ…”. This also revealed S5 (Mr. Clark) was auto-labelled female by
  pitch; correct speaker gender in Stage 3 before retranslating that character.
- `Save & Re-dub` backend test on disposable S3 line 33: new Hindi text saved,
  fresh XTTS clip generated with pitch shift −3 st, events `segment-updated` →
  `line-audio` → `done`.

## 3. Auto-Dub test transcript (4-line disposable copy, v0.3.32 code)

Command: `engine.py --job` with `{"op":"auto_dub","project":"_auto_test","skip_mux":true,"smart":true}` on a copy containing Mob Psycho lines 4, 33, 34, 144 + hard-linked stems; original untouched.

- Emotion model tagged: `angry ×2, curious ×1, surprised ×1` (method=model).
- Style guard: line #4 styled run **18.1 s** for a 3.7 s slot → neutral retry **3.8 s** ✓.
- Voice clone check: **0 re-clone retries, 0 below 0.50**; cosine 0.576 / 0.708 / 0.720 / 0.955.
- Pitch match: **3 lines shifted**, mean **2.68 semitones** (capped ±3); e.g. line 144 raw F0 179.8 Hz → shifted 159.5 Hz, target 159.8 Hz.
- Style prompts actually sent: curious, surprised, angry, angry; line #4 fell back to natural.
- Auto mix + final cleanup completed (`dub_mix.wav`); models released after each stage. `AUTO_EXIT=0`.
- Whisper WER on the auto clips: 0.083 (#4), 0.429 (#33 surprised), 0.333 (#34 angry), 0.000 (#144) — mean **0.211** vs 0.112 for the earlier plain VoxCPM2 baseline. **Style directives add expression but can cost intelligibility**; the style guard only catches runaway duration, not mild word errors. Keep `style_match` enabled for expressive characters, disable per project for maximum clarity.

## 4. What to automate next (dubbing only, priority order)

1. **Context-aware translation + glossary (highest impact).** Translate dialogue in scene chunks with preceding/following lines, a per-episode glossary (names, places, honorifics, recurring terms), per-character register/pronouns, and Hindi length hints so lines fit slots without reword. Add a review pass with back-translation/confidence flags.
2. **Better speaker/cast automation.** Auto-suggest merges when two speaker IDs share a face group OR high WavLM/ECAPA voice similarity; auto-assign each character's face; one-click accept all high-confidence suggestions. Today merging is manual and 3/11 Mob speakers still need a face.
3. **Automatic QA + selective re-dub.** Store WER/confidence and speaker similarity per line; automatically try 1–2 alternative style/temperature/seed variants for low-confidence lines and keep the best-scoring take (multi-take best-of-N). Human review queue shows only flagged lines.
4. **Per-character voice locking / LoRA.** VoxCPM2 supports LoRA/SFT with small data; fine-tune one adapter per main character from clean dialogue/reference audio to stabilise timbre and emotion. Start with the 3–5 most frequent roles.
5. **Overlapping dialogue handling.** Use target-speaker separation / diarization-aware extraction so two simultaneous speakers get separate voices; currently one voice wins per segment.
6. **Translation→dubbing length predictor.** Learn per-speaker speaking rate and rewrite/translate to a budgeted syllable count; our current `fit_by_rewording` only trims filler words reactively.
7. **Batch season workflow with resume.** Extend Auto-Dub per episode into a queue with skip-completed, retry-failed, pause/resume and per-episode JSON progress/logs; keep previous completed episodes untouched.
8. **Optional human-review UI.** Add a QA column in Stage 5 with `voice_sim`, pitch delta and style tag; filters "low voice match", "overrun", "untranslated"; bulk review/approve.
9. **Better TTS if licenses allow later.** Evaluate ZONOS3-Mini (Apache, Hindi) and IndicParler after gated access; Fish S2-Pro/Voxtral only if a commercial license and bigger GPU are acceptable.

## 5. Toggles (project.json `settings`)
| Setting | Default | Meaning |
|---|---|---|
| `voice_engine` | `voxcpm` when installed | VoxCPM2 is the only engine currently using style prompts. |
| `use_emotion` | `true` | Tag lines + use emotion references/params/style. |
| `style_match` | `true` | Send VoxCPM2 emotion directives. Disable for pure neutral clarity. |
| `pitch_match` | `true` | Automatic rubberband pitch match to actor's line pitch. |
| `pitch_match_max_semitones` | `3.0` | Max pitch correction. |
| `clone_check` | `true` | WavLM voice-consistency check + one retry. |
| `clone_check_threshold` | `0.50` | Retry/flag below this cosine. |

Update them with the `project_meta` op or directly in project settings.
