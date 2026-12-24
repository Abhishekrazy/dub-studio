# Voice-engine benchmark — VoxCPM2 vs XTTS-v2 vs Audio8 (Dec 24, 2026)

Run on the local RTX 5070 Ti 16 GB with `<root>/voxcpm-cache` and the
`.hindi` episode project `Mob.Psycho.100.S01E01...` (`Mob Psycho 100` S01E01).

## Method

- **4 real Hindi lines** from the project, across three speakers and three styles
  (narrative, exclamation, dialogue). Each engine received the same text and the
  same speaker reference clip (`references/S2.wav`, `S3.wav`, `S4.wav`) — not the
  per-line clip mode.
- **Generation**: fresh cache per engine; one VoxCPM2 / XTTS-v2 bridge warm-up
  per engine; times from `time.perf_counter()` around each `synthesize()` call.
  Load and generation are reported separately.
- **Intelligibility**: Whisper `openai/whisper-large-v3` transcribes each
  generated clip in Hindi after explicit resampling to mono 16 kHz (SciPy
  `resample_poly`). WER is word-level Levenshtein distance against the target
  `hi_text` after stripping punctuation and zero-width joiners.
- **Speaker similarity**: cosine of `microsoft/wavlm-base-plus-sv` x-vectors
  (the engine's own speaker embedder) between generated clip and target speaker
  reference. Both generated clips and references are explicitly converted to
  mono 16 kHz (SciPy `resample_poly`) before embedding. It is a useful relative
  check, not a trained verification score.
- **VRAM**: `nvidia-smi` memory-used sampled every ~0.35 s. Baseline was measured
  before engine load; peak delta is max minus baseline; post-close delta is a
  reading 3.5 s after `close()`. Ports 7871/7872 were probed afterward.
- **RTF here = generation seconds per generated audio second** (lower is faster).

Script: `scripts/benchmark_tts.py`. Raw report with per-line transcripts,
durations and metrics: `outputs/benchmark_tts/report_combined.json` (also copied
to `docs/benchmark-2026-12-24.json`).

> Measurement note: the first pass fed 44.1/48 kHz clips to Whisper without an
> explicit 16 kHz conversion; that is invalid input and produced repetition
> artifacts. The harness now explicitly resamples (and `WhisperASR` does too),
> and all numbers below come from the corrected pass.

## Results (4-line means)

| Engine | Load s | Gen s/line | Audio s/line | Sec compute / sec audio | **WER ↓** | **Speaker cosine ↑** | Peak VRAM Δ | After-close VRAM Δ | Close s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **VoxCPM2 2B** | 67.6 | **7.01** | **3.28** | 2.16 | **0.112** | **0.7606** | +6728 MB | +216 MB | 3.4 |
| XTTS-v2 | 63.3 | 10.47 | 7.19 | **1.09** | 0.289 | 0.7542 | +3171 MB | +490 MB | 2.0 |
| Audio8-TTS 0.6B | **30.9** | 20.10 | 4.71 | 3.72 | 0.354 | 0.7107 | +6096 MB | +317 MB | **0.4** |

Per-line WER:

| Line → speaker | VoxCPM2 | XTTS-v2 | Audio8 |
|---|---:|---:|---:|
| 4 → S2 (narrative) | **0.083** | 0.667 | 0.417 |
| 34 → S3 | 0.222 | 0.222 | 0.444 |
| 33 → S3 | 0.143 | 0.143 | 0.429 |
| 144 → S4 | **0.000** | 0.125 | 0.125 |

Per-line VoxCPM2 transcript examples (Whisper large-v3, Hindi):
- Line 4: “आराजक अंधकार में एक किरण प्रकाश की ओर इशारा करने के लिए।” (WER 0.08)
- Line 144: “मेरी मदद लोगों की मदद में जुड़ती है।” (exact, WER 0.00)

## Reading

- **VoxCPM2 wins intelligibility and speaker similarity** on this set. It is
  equal or better on every line's WER, cuts mean WER from 28.9% → 11.2% vs the
  previous default XTTS-v2, and edges XTTS on WavLM cosine (0.761 vs 0.754).
  Audio8 trails on both.
- **VoxCPM2 is faster per line** (7.0 s vs 10.5 s) and its clips are 3.3 s on
  average instead of 7.2 s, much closer to the original 2.6–4.1 s slots, so
  less time-stretch is needed.
- **Costs:** higher VRAM during load (~6.7 GB peak delta vs ~3.2 GB XTTS) and
  ~4 s longer cold load. XTTS is also faster in compute RTF (1.09 vs 2.16).
- **VRAM is released after use** in both: ports closed, bridge processes exited,
  and GPU reading after close returned to baseline within desktop noise. A
  separate engine-path run of `line_audio` with VoxCPM2 measured baseline
  1725 MB → peak 7752 MB → 1686 MB after finish (39 MB below baseline), with no
  bridge process left.

## Limitations / next benchmark

- Small sample: 4 lines from one anime episode, one run per line (per engine);
  no human MOS/listening test or multiple seeds. Whisper WER is a proxy and may
  under- or over-penalise accents; WavLM cosine is not a calibrated identity score.
- All references were Japanese source clips cloned to Hindi. The result supports
  switching the default to VoxCPM2 for this workflow; other languages, female
  low-pitched voices or English sources should be spot-checked.
- Audio8-TTS was slow on line 4 (47 s including model/generation warm-up); the
  mean is dominated by that cold/warm variance.

## Reproduce

```powershell
# stop other GPU-heavy apps first; VoxCPM2 needs ~6.7 GB free VRAM
.venv\Scripts\python.exe rust-app\scripts\benchmark_tts.py `
  --engines voxcpm,xtts,audio8 `
  --out J:\Audio8-TTS\outputs\benchmark_tts
```
