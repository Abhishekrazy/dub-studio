"""
selftest.py -- verify the Audio8-TTS install end to end on this machine.

Checks, in order:
  1. environment (torch/CUDA/GPU, transformers, model files present)
  2. plain text-to-speech (English)
  3. a second supported language (Hindi -- newly added in the Realistic release)
  4. zero-shot voice cloning, using the English clip from step 2 as the reference

Writes WAVs to outputs\\selftest\\ and prints a summary. Exit code 0 = all passed.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

OUT = Path(__file__).parent / "outputs" / "selftest"


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}", flush=True)


def main() -> int:
    section("1. environment")
    import torch
    import transformers

    from audio8_core import MODEL_DIR, SAMPLE_RATE, get_engine

    print(f"python           {sys.version.split()[0]}")
    print(f"torch            {torch.__version__}  (cuda build: {torch.version.cuda})")
    print(f"transformers     {transformers.__version__}")
    print(f"cuda available   {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"gpu              {props.name}  {props.total_memory / 1e9:.1f} GB  sm_{props.major}{props.minor}")
    else:
        print("!! No CUDA GPU visible -- will run on CPU (very slow).")

    for f in ("config.json", "model.safetensors", "codec.pth", "tokenizer.json"):
        p = MODEL_DIR / f
        print(f"  {'OK ' if p.is_file() else 'MISSING'} {f:22} {p.stat().st_size / 1e6:8.1f} MB" if p.is_file() else f"  MISSING {f}")
        if not p.is_file():
            print(f"\nFAIL: {MODEL_DIR} is incomplete.")
            return 1

    OUT.mkdir(parents=True, exist_ok=True)
    engine = get_engine().load()

    failures = []

    section("2. text-to-speech (English)")
    t0 = time.time()
    res = engine.synthesize(
        "Welcome to Audio8 TTS. This voice was generated locally on your own computer.",
        temperature=0.8,
    )
    engine.save(res, OUT / "en_default.wav")
    print(f"audio {res.duration:.2f} s, generated in {res.elapsed:.1f} s (RTF {res.rtf:.2f})")
    print(f"saved {OUT / 'en_default.wav'}")
    if res.duration < 0.5:
        failures.append("English generation produced almost no audio")

    section("3. text-to-speech (Hindi)")
    t0 = time.time()
    res_hi = engine.synthesize(
        "नमस्ते, यह आवाज़ आपके कंप्यूटर पर ही बनाई गई है।",
        temperature=0.8,
    )
    engine.save(res_hi, OUT / "hi_default.wav")
    print(f"audio {res_hi.duration:.2f} s, generated in {res_hi.elapsed:.1f} s (RTF {res_hi.rtf:.2f})")
    print(f"saved {OUT / 'hi_default.wav'}")
    if res_hi.duration < 0.3:
        failures.append("Hindi generation produced almost no audio")

    section("4. zero-shot voice cloning (reference = step 2 output)")
    ref = OUT / "en_default.wav"
    ref_text = "Welcome to Audio8 TTS. This voice was generated locally on your own computer."
    res_clone = engine.synthesize(
        "This sentence should be spoken by the same voice that read the reference recording.",
        reference_audio=str(ref),
        reference_text=ref_text,
        temperature=0.8,
    )
    engine.save(res_clone, OUT / "en_clone.wav")
    print(f"audio {res_clone.duration:.2f} s, generated in {res_clone.elapsed:.1f} s (RTF {res_clone.rtf:.2f})")
    print(f"saved {OUT / 'en_clone.wav'}")
    if res_clone.duration < 0.5:
        failures.append("voice cloning produced almost no audio")

    section("summary")
    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        return 1
    print("ALL CHECKS PASSED")
    print(f"listen to the results in {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
