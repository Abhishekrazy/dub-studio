r"""
audio8_cli.py -- command-line text-to-speech / voice cloning with Audio8-TTS-Realistic-0.6b.

Examples
--------
  # basic text to speech (new voice each time)
  python audio8_cli.py -t "Hello there. This is Audio8 speaking."

  # zero-shot voice cloning from a reference recording + its exact transcript
  python audio8_cli.py -t "Time to test the clone." -r voices\me.wav -rt "Words spoken in the reference."

  # read text from a file, write a specific output path
  python audio8_cli.py -f script.txt -o outputs\narration.wav
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from audio8_core import (
    DEFAULT_MAX_NEW_TOKENS,
    OUTPUT_DIR,
    VOICE_DIR,
    get_engine,
    list_voices,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Audio8-TTS-Realistic-0.6b — local multilingual TTS with zero-shot voice cloning.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = p.add_argument_group("text to speak")
    src.add_argument("-t", "--text", help="text to synthesize")
    src.add_argument("-f", "--file", help="read text from a UTF-8 file instead")

    ref = p.add_argument_group("voice cloning (optional)")
    ref.add_argument("-r", "--reference", help="reference audio file (wav/flac/mp3)")
    ref.add_argument(
        "-rt",
        "--reference-text",
        help="exact transcript of the reference audio (required with -r)",
    )
    ref.add_argument("-v", "--voice", help="name of a file in the voices/ folder")

    out = p.add_argument_group("output")
    out.add_argument("-o", "--out", help="output .wav path (default: outputs/tts_<timestamp>.wav)")
    out.add_argument("--no-split", action="store_true", help="do not split long text into chunks")

    gen = p.add_argument_group("generation")
    gen.add_argument("--temperature", type=float, default=0.8)
    gen.add_argument("--top-p", type=float, default=0.95)
    gen.add_argument("--top-k", type=int, default=50)
    gen.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    gen.add_argument("--device", choices=["cuda", "cpu"], help="force a device")

    misc = p.add_argument_group("misc")
    misc.add_argument("--model-dir", help="override the model directory")
    misc.add_argument("--info", action="store_true", help="show configuration and exit")
    misc.add_argument("--list-voices", action="store_true", help="list reference recordings")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_voices:
        voices = list_voices()
        print(f"Reference recordings in {VOICE_DIR}:")
        for v in voices:
            print("  ", Path(v).name)
        if not voices:
            print("   (none yet - drop a clean 5-15 s recording there)")
        return 0

    if args.info:
        engine = get_engine(args.model_dir, args.device).load()
        info = engine.info()
        for k, v in info.items():
            print(f"{k:12} {v}")
        return 0

    text = args.text
    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    if not text or not text.strip():
        print("error: provide text with -t/--text or -f/--file (or use --info/--list-voices)", file=sys.stderr)
        return 2

    reference = args.reference
    if args.voice:
        candidate = VOICE_DIR / args.voice
        if not candidate.is_file():
            matches = [p for p in Path(VOICE_DIR).glob(f"*{args.voice}*") if p.is_file()]
            if not matches:
                print(f"error: no voice matching {args.voice!r} in {VOICE_DIR}", file=sys.stderr)
                return 2
            candidate = matches[0]
        reference = str(candidate)

    if reference and not args.reference_text:
        print("error: -rt/--reference-text is required with a reference voice "
              "(it must match the reference recording word for word)", file=sys.stderr)
        return 2

    engine = get_engine(args.model_dir, args.device)
    try:
        result = engine.synthesize(
            text,
            reference_audio=reference,
            reference_text=args.reference_text,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            split=not args.no_split,
        )
    except Exception as exc:  # noqa: BLE001 - report cleanly to the user
        print(f"error: {exc}", file=sys.stderr)
        return 1

    out_path = args.out or str(OUTPUT_DIR / f"tts_{__import__('time').strftime('%Y%m%d_%H%M%S')}.wav")
    engine.save(result, out_path)

    mode = "voice clone" if reference else "default voice"
    print("\n--- done ---")
    print(f"mode      {mode}")
    print(f"audio     {result.duration:.2f} s @ {result.sample_rate} Hz")
    print(f"chunks    {result.chunks}")
    print(f"frames    {result.frames}")
    print(f"time      {result.elapsed:.2f} s  (RTF {result.rtf:.2f})")
    print(f"saved     {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
