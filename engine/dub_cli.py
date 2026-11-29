"""
dub_cli.py -- automate Hindi dubbing of anime episodes.

Examples
--------
  # one episode, fully automatic (subtitles used if found, else Whisper ASR)
  python dub_cli.py "J:\\anime\\ep01.mkv"

  # two-phase: produce the Hindi script, edit it, then render the audio
  python dub_cli.py "J:\\anime\\ep01.mkv" --prepare-only
  python dub_cli.py "J:\\anime\\ep01.mkv" --render-only

  # every episode in a folder, with an explicit subtitle file
  python dub_cli.py --batch "J:\\anime\\*.mkv" --subs "J:\\anime\\ep01.ass"

  # tweak quality / speed
  python dub_cli.py ep01.mkv --mt-model facebook/nllb-200-1.3B --demucs-model htdemucs_ft
"""

from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dub.config import DUB_ROOT, Settings
from dub.pipeline import Dubber


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Automated anime dubbing to Hindi (Audio8 TTS + Demucs + NLLB).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("video", nargs="?", help="episode file (.mkv/.mp4)")
    p.add_argument("--batch", help="glob of episodes to process sequentially, e.g. \"J:\\anime\\*.mkv\"")

    g = p.add_argument_group("input")
    g.add_argument("--subs", help="subtitle file to use instead of ASR (default: auto-detect sidecar)")
    g.add_argument("--source-lang", help="force source language code (ja/en/zh/ko/...) instead of auto-detect")
    g.add_argument("--audio-track", type=int,
                   help="which audio track to dub, 0-based (default: auto — prefers the Japanese track)")
    g.add_argument("--work-dir", help="working directory (default: J:\\Audio8-TTS\\dub_output\\<episode>)")

    g = p.add_argument_group("phases")
    g.add_argument("--prepare-only", action="store_true", help="stop after text+translation (editable project.json + .hi.srt)")
    g.add_argument("--render-only", action="store_true", help="reuse project.json and only generate audio + video")
    g.add_argument("--rediarize", action="store_true",
                   help="reuse project.json, redo only speaker assignment + reference clips "
                        "(fast way to retune --speakers)")
    g.add_argument("--reemotion", action="store_true",
                   help="reuse project.json, redo only emotion tags + per-emotion voice clips")
    g.add_argument("--out", help="output video path")

    g = p.add_argument_group("quality")
    g.add_argument("--diarizer", choices=["auto", "sherpa", "pyannote", "wavlm"], default="auto",
                   help="speaker diarization backend: sherpa = pyannote segmentation-3.0 (ONNX, "
                        "ungated), pyannote = pyannote.audio 3.1 (needs gated model access), "
                        "wavlm = in-house fallback")
    g.add_argument("--diar-threshold", type=float, default=0.65,
                   help="diarization clustering threshold: higher = fewer, larger speaker clusters")
    g.add_argument("--speakers", type=int,
                   help="exact number of characters/voices to separate (recommended for anime); "
                        "omit to auto-detect up to 8")
    g.add_argument("--no-separation", action="store_true", help="skip demucs; keep original audio as background")
    g.add_argument("--demucs-model", default="htdemucs",
                   help="htdemucs (default, balanced) | htdemucs_ft (slower; can collapse the bed "
                        "on dialogue-heavy anime)")
    g.add_argument("--mt-model", default="facebook/nllb-200-distilled-600M",
                   help="translator: facebook/nllb-200-distilled-600M (default), "
                        "facebook/nllb-200-1.3B, indic-trans2, best-of-both, "
                        "or hy-mt3 / hy-mt3-1.8b / hy-mt3-7b (Tencent Hy-MT3, 102 languages)")
    g.add_argument("--no-fit", action="store_true", help="do not time-stretch speech to the original timings")
    g.add_argument("--limit", type=float,
                   help="only dub this many seconds (quick preview before a full render)")
    g.add_argument("--offset", type=float, default=0.0,
                   help="start the preview at this many seconds into the episode")
    g.add_argument("--emotion", action="store_true", help="analyse arousal and vary rate/temperature per line")
    g.add_argument("--speech-speed", type=float, default=1.20,
                   help="fixed global speed-up (ignored when --auto-speed is on)")
    g.add_argument("--auto-speed", action="store_true", default=True,
                   help="derive the global speed from this episode's median Hindi/slot ratio (default)")
    g.add_argument("--no-auto-speed", dest="auto_speed", action="store_false",
                   help="use --speech-speed instead of the adaptive value")
    g.add_argument("--align", choices=["auto", "center", "start"], default="auto",
                   help="how to place lines that cannot fill their slot "
                        "(auto=centre them so they do not end early)")
    g.add_argument("--temperature", type=float, default=0.75, help="TTS sampling temperature")
    g.add_argument("--bg-gain", type=float, default=1.0, help="background music/SFX level")
    g.add_argument("--duck-db", type=float, default=0.0,
                   help="lower the music by this many dB under dialogue (0 disables)")
    g.add_argument("--no-normalize", dest="normalize", action="store_false",
                   help="do not level each generated line to a common loudness")
    g.add_argument("--match-source", dest="match_source", action="store_true", default=True,
                   help="match the dub's voice and music levels to the source episode's own dB "
                        "(default)")
    g.add_argument("--no-match-source", dest="match_source", action="store_false",
                   help="use fixed internal levels instead of the source's")
    g.add_argument("--loudnorm", dest="loudnorm", action="store_true", default=False,
                   help="apply an EBU R128 pass (-16 LUFS). Off by default: it raises music above "
                        "the source level")
    g.add_argument("--no-loudnorm", dest="loudnorm", action="store_false")
    g.add_argument("--ref-mode", choices=["line", "auto", "speaker"], default="line",
                   help="'line' clones each line from its own original audio (best voice matching); "
                        "'auto' keeps one voice per character but re-clones mismatches; "
                        "'speaker' always one clip per character (most consistent)")
    g.add_argument("--ref-sim", type=float, default=0.55,
                   help="minimum speaker similarity for an emotion voice clip to be used "
                        "(higher = stricter, fewer wrong-voice surprises)")
    g.add_argument("--voice-guard", type=float, default=0.40,
                   help="after cloning, re-do the line with the main voice if the result drifts "
                        "below this speaker similarity (0 disables)")
    g.add_argument("--speech-gain", type=float, default=1.0, help="dubbed speech level")

    g.add_argument("--cleanup", action="store_true",
                   help="delete heavy intermediates after a successful render (keeps script, "
                        "references and final video)")
    g.add_argument("--cleanup-only", action="store_true",
                   help="only remove intermediates for this episode, then exit")
    g.add_argument("--purge-references", action="store_true",
                   help="with --cleanup, also delete the reference voice clips")

    g = p.add_argument_group("runtime")
    g.add_argument("--list-voices", action="store_true", help="(unused) placeholder")
    return p


def settings_from_args(args) -> Settings:
    kw = {
        "separator": "none" if args.no_separation else "demucs",
        "demucs_model": args.demucs_model,
        "mt_model": args.mt_model,
        "fit_timing": not args.no_fit,
        "limit": args.limit,
        "offset": args.offset,
        "use_emotion": bool(args.emotion),
        "temperature": args.temperature,
        "tts_temperature": args.temperature,
        "speech_speed": args.speech_speed,
        "auto_speed": args.auto_speed,
        "align": args.align,
        "bg_gain": args.bg_gain,
        "speech_gain": args.speech_gain,
        "duck_db": args.duck_db,
        "normalize_audio": args.normalize,
        "final_loudnorm": args.loudnorm,
        "match_source_levels": args.match_source,
        "ref_min_similarity": args.ref_sim,
        "voice_guard": args.voice_guard,
        "ref_mode": args.ref_mode,
        "diarizer": args.diarizer,
        "diar_threshold": args.diar_threshold,
        "source_lang": args.source_lang,
        "audio_track": args.audio_track,
    }
    if args.speakers:
        kw["speakers"] = args.speakers
    return Settings(**kw)


def process_one(video: Path, args) -> dict:
    t0 = time.time()
    settings = settings_from_args(args)
    dubber = Dubber(video, settings=settings, work_root=args.work_dir, subtitle=args.subs)
    print(f"\n{'='*72}\n{time.strftime('%H:%M:%S')}  {video.name}\n{'='*72}", flush=True)

    if args.cleanup_only:
        before = dubber.work_usage()
        result = dubber.cleanup(keep_references=not args.purge_references)
        print(f"freed {result['freed_mb']:.1f} MB from {dubber.work}")
        return {"video": str(video), "output": f"freed {result['freed_mb']:.1f} MB",
                "min": (time.time() - t0) / 60}

    if args.render_only:
        if not dubber.project_path.is_file():
            raise SystemExit(f"no project.json in {dubber.work}; run with --prepare-only first")
        dubber.load_project()
        final = dubber.render(output=args.out)
        return {"video": str(video), "output": str(final), "min": (time.time() - t0) / 60}

    if args.reemotion:
        if not dubber.project_path.is_file():
            raise SystemExit(f"no project.json in {dubber.work}; run with --prepare-only first")
        dubber.load_project()
        dubber.ensure_stems()
        dubber.analyze_emotion()
        dubber.build_references()
        dubber.save_project()
        return {"video": str(video), "project": str(dubber.project_path), "min": (time.time() - t0) / 60}

    if args.rediarize:
        if not dubber.project_path.is_file():
            raise SystemExit(f"no project.json in {dubber.work}; run with --prepare-only first")
        dubber.load_project()
        dubber.ensure_stems()
        dubber.diarize()
        dubber.build_references()
        dubber.save_project()
        return {"video": str(video), "project": str(dubber.project_path), "min": (time.time() - t0) / 60}

    dubber.prepare()
    if args.prepare_only:
        return {"video": str(video), "project": str(dubber.project_path), "min": (time.time() - t0) / 60}

    final = dubber.render(output=args.out)
    if args.cleanup:
        dubber.cleanup(keep_references=not args.purge_references)
    return {"video": str(video), "output": str(final), "min": (time.time() - t0) / 60}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    videos: list[Path] = []
    if args.batch:
        videos = [Path(p) for p in sorted(glob.glob(args.batch))]
        if not videos:
            print(f"error: no files matched {args.batch}", file=sys.stderr)
            return 2
    elif args.video:
        videos = [Path(args.video)]
    else:
        print("error: give a video file or --batch <glob>", file=sys.stderr)
        return 2

    print(f"dubbing {len(videos)} file(s) into Hindi -> {DUB_ROOT}")
    results, failed = [], 0
    for video in videos:
        try:
            results.append(process_one(video, args))
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"\nFAILED {video.name}: {type(exc).__name__}: {exc}", file=sys.stderr)

    print(f"\n{'='*72}\ndone: {len(results)} ok, {failed} failed")
    for r in results:
        print(f"  {Path(r['video']).name} -> {r.get('output') or r.get('project')}  ({r['min']:.1f} min)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
