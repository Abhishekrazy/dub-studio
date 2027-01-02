"""Headless dubbing engine — one JSON-speaking process, no UI, no server.

    python engine.py --job <spec.json>     run a job described by JSON
    python engine.py --job -               self check, prints one line

Every message on stdout is one JSON object:
    {"type":"start","video":"..."}                     job began
    {"type":"stage","i":2,"n":7,"msg":"extracting text"} pipeline stage
    {"type":"line","i":41,"n":345,"msg":"S2 text"}      one spoken line
    {"type":"done","output":"...\\x.mkv"}               finished
    {"type":"error","msg":"..."}                       failed
    {"type":"models","models":[...]}                   inventory answer
    {"type":"script","lines":[...]}                    script answer
    {"type":"episodes","items":[...]}                  project list
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

try:  # always speak UTF-8, whatever console started us
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# The engine lives in <data-root>/engine/ in the repo layout, so its own folder
# is not the data root. dub.config owns that decision (AUDIO8_ROOT, else the
# nearest folder with .venv/hf-cache); everything here follows it so the UI and
# the pipeline can never disagree about where a project is.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dub.config import DUB_ROOT, OUTPUT_ROOT as DUBBED_ROOT, ROOT  # noqa: E402

VOICES_ROOT = ROOT / "voices"


def _list_global_voices() -> list[dict]:
    """List reusable voice profiles saved in J:\\Audio8-TTS\\voices."""
    VOICES_ROOT.mkdir(parents=True, exist_ok=True)
    meta_file = VOICES_ROOT / "voices_meta.json"
    meta = {}
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            meta = {}
    items = []
    for ext in ("*.wav", "*.mp3", "*.flac"):
        for f in sorted(VOICES_ROOT.glob(ext)):
            info = meta.get(f.name) or {}
            items.append({
                "file": f.name,
                "name": info.get("name") or f.stem,
                "gender": info.get("gender") or "unknown",
                "path": str(f),
            })
    return items


def emit(**fields) -> None:
    fields.setdefault("t", round(time.time(), 3))
    print(json.dumps(fields, ensure_ascii=False), flush=True)


# --------------------------------------------------------------------- ops
def op_episodes(_spec: dict) -> int:
    items = []
    if DUB_ROOT.is_dir():
        for proj in sorted(DUB_ROOT.glob("*/project.json")):
            try:
                data = json.loads(proj.read_text(encoding="utf-8"))
                items.append({
                    "id": proj.parent.name,
                    "name": data.get("video_name") or proj.parent.name,
                    "lines": len(data.get("segments") or []),
                    "video": data.get("video") or "",
                })
            except Exception:  # noqa: BLE001
                continue
    emit(type="episodes", items=items)
    return 0


def op_script(spec: dict) -> int:
    project = spec.get("project") or ""
    proj_dir = DUB_ROOT / project
    proj = proj_dir / "project.json"
    if not proj.is_file():
        emit(type="error", msg=f"no such project: {project}")
        return 1
    data = json.loads(proj.read_text(encoding="utf-8"))
    lines = []
    max_end = 0.0
    for seg in data.get("segments") or []:
        start = float(seg.get("start") or 0)
        end = float(seg.get("end") or 0)
        if end > max_end:
            max_end = end
        dub_audio = seg.get("gen_path") or seg.get("clip") or ""
        lines.append({
            "id": seg.get("id"),
            "time": f"{start:.1f}-{end:.1f}s",
            "start": round(start, 3),
            "end": round(end, 3),
            "dub_start": round(float(seg["dub_start"]), 3) if seg.get("dub_start") is not None else None,
            "layer": int(seg.get("layer") or 0),
            "speaker": seg.get("speaker") or "",
            "src": seg.get("src_text") or seg.get("text") or "",
            "hindi": seg.get("hi_text") or "",
            "english": seg.get("en_text") or seg.get("english") or "",
            "src_audio": seg.get("src_clip") or "",
            "dub_audio": dub_audio,
            "raw_gen_path": seg.get("raw_gen_path") or "",
            "gen_dur": round(float(seg.get("gen_dur") or 0.0), 3),
            "fit_factor": round(float(seg.get("fit_factor") or 1.0), 3),
            "speed": round(float(seg.get("speed") or 1.0), 3),
            "emotion": seg.get("emotion") or "neutral",
            "reviewed": bool(seg.get("reviewed")),
            "status": seg.get("status") or "",
            "voice_sim": round(float(seg.get("voice_sim") or 0.0), 3),
            "pitch_shift": round(float(seg.get("pitch_shift") or 0.0), 2),
            "style_prompt": seg.get("style_prompt") or "",
            "listener_gender": seg.get("listener_gender") or "",
        })
    video = data.get("video") or ""
    dubbed = ""
    if video:
        for ext in (".hindi.mkv", ".hindi.mp4", ".hindi.mov"):
            cand = DUBBED_ROOT / f"{Path(video).stem}{ext}"
            if cand.is_file():
                dubbed = str(cand)
                break
    duration = float(data.get("duration") or 0) or max_end
    speakers = sorted((data.get("speakers") or {}).keys())

    def _opt(name: str) -> str:
        p = proj_dir / name
        return str(p) if p.is_file() else ""

    waveform: list[float] = []
    tl_npz = proj_dir / "timeline.npz"
    if tl_npz.is_file():
        try:
            import numpy as np
            npz = np.load(str(tl_npz))
            env = npz["env"].astype(float)
            if env.size > 0:
                bins = min(600, env.size)
                step = max(1, env.size // bins)
                trimmed = env[: (env.size // step) * step].reshape(-1, step).max(axis=1)
                peak = float(trimmed.max()) or 1.0
                waveform = [round(float(x / peak), 3) for x in trimmed]
        except Exception:  # noqa: BLE001
            pass

    stages_done = []
    if _opt("source_44k_stereo.wav") or _opt("source_16k.wav") or _opt("original_44k.wav"):
        stages_done.append("probe")
    if _opt("background_44k.wav") or _opt("vocals_44k.wav"):
        stages_done.append("separate")
    if lines:
        stages_done.append("extract")
    if data.get("speakers"):
        stages_done.append("diarize")
        if any((v or {}).get("reference") for v in (data.get("speakers") or {}).values()):
            stages_done.append("refs")
    if any((l.get("hindi") or "").strip() for l in lines):
        stages_done.append("translate")
    if _opt("dub_mix.wav"):
        stages_done.append("dubmix")
    if dubbed:
        stages_done.append("mux")

    emit(
        type="script",
        project=project,
        lines=lines,
        deleted_lines=[
            {
                "id": seg.get("id"),
                "time": f"{float(seg.get('start') or 0):.1f}-{float(seg.get('end') or 0):.1f}s",
                "start": round(float(seg.get("start") or 0), 3),
                "end": round(float(seg.get("end") or 0), 3),
                "speaker": seg.get("speaker") or "",
                "src": seg.get("src_text") or seg.get("text") or "",
                "hindi": seg.get("hi_text") or "",
                "english": seg.get("en_text") or seg.get("english") or "",
            }
            for seg in (data.get("deleted_segments") or [])
        ],
        duration=round(duration, 3),
        speakers=speakers,
        speakers_info=data.get("speakers") or {},
        voices=_list_global_voices(),
        language=data.get("language") or "auto",
        settings=data.get("settings") or {},
        stages_done=stages_done,
        video=video,
        dub_video=dubbed,
        bg_audio=_opt("background_44k.wav"),
        vocals_audio=_opt("vocals_44k.wav"),
        source_audio=_opt("source_44k_stereo.wav"),
        dub_mix=_opt("dub_mix.wav"),
        waveform=waveform,
        muted_layers=data.get("muted_layers") or [],
    )
    return 0


def op_models(_spec: dict) -> int:
    from dub import models_setup

    rows = []
    for r in models_setup.status():
        rows.append({
            "label": r["label"],
            "size_gb": r.get("on_disk_gb") if r.get("present") else r.get("estimate_gb"),
            "present": r.get("present"),
            "required": r.get("required"),
        })
    emit(type="models", models=rows)
    return 0


def op_download(_spec: dict) -> int:
    """Download every missing model, streaming progress."""
    from dub import models_setup

    missing = [r for r in models_setup.status() if not r["present"]]

    def on_progress(label, pct):
        emit(type="line", i=int(pct), n=100, msg=label)

    for i, row in enumerate(missing, 1):
        emit(type="stage", i=i, n=len(missing), msg=f"downloading {row['label']}")
        try:
            models_setup.download([row["label"]], on_progress=on_progress)
        except Exception as exc:  # noqa: BLE001
            emit(type="error", msg=f"{row['label']}: {exc}")
    emit(type="done", output="")
    return 0


def op_dub(spec: dict) -> int:
    from dub.config import Settings
    from dub.pipeline import Dubber

    settings = Settings()
    for key, value in (spec.get("settings") or {}).items():
        if hasattr(settings, key) and value not in (None, ""):
            try:
                setattr(settings, key, value)
            except Exception:  # noqa: BLE001
                pass

    emit(type="start", video=spec.get("video"))

    def on_event(kind, i, n, msg):
        emit(type=kind, i=i, n=n, msg=msg)

    video = spec["video"]
    limit = float(spec.get("preview_seconds") or 0)
    dubber = Dubber(video, settings, subtitle=spec.get("subtitle"))
    dubber.prepare(on_event=on_event)
    if limit > 0:
        keep = [s for s in dubber.segments if float(getattr(s, "start", 0) or 0) <= limit]
        if keep:
            emit(type="line", i=0, n=len(keep),
                 msg=f"preview: first {limit:.0f}s ({len(keep)} of {len(dubber.segments)} lines)")
            dubber.segments = keep
    output = dubber.render(output=spec.get("output"),
                           keep_work=bool(spec.get("keep_work", True)),
                           on_event=on_event)
    emit(type="done", output=str(output))
    return 0



def op_auto_dub(spec: dict) -> int:
    """One-click smart Auto-Dub for an EXISTING project.

    Reuses everything already done (stems, transcript, speakers, references,
    existing Hindi translations) and only runs missing stages, then renders with
    automatic emotion style, pitch matching and voice-clone verification on.
    """
    import time as _time

    project = spec.get("project") or ""
    if not project:
        emit(type="error", msg="auto_dub needs a project")
        return 1
    dubber, _data = _dubber_for(project)
    if spec.get("smart", True):
        from dub.config import voxcpm_ready

        for k, v in {
            "use_emotion": True,
            "pitch_match": True,
            "style_match": True,
            "clone_check": True,
        }.items():
            setattr(dubber.settings, k, v)
        # Auto-Dub uses the best installed engine: VoxCPM2 is required for emotion
        # style directives and is faster/clearer than XTTS on our Hindi benchmark.
        if voxcpm_ready():
            dubber.settings.voice_engine = "voxcpm"
        if (ROOT / "hf-cache" / "hub" / "models--tencent--Hy-MT3-1.8B").is_dir():
            dubber.settings.mt_model = "hy-mt3-1.8b"
            dubber.settings.gender_aware = True
    for k, v in (spec.get("settings") or {}).items():
        if hasattr(dubber.settings, k) and v not in (None, ""):
            try:
                setattr(dubber.settings, k, v)
            except Exception:  # noqa: BLE001
                pass
    if spec.get("skip_mux"):
        dubber.settings.skip_mux = True
    if spec.get("preview_seconds"):
        dubber.settings.limit = float(spec.get("preview_seconds"))
    retranslate_all = bool(spec.get("retranslate_all", False))
    stop_before_render = bool(spec.get("stop_before_render", False))
    dubber._force_translate = retranslate_all
    dubber.save_project()

    settings = dubber.settings
    need_probe = not (dubber.work / "source_16k.wav").is_file() or not (dubber.work / "source_44k_stereo.wav").is_file()
    need_sep = str(getattr(settings, "separator", "demucs")).lower() != "none" and (
        not (dubber.work / "vocals_44k.wav").is_file() or not (dubber.work / "background_44k.wav").is_file()
    )
    need_extract = not bool(dubber.segments)
    need_speakers = not bool(dubber.speakers)
    used_speakers = {s.speaker for s in dubber.segments if s.speaker}
    need_refs = any(
        not (dubber.speakers.get(spk).reference if dubber.speakers.get(spk) else None)
        and not (getattr(dubber.speakers.get(spk), "voice_profile", "") if dubber.speakers.get(spk) else "")
        for spk in used_speakers
    )
    need_translate = retranslate_all or any((s.src_text or "").strip() and not (s.hi_text or "").strip() for s in dubber.segments)

    steps: list[tuple[str, str]] = []
    if need_probe:
        steps.append(("probe", "extract audio + probe"))
    if need_sep:
        steps.append(("separate", "separate voices / music"))
    if need_extract:
        steps.append(("extract", "read the dialogue"))
        steps.append(("timing", "refine dialogue timing"))
    if need_speakers:
        steps.append(("diarize", "detect speakers"))
    if settings.use_emotion:
        steps.append(("emotion", "analyse emotion"))
    if need_refs:
        steps.append(("refs", "build reference voices"))
    if need_translate:
        steps.append(("translate", "translate lines to Hindi" + (" (gender-aware)" if dubber.settings.gender_aware else "")))
    if not stop_before_render:
        steps.append(("render", "dub + mix + mux"))

    emit(type="start", video=str(dubber.video), auto=True, steps=len(steps))
    method_for = {
        "probe": "probe_and_demux", "separate": "separate_background",
        "extract": "extract_text", "timing": "refine_timing",
        "diarize": "diarize", "emotion": "analyze_emotion",
        "refs": "build_references", "translate": "translate", "render": "render",
    }
    t0 = _time.time()
    done_steps: list[str] = []
    for idx, (key, label) in enumerate(steps, 1):
        emit(type="stage", stage=key, i=idx, n=len(steps), msg=f"Auto-Dub {idx}/{len(steps)} — {label}")
        try:
            if key == "render":
                output = dubber.render(on_event=lambda k, i, n, m, **extra: emit(type=k, i=i, n=n, msg=m, **extra))
                done_steps.append("render")
                emit(type="auto-done", output=str(output), steps=done_steps, seconds=round(_time.time() - t0, 1))
                emit(type="done", output=str(output), auto=True, msg=f"Auto-Dub finished: {Path(output).name}")
                return 0
            method_name = method_for.get(key, key)
            try:
                getattr(dubber, method_name)()
            except Exception as hy_exc:  # noqa: BLE001
                from dub.translate import is_hy_mt3

                if key == "translate" and is_hy_mt3(dubber.settings.mt_model):
                    # Never lose the whole Auto-Dub because the prompted translator
                    # cache/config is unreadable: fall back to NLLB and continue.
                    emit(type="line", i=idx, n=len(steps),
                         msg=f"Hy-MT3 unavailable ({type(hy_exc).__name__}: {str(hy_exc)[:100]}); falling back to NLLB translation")
                    emit(type="warning",
                         msg=f"Hy-MT3 unavailable — falling back to NLLB translation (gender-aware forms are disabled for this run).\n{type(hy_exc).__name__}: {hy_exc}")
                    dubber.settings.mt_model = "facebook/nllb-200-distilled-600M"
                    dubber.settings.gender_aware = False
                    dubber._translator = None
                    dubber._translator_jp = None
                    dubber._translator_alt = None
                    getattr(dubber, method_name)()
                else:
                    raise
            done_steps.append(key)
            # Persist after every stage and release that stage's model before the next one.
            dubber.save_project()
            dubber.close()
            time.sleep(0.5)
        except Exception as exc:  # noqa: BLE001
            emit(type="error", msg=f"Auto-Dub failed at {key}: {type(exc).__name__}: {exc}")
            traceback.print_exc(file=sys.stderr)
            return 1
    if stop_before_render:
        dubber.save_project()
        missing = sum(1 for s in dubber.segments if (s.src_text or "").strip() and not (s.hi_text or "").strip())
        emit(type="auto-review", project=project, lines=len(dubber.segments),
             missing_hindi=missing, steps=done_steps, seconds=round(_time.time() - t0, 1),
             msg="Translations ready — review/edit in Stage 4, then Auto-Dub to voice them")
        emit(type="done", output="Review translations, then click Auto-Dub", auto=True,
             msg="Ready for translation review")
        return 0
    emit(type="done", output="", auto=True, msg="Auto-Dub finished")
    return 0


def op_batch(spec: dict) -> int:
    """Dub every episode in a folder or glob, one after another."""
    import glob as _glob

    from dub.config import Settings
    from dub.pipeline import Dubber

    pattern = (spec.get("pattern") or "").strip()
    if not pattern:
        emit(type="error", msg="no folder or glob given")
        return 1
    folder = Path(pattern)
    if folder.is_dir():
        files = sorted(p for ext in ("*.mkv", "*.mp4", "*.mov")
                       for p in folder.glob(ext))
    else:
        files = [Path(f) for f in sorted(_glob.glob(pattern, recursive=True))]
    if not files:
        emit(type="error", msg=f"no episodes found in {pattern}")
        return 1

    settings = Settings()
    for key, value in (spec.get("settings") or {}).items():
        if hasattr(settings, key) and value not in (None, ""):
            try:
                setattr(settings, key, value)
            except Exception:  # noqa: BLE001
                pass

    for n, video in enumerate(files, 1):
        emit(type="stage", i=n, n=len(files), msg=f"episode {n}/{len(files)}: {video.name}")
        from dub.pipeline import Dubber as _D

        dubber = _D(str(video), settings)
        dubber.prepare(on_event=lambda k, i, tot, m: emit(type=k, i=i, n=tot, msg=m))
        out = dubber.render(on_event=lambda k, i, tot, m: emit(type=k, i=i, n=tot, msg=m))
        emit(type="line", i=n, n=len(files), msg=f"done: {Path(out).name}")
    emit(type="done", output=f"{len(files)} episode(s)")
    return 0



def op_translit(spec: dict) -> int:
    """Latin letters -> Devanagari, for the Script editor's live typing box."""
    from dub.translit import to_devanagari

    text = spec.get("text") or ""
    try:
        out = to_devanagari(text)
    except Exception as exc:  # noqa: BLE001
        emit(type="error", msg=f"translit: {exc}")
        return 1
    emit(type="translit", text=out)
    return 0



def _project_file(project: str) -> Path:
    return DUB_ROOT / project / "project.json"


def op_save_line(spec: dict) -> int:
    """Write one edited Hindi line back into the project."""
    proj = spec.get("project") or ""
    line_id = str(spec.get("line_id") or "")
    hindi = spec.get("hindi") or ""
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    changed = 0
    for seg in data.get("segments") or []:
        if str(seg.get("id")) == line_id:
            seg["hi_text"] = hindi
            changed = 1
            break
    if not changed:
        emit(type="error", msg=f"line {line_id} not found")
        return 1
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    emit(type="line-saved", line_id=line_id, msg="saved")
    return 0


def op_line_audio(spec: dict) -> int:
    """Re-synthesise a single line so the dub preview updates and persists."""
    import soundfile as sf
    from dub.config import Settings
    from dub.tts_xtts import make_tts

    proj = spec.get("project") or ""
    line_id = str(spec.get("line_id") or "")
    hindi = spec.get("hindi") or ""
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    seg = next((s for s in data.get("segments") or [] if str(s.get("id")) == line_id), None)
    if seg is None:
        emit(type="error", msg=f"line {line_id} not found")
        return 1
    text = (hindi or seg.get("hi_text") or "").strip()
    if not text:
        emit(type="error", msg="this line has no Hindi text yet")
        return 1
    speakers = data.get("speakers") or {}
    spk_info = speakers.get(seg.get("speaker")) or {}
    vp = spk_info.get("voice_profile") or ""
    vp_path = ""
    if vp:
        cand = Path(vp) if Path(vp).is_file() else (ROOT / "voices" / vp)
        if cand.is_file():
            vp_path = str(cand)

    if spec.get("clone_segment"):
        ref = seg.get("ref_audio") or seg.get("src_clip") or vp_path or spk_info.get("reference")
    else:
        ref = vp_path or spk_info.get("reference") or seg.get("ref_audio") or seg.get("src_clip")
    if not ref or not Path(ref).is_file():
        # Fall back to any available speaker reference in the project
        for spk_val in speakers.values():
            cand = spk_val.get("reference")
            if cand and Path(cand).is_file():
                ref = cand
                break
    if not ref or not Path(ref).is_file():
        emit(type="error", msg="no reference clip for this speaker")
        return 1

    settings = Settings()
    for k, v in (data.get("settings") or {}).items():
        if hasattr(settings, k) and v not in (None, ""):
            try:
                setattr(settings, k, v)
            except Exception:  # noqa: BLE001
                pass
    speed = float(spec.get("speed") or seg.get("speed") or 1.0)
    engine = make_tts(settings, Path(DUB_ROOT / proj) / "line_clips")
    from dub.emotions import style_prompt_for
    from dub.pipeline import _f0_hz, _f0_samples
    from dub import media as _media

    style = ""
    if getattr(settings, "style_match", True) and getattr(engine, "supports_style", False):
        style = style_prompt_for(seg.get("emotion") or "neutral")
    speaker = seg.get("speaker") or "S1"

    def _say(st):
        kw = {}
        if st and getattr(engine, "supports_style", False):
            kw["style_prompt"] = st
        try:
            return engine.synthesize(text, speaker, ref, "", speed=speed, **kw)
        except TypeError:
            try:
                return engine.synthesize(text, speaker, ref, "", speed=speed)
            except TypeError:
                return engine.synthesize(text, speaker, ref, "")

    out = _say(style)
    # Same stability + pitch matching as the full Auto-Dub renderer.
    if style:
        try:
            gd0 = sf.info(str(out)).frames / float(sf.info(str(out)).samplerate)
            slot_d = max(0.3, float(seg.get("end", 0.0)) - float(seg.get("start", 0.0)))
            if gd0 > max(slot_d * 2.2, slot_d + 2.5) or gd0 < 0.20:
                alt = _say("")
                ad = sf.info(str(alt)).frames / float(sf.info(str(alt)).samplerate)
                if ad and ad < gd0 * 0.85:
                    out, style = alt, ""
        except Exception:  # noqa: BLE001
            pass
    raw_out = out
    seg["style_prompt"] = style
    seg["pitch_shift"] = 0.0
    if getattr(settings, "pitch_match", True):
        target_f0 = None
        try:
            work_dir = Path(DUB_ROOT / proj)
            sr = 44100
            a = max(0, int((float(seg.get("start", 0.0)) - 0.05) * sr))
            b = int((float(seg.get("end", 0.0)) + 0.05) * sr)
            for wav_name in ("vocals_44k.wav", "source_44k_stereo.wav"):
                wav_p = work_dir / wav_name
                if wav_p.is_file() and b > a:
                    ww, _wsr = sf.read(str(wav_p), start=a, stop=b, dtype="float32", always_2d=True)
                    if ww.size:
                        target_f0 = _f0_samples(ww.mean(axis=1), _wsr)
                        if target_f0:
                            break
        except Exception:  # noqa: BLE001
            target_f0 = None
        if not target_f0:
            target_f0 = _f0_hz(str(ref))
        gen_f0 = _f0_hz(str(out))
        if target_f0 and gen_f0 and target_f0 > 0 and gen_f0 > 0:
            import math
            semi = 12.0 * math.log2(float(target_f0) / float(gen_f0))
            if abs(semi) >= 0.30:
                maxs = float(getattr(settings, "pitch_match_max_semitones", 3.0) or 3.0)
                semi = max(-maxs, min(maxs, semi))
                pitch_dst = Path(DUB_ROOT / proj) / "line_clips" / f"{Path(out).stem}_pitch.wav"
                try:
                    _media.pitch_shift(out, pitch_dst, semi)
                    if pitch_dst.is_file():
                        out = pitch_dst
                        seg["pitch_shift"] = round(semi, 2)
                        seg["pitch_target_f0"] = round(float(target_f0), 1)
                        seg["pitch_gen_f0"] = round(float(gen_f0), 1)
                except Exception:  # noqa: BLE001
                    pass
    info = sf.info(str(out))
    gen_dur = round(info.frames / float(info.samplerate), 3)
    seg["hi_text"] = text
    seg["gen_text"] = text
    seg["raw_gen_path"] = str(raw_out)
    seg["gen_path"] = str(out)
    seg["gen_dur"] = gen_dur
    seg["voice_sim"] = 0.0
    seg["speed"] = round(speed, 3)
    seg["status"] = "ok"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    emit(type="line-audio", line_id=line_id, audio=str(out), gen_dur=gen_dur, speed=seg["speed"],
         pitch_shift=seg.get("pitch_shift", 0.0), style_prompt=seg.get("style_prompt", ""),
         voice_sim=seg.get("voice_sim", 0.0), msg="generated")
    emit(type="done", output=str(out))
    try:
        engine.close()
    except Exception:  # noqa: BLE001
        pass
    return 0



def op_stats_loop(spec: dict) -> int:
    """Long-running: emit machine stats forever (the sidebar gauges)."""
    import subprocess
    import time as _time

    import psutil

    try:
        import torch
    except Exception:  # noqa: BLE001
        torch = None

    interval = float(spec.get("interval") or 2.0)
    while True:
        cpu = psutil.cpu_percent(interval=None)
        ram = psutil.virtual_memory()
        vram_used = vram_total = 0.0
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    free_b, total_b = torch.cuda.mem_get_info()
                    vram_total = total_b / 2**30
                    vram_used = (total_b - free_b) / 2**30
            except Exception:  # noqa: BLE001
                pass
        gpu = None
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2,
            ).stdout.strip().splitlines()
            if out:
                gpu = float(out[0])
        except Exception:  # noqa: BLE001
            pass
        emit(type="stats", cpu=round(cpu, 1),
             ram_used=round(ram.used / 2**30, 1), ram_total=round(ram.total / 2**30, 1),
             vram_used=round(vram_used, 1), vram_total=round(vram_total, 1), gpu=gpu)
        _time.sleep(interval)



def op_queue(spec: dict) -> int:
    """Dub a list of episodes one after another, each with its own settings."""
    from dub.config import Settings
    from dub.pipeline import Dubber

    items = spec.get("items") or []
    if not items:
        emit(type="error", msg="nothing queued")
        return 1

    total = len(items)
    for index, item in enumerate(items, 1):
        video = item.get("video") or ""
        if not Path(video).is_file():
            emit(type="error", msg=f"file {index}: not found {video}")
            continue
        settings = Settings()
        for key, value in (item.get("settings") or {}).items():
            if hasattr(settings, key) and value not in (None, ""):
                try:
                    setattr(settings, key, value)
                except Exception:  # noqa: BLE001
                    pass
        limit = float(item.get("preview_seconds") or 0)
        name = Path(video).name
        emit(type="stage", i=index, n=total, msg=f"({index}/{total}) {name}")
        try:
            dubber = Dubber(video, settings)
            dubber.prepare(on_event=lambda k, i, n, m: emit(type=k, i=i, n=n, msg=m))
            if limit > 0:
                keep = [s for s in dubber.segments if float(getattr(s, "start", 0) or 0) <= limit]
                if keep:
                    dubber.segments = keep
            out = dubber.render(on_event=lambda k, i, n, m: emit(type=k, i=i, n=n, msg=m))
            emit(type="file-done", i=index, n=total, output=str(out), msg=name)
        except Exception as exc:  # noqa: BLE001
            emit(type="error", msg=f"{name}: {type(exc).__name__}: {exc}")
    emit(type="done", output=f"{total} episode(s)")
    return 0



def op_scan(spec: dict) -> int:
    """List the video files inside a folder, for the batch picker."""
    folder = Path(spec.get("path") or "")
    if not folder.is_dir():
        emit(type="error", msg=f"not a folder: {folder}")
        return 1
    files = []
    for ext in ("*.mkv", "*.mp4", "*.mov", "*.avi"):
        files.extend(folder.glob(ext))
    files = sorted(files)
    emit(type="files", files=[{"path": str(f), "size_gb": round(f.stat().st_size / 2**30, 2)}
                              for f in files])
    return 0



def op_english(spec: dict) -> int:
    """Fill the English column: Japanese/other source lines -> English via NLLB."""
    from dub.translate import Translator, nllb_code

    proj = spec.get("project") or ""
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    segments = data.get("segments") or []
    lang = spec.get("lang") or data.get("language") or "ja"
    src_code = nllb_code(lang, default="jpn_Jpan")

    todo, indexes = [], []
    for i, seg in enumerate(segments):
        if seg.get("en_text"):
            continue
        text = (seg.get("src_text") or "").strip()
        if not text:
            continue
        if src_code == "eng_Latn":          # already English
            seg["en_text"] = text
            continue
        todo.append(text)
        indexes.append(i)

    if not todo:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        emit(type="done", output="already translated")
        return 0

    translate = Translator(src_lang=src_code, tgt_lang="eng_Latn")
    done = 0
    batch = 8
    for start in range(0, len(todo), batch):
        chunk = todo[start:start + batch]
        out = translate.translate_batch(chunk, batch_size=batch)
        patch = []
        for seg_i, text in zip(indexes[start:start + batch], out):
            segments[seg_i]["en_text"] = text
            patch.append({"id": segments[seg_i]["id"], "english": text})
        done += len(chunk)
        emit(type="segment-patch", i=done, n=len(todo), msg=f"English {done}/{len(todo)}", lines=patch)
        if (start // batch) % 4 == 3:
            path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    emit(type="done", output=f"{done} line(s) translated")
    return 0



def op_retranslate(spec: dict) -> int:
    """Re-translate one line (or the whole project) — Hindi or English."""
    from dub.hindi_style import colloquial_batch
    from dub.translate import (
        HyMT3Translator,
        IndicTransTranslator,
        Translator,
        best_of_both,
        hy_mt3_lang,
        is_hy_mt3,
        nllb_code,
    )

    proj = spec.get("project") or ""
    want = (spec.get("lang") or "hi").lower()
    line_id = spec.get("line_id")
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1

    data = json.loads(path.read_text(encoding="utf-8"))
    segments = data.get("segments") or []
    lang = spec.get("lang_code") or data.get("language") or "ja"
    src_code = nllb_code(lang, default="jpn_Jpan")

    # honour project translator choice; spec overrides win
    from dub.config import Settings as _Settings

    saved_settings = data.get("settings") or {}
    spec_settings = spec.get("settings") or {}
    mt_model = str(spec_settings.get("mt_model") or saved_settings.get("mt_model") or _Settings().mt_model)
    use_hy = is_hy_mt3(mt_model)
    gender_aware = bool(spec_settings.get("gender_aware", saved_settings.get("gender_aware", True)))
    from dub.gender import translation_meta

    targets = [s for s in segments
               if (line_id is None or str(s.get("id")) == str(line_id))]
    targets = [s for s in targets if (s.get("src_text") or "").strip()]
    if not targets:
        emit(type="error", msg="nothing to translate")
        return 1

    texts = [(s.get("src_text") or "").strip() for s in targets]
    emit(type="line", i=0, n=len(texts), msg=f"re-translating {len(texts)} line(s)")

    if want == "en":
        if src_code == "eng_Latn":
            results = list(texts)
        elif use_hy:
            results = HyMT3Translator(mt_model, src_lang=hy_mt3_lang(src_code),
                                      tgt_lang="English").translate_batch(texts)
        else:
            results = Translator(src_lang=src_code, tgt_lang="eng_Latn").translate_batch(texts)
        for seg, text in zip(targets, results):
            seg["en_text"] = text
        emit(type="line", i=len(texts), n=len(texts), msg="english done")
    else:
        if use_hy:
            hy = HyMT3Translator(mt_model, src_lang=hy_mt3_lang(src_code), tgt_lang="Hindi")
            if gender_aware:
                speakers = data.get("speakers") or {}
                all_segs = data.get("segments") or []
                idx_by_id = {id(s): i for i, s in enumerate(all_segs)}
                items = []
                for s in targets:
                    meta = translation_meta(all_segs, idx_by_id.get(id(s), 0), speakers)
                    meta["text"] = (s.get("src_text") or "").strip()
                    items.append(meta)
                emit(type="line", i=0, n=len(texts),
                     msg="gender-aware Hindi translation (speaker + listener context)…")
                results = hy.translate_batch_contextual(items)
            else:
                results = hy.translate_batch(texts)
        else:
            nllb = Translator(src_lang=src_code, tgt_lang="hin_Deva")
            indian = IndicTransTranslator(src_lang="eng_Latn")
            if src_code == "eng_Latn":
                results = best_of_both(texts, indian, nllb)
            else:
                # Japanese/other: try three takes and keep the cleanest one.
                from dub.pipeline import _clean_translation
                from dub.translate import _score

                candidates = [nllb.translate_batch(texts)]
                english = Translator(src_lang=src_code, tgt_lang="eng_Latn").translate_batch(texts)
                candidates.append(indian.translate_batch(english))
                if len(texts) <= 4:
                    try:                     # the 1.3B model is sharper but slow
                        big = Translator(model_id="facebook/nllb-200-1.3B",
                                         src_lang=src_code, tgt_lang="hin_Deva")
                        candidates.append(big.translate_batch(texts, batch_size=4))
                    except Exception as exc:  # noqa: BLE001
                        emit(type="line", i=0, n=len(texts), msg=f"1.3B skipped: {exc}")

                results = []
                for idx, seg_text in enumerate(texts):
                    options = []
                    for cand in candidates:
                        line = _clean_translation(cand[idx])
                        if line:
                            options.append(line)
                    if not options:
                        options = [cand[idx] for cand in candidates]
                    results.append(max(options, key=lambda line: _score(seg_text, line)))
        style = (spec.get("hindi_style") or saved_settings.get("hindi_style") or "everyday").lower()
        if style in ("everyday", "colloquial") and not use_hy:
            results, _changed = colloquial_batch(results)
        for seg, text in zip(targets, results):
            seg["hi_text"] = text
        emit(type="line", i=len(texts), n=len(texts), msg="hindi done")

    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    emit(type="done", output=f"{len(targets)} line(s) re-translated")
    return 0



STAGE_ORDER = [
    ("probe", "extract audio"),
    ("separate", "separate voices / music"),
    ("extract", "read the dialogue"),
    ("diarize", "detect speakers"),
    ("refs", "build voice references"),
    ("translate", "translate to Hindi"),
    ("emotion", "detect emotion"),
    ("dubmix", "dub + mix (audio only)"),
    ("timing", "refine timing + lipsync"),
    ("mux", "mux into the video"),
]


def _dubber_for(project: str):
    """Rebuild a Dubber for an existing project folder."""
    from dub.config import Settings
    from dub.pipeline import Dubber

    path = _project_file(project)
    if not path.is_file():
        raise FileNotFoundError(f"no such project: {project}")
    data = json.loads(path.read_text(encoding="utf-8"))
    video = data.get("video") or ""
    settings = Settings()
    for key, value in (data.get("settings") or {}).items():
        if hasattr(settings, key) and value not in (None, ""):
            try:
                setattr(settings, key, value)
            except Exception:  # noqa: BLE001
                pass
    # Resolve the work folder by PROJECT ID, not by the source video filename or
    # its existence: source videos imported from temporary paths can disappear,
    # while face picking, speaker merging and editor operations must still work.
    placeholder = DUB_ROOT / project / f"{project}.mkv"
    dubber = Dubber(placeholder, settings)
    dubber.video = Path(video) if video else placeholder
    try:
        dubber.load_project()
    except Exception:  # noqa: BLE001
        pass
    return dubber, data


def op_stage(spec: dict) -> int:
    """Run one pipeline stage on an existing project (step-by-step mode)."""
    project = spec.get("project") or ""
    stage = (spec.get("stage") or "").lower()
    if stage == "stages":
        emit(type="stages", stages=[{"id": s, "label": l} for s, l in STAGE_ORDER])
        return 0

    dubber, _data = _dubber_for(project)

    # per-run overrides from the stage panel
    if stage in ("extract", "timing", "render"):
        model = spec.get("asr_model")
        if model:
            dubber.settings.asr_model = str(model)
            emit(type="line", i=0, n=1, msg=f"asr model: {model}")
        lang = spec.get("source_lang")
        if lang:
            dubber.settings.source_lang = None if lang == "auto" else str(lang)
        if "prefer_subs" in spec:
            dubber.settings.prefer_subs = bool(spec.get("prefer_subs"))
    if stage == "dubmix":
        dubber.settings.skip_mux = True
        emit(type="stage", stage="dubmix", i=0, n=1, msg="Preparing AI dub + mix...")
        try:
            wav = dubber.render(on_event=lambda k, i, n, m, **extra: emit(type=k, i=i, n=n, msg=m, **extra))
            emit(type="stage-done", stage="dubmix", msg=f"audio: {Path(wav).name}", output=str(wav))
            emit(type="done", output=str(wav))
        except Exception as exc:  # noqa: BLE001
            emit(type="error", msg=f"dubmix: {type(exc).__name__}: {exc}")
            traceback.print_exc(file=sys.stderr)
            return 1
        return 0

    if stage == "mux":
        from dub import media as _media

        wav = dubber.work / "dub_mix.wav"
        if not wav.is_file():
            emit(type="error", msg="no dub_mix.wav yet - run 'dub + mix' first")
            return 1
        suffix = dubber.video.suffix if dubber.video.suffix.lower() in (".mp4", ".mkv", ".mov") else ".mkv"
        final = DUBBED_ROOT / f"{dubber.video.stem}.hindi{suffix}"
        DUBBED_ROOT.mkdir(parents=True, exist_ok=True)
        emit(type="stage", stage="mux", i=0, n=1, msg="Muxing dubbed audio into final video...")
        _media.mux(dubber.video, wav, final,
                   loudnorm=bool(getattr(dubber.settings, "final_loudnorm", True)))
        emit(type="files-updated", dub_video=str(final))
        emit(type="stage-done", stage="mux", msg=f"video: {final.name}", output=str(final))
        emit(type="done", output=str(final))
        return 0

    methods = {
        "probe": dubber.probe_and_demux,
        "separate": dubber.separate_background,
        "extract": dubber.extract_text,
        "timing": dubber.refine_timing,
        "diarize": dubber.diarize,
        "refs": dubber.build_references,
        "translate": dubber.translate,
        "emotion": dubber.analyze_emotion,
        "render": None,
    }
    if stage not in methods:
        emit(type="error", msg=f"unknown stage: {stage}")
        return 2

    emit(type="stage", stage=stage, i=0, n=1, msg=f"Starting {stage}...")
    def _on_ev(k, i, n, m, **extra):
        emit(type=k, i=i, n=n, msg=m, **extra)

    try:
        if stage == "render":
            out = dubber.render(on_event=_on_ev)
            emit(type="stage-done", stage=stage, msg=f"video: {Path(out).name}", output=str(out))
        else:
            methods[stage](on_event=_on_ev)
            dubber.save_project()
            emit(type="stage-done", stage=stage, msg="done")
        state = {
            "lines": len(dubber.segments or []),
            "speakers": len(dubber.speakers or {}),
            "translated": sum(1 for s in (dubber.segments or []) if getattr(s, "hi_text", "")),
        }
        emit(type="done", output=json.dumps(state, ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001
        emit(type="error", msg=f"{stage}: {type(exc).__name__}: {exc}")
        traceback.print_exc(file=sys.stderr)
        return 1
    return 0



def op_set_timing(spec: dict) -> int:
    """Save a manual start/end (and optional stretch hint) for one line."""
    proj = spec.get("project") or ""
    line_id = str(spec.get("line_id") or "")
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    seg = next((s for s in data.get("segments") or [] if str(s.get("id")) == line_id), None)
    if seg is None:
        emit(type="error", msg=f"line {line_id} not found")
        return 1
    try:
        start = float(spec.get("start"))
        end = float(spec.get("end"))
    except (TypeError, ValueError):
        emit(type="error", msg="start/end must be numbers")
        return 1
    if end <= start:
        emit(type="error", msg="end must be after start")
        return 1
    seg["start"] = round(start, 3)
    seg["end"] = round(end, 3)
    seg["manual_timing"] = True
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    emit(type="timing-saved", line_id=line_id, msg=f"{start:.2f}-{end:.2f}s")
    return 0



def op_new_project(spec: dict) -> int:
    """Create a project straight from a video file (no Dub tab needed)."""
    from dub.config import Settings
    from dub.pipeline import Dubber

    video = (spec.get("video") or "").strip('"')
    if not video or not Path(video).is_file():
        emit(type="error", msg=f"video not found: {video}")
        return 1

    settings = Settings()
    if spec.get("source_lang"):
        settings.source_lang = None if spec["source_lang"] == "auto" else str(spec["source_lang"])
    if spec.get("hindi_style"):
        settings.hindi_style = str(spec["hindi_style"])
    if spec.get("voice_engine"):
        settings.voice_engine = str(spec["voice_engine"])
    dubber = Dubber(Path(video), settings)
    if spec.get("studio"):
        emit(type="stage", i=1, n=1, msg="reading video container & audio...")
        dubber.probe_and_demux()
        dubber.save_project()
        dur_min = round(float(dubber.info.get("duration") or 0) / 60.0, 1)
        emit(type="project-created", project=dubber.work.name,
             msg=f"{dur_min} min · ready in Studio")
        emit(type="done", output=dubber.work.name)
        return 0

    emit(type="stage", i=1, n=3, msg="reading the container")
    dubber.probe_and_demux()
    emit(type="stage", i=2, n=3, msg="splitting voices from music")
    dubber.separate_background()
    emit(type="stage", i=3, n=3, msg="listening for dialogue")
    dubber.extract_text()
    dubber.save_project()
    emit(type="project-created", project=dubber.work.name,
         msg=f"{len(dubber.segments or [])} line(s)")
    emit(type="done", output=dubber.work.name)
    return 0



def op_delete_project(spec: dict) -> int:
    """Delete a project folder (audio, stems, clips, project.json)."""
    import shutil

    name = (spec.get("project") or "").strip()
    if not name:
        emit(type="error", msg="no project given")
        return 1

    root = DUB_ROOT.resolve()
    target = (root / name).resolve()
    if root not in target.parents:
        emit(type="error", msg="refusing to delete outside the project folder")
        return 1
    if not target.is_dir():
        emit(type="error", msg=f"no such project: {name}")
        return 1

    freed = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
    shutil.rmtree(target, ignore_errors=True)
    emit(type="project-deleted", project=name, msg=f"{freed/1e6:.0f} MB freed")
    emit(type="done", output=name)
    return 0


def op_update_segment(spec: dict) -> int:
    """Update segment fields (timing, dub_start, layer, speaker, text, status, reviewed)."""
    proj = spec.get("project") or ""
    line_id = str(spec.get("line_id") or "")
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    seg = next((s for s in data.get("segments") or [] if str(s.get("id")) == line_id), None)
    if seg is None:
        emit(type="error", msg=f"line {line_id} not found")
        return 1

    if "start" in spec and spec["start"] is not None:
        seg["start"] = round(float(spec["start"]), 3)
    if "end" in spec and spec["end"] is not None:
        seg["end"] = round(float(spec["end"]), 3)
    if "dub_start" in spec:
        seg["dub_start"] = round(float(spec["dub_start"]), 3) if spec["dub_start"] is not None else None
    if "layer" in spec and spec["layer"] is not None:
        seg["layer"] = max(0, int(spec["layer"]))
    if "speaker" in spec and spec["speaker"] is not None:
        seg["speaker"] = str(spec["speaker"])
    if "src_text" in spec and spec["src_text"] is not None:
        seg["src_text"] = str(spec["src_text"])
    if "hi_text" in spec and spec["hi_text"] is not None:
        seg["hi_text"] = str(spec["hi_text"])
    if "en_text" in spec and spec["en_text"] is not None:
        seg["en_text"] = str(spec["en_text"])
    if "reviewed" in spec and spec["reviewed"] is not None:
        seg["reviewed"] = bool(spec["reviewed"])
    if "status" in spec and spec["status"] is not None:
        seg["status"] = str(spec["status"])
    if "listener_gender" in spec:
        seg["listener_gender"] = str(spec.get("listener_gender") or "")

    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    emit(type="segment-updated", line_id=line_id, segment=seg)
    if spec.get("redub"):
        # Save + re-dub in one action: regenerate this line's clip with the edited
        # Hindi text, using the same automatic style/pitch pipeline as the preview.
        return op_line_audio({
            "project": proj, "line_id": line_id,
            "hindi": spec.get("hi_text") or seg.get("hi_text") or "",
            "speed": spec.get("speed") or seg.get("speed") or 1.0,
        })
    return 0


def op_auto_layers(spec: dict) -> int:
    """Auto-assign overlapping segments / simultaneous speakers into separate layers."""
    from dub.timeline import auto_assign_layers

    proj = spec.get("project") or ""
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    layers = auto_assign_layers(data.get("segments") or [])
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    emit(type="layers-assigned", layers=layers, msg=f"arranged into {layers} layer(s)")
    return op_script(spec)


def op_process_queue(spec: dict) -> int:
    """Regenerate all queued segments in one TTS session, then optionally re-mix/mux."""
    import soundfile as sf
    from dub.config import Settings
    from dub.tts_xtts import make_tts

    proj = spec.get("project") or ""
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    segments = data.get("segments") or []
    wanted_ids = set(str(x) for x in (spec.get("line_ids") or []))
    targets = [
        s for s in segments
        if (str(s.get("id")) in wanted_ids) or (not wanted_ids and s.get("status") == "queued")
    ]
    if not targets:
        emit(type="error", msg="queue is empty")
        return 1

    speakers = data.get("speakers") or {}
    fallback_ref = next(
        (v.get("reference") for v in speakers.values() if v.get("reference") and Path(v["reference"]).is_file()),
        None,
    )

    settings = Settings()
    tts = make_tts(settings, Path(DUB_ROOT / proj) / "line_clips")
    total = len(targets)
    emit(type="stage", i=1, n=2 if spec.get("remix") else 1, msg=f"regenerating {total} queued segment(s)")

    for idx, seg in enumerate(targets, 1):
        lid = str(seg.get("id"))
        text = (seg.get("hi_text") or "").strip()
        if not text:
            emit(type="line", i=idx, n=total, msg=f"skipped {lid} (no Hindi text)")
            continue
        ref = (speakers.get(seg.get("speaker")) or {}).get("reference") or seg.get("ref_audio") or fallback_ref
        if not ref or not Path(ref).is_file():
            emit(type="line", i=idx, n=total, msg=f"skipped {lid} (no speaker reference)")
            continue
        emit(type="line", i=idx, n=total, msg=f"segment #{lid} ({seg.get('speaker') or 'S1'})")
        out = tts.synthesize(text, seg.get("speaker") or "S1", ref, "")
        info = sf.info(str(out))
        gen_dur = round(info.frames / float(info.samplerate), 3)
        seg["gen_path"] = str(out)
        seg["gen_dur"] = gen_dur
        seg["gen_text"] = text
        seg["status"] = "ok"
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        emit(type="line-audio", line_id=lid, audio=str(out), gen_dur=gen_dur)

    # Release the voice engine (and bridge VRAM) before any optional re-mix.
    try:
        tts.close()
    except Exception:  # noqa: BLE001
        pass

    out_path = ""
    if spec.get("remix"):
        dubber, _ = _dubber_for(proj)
        dubber.settings.skip_mux = not bool(spec.get("remux"))
        emit(type="stage", i=2, n=2, msg="re-mixing timeline" + (" & muxing" if spec.get("remux") else ""))
        out_path = str(dubber.render(on_event=lambda k, i, n, m: emit(type=k, i=i, n=n, msg=m)))

    emit(type="queue-done", count=total, output=out_path, msg=f"regenerated {total} segment(s)")
    emit(type="done", output=out_path or f"{total} segment(s)")
    return 0


def op_create_segment(spec: dict) -> int:
    """Create a new segment at [start, end] on a chosen or new layer."""
    proj = spec.get("project") or ""
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    segs = data.setdefault("segments", [])
    start = round(max(0.0, float(spec.get("start") or 0.0)), 3)
    end = round(max(start + 0.3, float(spec.get("end") or (start + 3.0))), 3)
    max_id = max((int(s.get("id") or 0) for s in segs), default=-1)
    max_layer = max((int(s.get("layer") or 0) for s in segs), default=0)
    layer = (max_layer + 1) if spec.get("new_layer") else max(0, int(spec.get("layer") or 0))
    new_seg = {
        "id": max_id + 1,
        "start": start,
        "end": end,
        "speaker": spec.get("speaker") or "S1",
        "src_text": spec.get("src_text") or "",
        "en_text": "",
        "hi_text": "",
        "roman_text": "",
        "gen_text": "",
        "emotion": "neutral",
        "arousal": 0.5,
        "valence": 0.5,
        "dominance": 0.5,
        "method": "manual",
        "reviewed": False,
        "gen_path": None,
        "gen_dur": 0.0,
        "fit_factor": 1.0,
        "dub_start": None,
        "layer": layer,
        "status": "",
    }
    segs.append(new_seg)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    emit(type="segment-created", line_id=str(new_seg["id"]), segment=new_seg)
    return op_script(spec)


def op_extract_segment(spec: dict) -> int:
    """Extract [start, end] audio, separate vocals from background, and transcribe."""
    import shutil
    import subprocess
    from dub import media as _media

    proj = spec.get("project") or ""
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    segs = data.setdefault("segments", [])

    line_id = spec.get("line_id")
    seg = next((s for s in segs if str(s.get("id")) == str(line_id)), None) if line_id is not None else None
    if seg is None:
        start = round(max(0.0, float(spec.get("start") or 0.0)), 3)
        end = round(max(start + 0.3, float(spec.get("end") or (start + 3.0))), 3)
        max_id = max((int(s.get("id") or 0) for s in segs), default=-1)
        max_layer = max((int(s.get("layer") or 0) for s in segs), default=0)
        layer = (max_layer + 1) if spec.get("new_layer") else max(0, int(spec.get("layer") or 0))
        seg = {
            "id": max_id + 1, "start": start, "end": end,
            "speaker": spec.get("speaker") or "S1",
            "src_text": "", "en_text": "", "hi_text": "", "roman_text": "", "gen_text": "",
            "emotion": "neutral", "arousal": 0.5, "valence": 0.5, "dominance": 0.5,
            "method": "manual", "reviewed": False, "gen_path": None, "gen_dur": 0.0,
            "fit_factor": 1.0, "dub_start": None, "layer": layer, "status": "",
        }
        segs.append(seg)
    elif spec.get("new_layer"):
        max_layer = max((int(s.get("layer") or 0) for s in segs), default=0)
        seg["layer"] = max_layer + 1

    lid = str(seg["id"])
    start = float(seg["start"])
    end = float(seg["end"])
    dur = max(0.3, end - start)
    proj_dir = DUB_ROOT / proj
    clips_dir = proj_dir / "seg_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    src_media = proj_dir / "source_44k_stereo.wav"
    if not src_media.is_file():
        src_media = Path(data.get("video") or "")
    if not src_media.is_file():
        emit(type="error", msg="no source audio or video found for this project")
        return 1

    emit(type="stage", i=1, n=3, msg=f"extracting slice #{lid} ({start:.1f}-{end:.1f}s)")
    orig_wav = clips_dir / f"seg_{lid}_orig.wav"
    _media.extract_clip(src_media, orig_wav, start, dur, sr=44100, mono=False)

    vocal_wav = orig_wav
    if spec.get("separate", True):
        full_vocals = proj_dir / "vocals_44k.wav"
        out_vocal = clips_dir / f"seg_{lid}_vocal.wav"
        if full_vocals.is_file():
            emit(type="stage", i=2, n=3, msg="slicing separated vocals...")
            _media.extract_clip(full_vocals, out_vocal, start, dur, sr=44100, mono=True)
            vocal_wav = out_vocal
        else:
            emit(type="stage", i=2, n=3, msg="separating vocals from background...")
            sep_dir = clips_dir / "sep"
            for dev in ("cuda", "cpu"):
                rc = subprocess.run([
                    sys.executable, "-m", "demucs.separate",
                    "--two-stems=vocals", "-n", "htdemucs",
                    "-o", str(sep_dir), "--device", dev, str(orig_wav),
                ], capture_output=True, text=True)
                cand_v = sep_dir / "htdemucs" / orig_wav.stem / "vocals.wav"
                cand_bg = sep_dir / "htdemucs" / orig_wav.stem / "no_vocals.wav"
                if rc.returncode == 0 and cand_v.is_file():
                    shutil.copy2(cand_v, out_vocal)
                    if cand_bg.is_file():
                        shutil.copy2(cand_bg, clips_dir / f"seg_{lid}_bg.wav")
                    vocal_wav = out_vocal
                    break

    seg["src_clip"] = str(vocal_wav)
    seg["ref_audio"] = str(vocal_wav)

    if spec.get("transcribe", True) and not (seg.get("src_text") or "").strip():
        emit(type="stage", i=3, n=3, msg="transcribing extracted vocal...")
        try:
            dubber, _ = _dubber_for(proj)
            asr_segs, detected = dubber._asr_engine().transcribe(
                vocal_wav, language=dubber.settings.source_lang
            )
            txt = " ".join((s.get("text") or "").strip() for s in (asr_segs or [])).strip()
            if txt:
                seg["src_text"] = txt
            if detected and not data.get("language"):
                data["language"] = detected
        except Exception as exc:  # noqa: BLE001
            emit(type="line", i=3, n=3, msg=f"ASR note: {exc}")

    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    emit(type="segment-extracted", line_id=lid, segment=seg, msg=f"extracted #{lid}")
    op_script(spec)
    emit(type="done", output=str(vocal_wav))
    return 0


def op_translate_segment(spec: dict) -> int:
    """Translate a single segment to English and Hindi (gender-aware when Hy-MT3 is available)."""
    from dub.config import Settings
    from dub.translate import (Translator, HyMT3Translator, hy_mt3_lang, is_hy_mt3,
                               make_translator, nllb_code)

    proj = spec.get("project") or ""
    line_id = str(spec.get("line_id") or "")
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    all_segs = data.get("segments") or []
    seg_idx = next((i for i, s in enumerate(all_segs) if str(s.get("id")) == line_id), None)
    seg = all_segs[seg_idx] if seg_idx is not None else None
    if seg is None:
        emit(type="error", msg=f"line {line_id} not found")
        return 1

    src = (spec.get("src_text") or seg.get("src_text") or "").strip()
    if not src:
        emit(type="error", msg="no source text to translate — extract/transcribe or type original text first")
        return 1
    seg["src_text"] = src

    lang = spec.get("lang") or data.get("language") or "ja"
    src_code = nllb_code(lang, default="jpn_Jpan")
    emit(type="stage", i=1, n=2, msg=f"translating #{line_id} to English...")
    if lang.startswith("en"):
        seg["en_text"] = src
    else:
        tr_en = Translator(src_lang=src_code, tgt_lang="eng_Latn")
        seg["en_text"] = tr_en.translate_batch([src])[0]

    emit(type="stage", i=2, n=2, msg=f"translating #{line_id} to Hindi...")
    saved_settings = data.get("settings") or {}
    mt_model = str(saved_settings.get("mt_model") or Settings().mt_model)
    hy_cached = (ROOT / "hf-cache" / "hub" / "models--tencent--Hy-MT3-1.8B").is_dir()
    if hy_cached and not is_hy_mt3(mt_model):
        # Single-line Translate button uses the better gender-aware model when available.
        mt_model = "hy-mt3-1.8b"
    if is_hy_mt3(mt_model):
        from dub.gender import translation_meta

        hy = HyMT3Translator(mt_model, src_lang=hy_mt3_lang(src_code), tgt_lang="Hindi")
        meta = translation_meta(all_segs, seg_idx, data.get("speakers") or {})
        meta["text"] = src
        seg["hi_text"] = hy.translate_batch_contextual([meta])[0]
    else:
        tr_hi = make_translator("facebook/nllb-200-distilled-600M", lang)
        seg["hi_text"] = tr_hi.translate_batch([src])[0]

    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    emit(type="segment-updated", line_id=line_id, segment=seg, msg="translated")
    emit(type="done", output=seg["hi_text"])
    return 0


def op_delete_segment(spec: dict) -> int:
    """Soft-delete a segment from the project timeline so it can be restored later."""
    proj = spec.get("project") or ""
    line_id = str(spec.get("line_id") or "")
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    segs = data.get("segments") or []
    kept = []
    removed = None
    for s in segs:
        if removed is None and str(s.get("id")) == line_id:
            removed = s
        else:
            kept.append(s)
    if removed is None:
        emit(type="error", msg=f"line {line_id} not found")
        return 1
    data["segments"] = kept
    deleted = data.setdefault("deleted_segments", [])
    deleted.insert(0, removed)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return op_script(spec)


def op_restore_segment(spec: dict) -> int:
    """Restore one or all soft-deleted segments back onto the timeline."""
    proj = spec.get("project") or ""
    line_id = str(spec.get("line_id") or "")
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    deleted = data.get("deleted_segments") or []
    segs = data.setdefault("segments", [])
    restored = []
    remaining = []
    for s in deleted:
        if line_id == "all" or (not restored and str(s.get("id")) == line_id):
            restored.append(s)
        else:
            remaining.append(s)
    if not restored:
        emit(type="error", msg=f"deleted line {line_id} not found")
        return 1
    segs.extend(restored)
    segs.sort(key=lambda s: (float(s.get("start") or 0), int(str(s.get("id") or 0)) if str(s.get("id") or "").isdigit() else 999999))
    data["deleted_segments"] = remaining
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return op_script(spec)


def op_set_muted_layers(spec: dict) -> int:
    """Persist which timeline layers are muted."""
    proj = spec.get("project") or ""
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    layers = sorted(set(int(x) for x in (spec.get("layers") or [])))
    data["muted_layers"] = layers
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    emit(type="muted-layers", layers=layers)
    return 0


def op_delete_layer(spec: dict) -> int:
    """Delete a timeline layer (and its segments) and shift higher layers down."""
    proj = spec.get("project") or ""
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    target = int(spec.get("layer") or 0)
    data = json.loads(path.read_text(encoding="utf-8"))
    kept = []
    for seg in data.get("segments") or []:
        lay = int(seg.get("layer") or 0)
        if lay == target:
            continue
        if lay > target:
            seg["layer"] = lay - 1
        kept.append(seg)
    data["segments"] = kept
    old_muted = [int(x) for x in (data.get("muted_layers") or [])]
    data["muted_layers"] = [x - 1 if x > target else x for x in old_muted if x != target]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return op_script(spec)


def op_voices(_spec: dict) -> int:
    emit(type="voices", voices=_list_global_voices())
    return 0


def op_save_voice(spec: dict) -> int:
    """Save a speaker or segment reference clip into the global voices/ library."""
    import re
    import shutil

    src = Path(spec.get("source") or "")
    if not src.is_file():
        emit(type="error", msg=f"reference clip not found: {src}")
        return 1
    name = (spec.get("name") or src.stem).strip()
    gender = (spec.get("gender") or "unknown").strip().lower()
    slug = re.sub(r"[^A-Za-z0-9_\-]+", "_", name).strip("_") or "voice"
    VOICES_ROOT.mkdir(parents=True, exist_ok=True)
    dst = VOICES_ROOT / f"{slug}.wav"
    if src.suffix.lower() == ".wav":
        shutil.copy2(src, dst)
    else:
        from dub import media as _media
        _media.extract_audio(src, dst, sr=44100, mono=True)
    meta_file = VOICES_ROOT / "voices_meta.json"
    meta = {}
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            meta = {}
    meta[dst.name] = {"name": name, "gender": gender}
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    emit(type="voices", voices=_list_global_voices(), msg=f"saved voice '{name}'")
    emit(type="done", output=str(dst))
    return 0


def _extract_seg_ref(proj: str, data: dict, line_id: str) -> str | None:
    """Return or extract a clean mono WAV clip for a segment to use as speaker reference."""
    from dub import media as _media

    seg = next((s for s in data.get("segments") or [] if str(s.get("id")) == str(line_id)), None)
    if seg is None:
        return None
    for cand in (seg.get("ref_audio"), seg.get("src_clip")):
        if cand and Path(cand).is_file():
            return str(cand)
    proj_dir = DUB_ROOT / proj
    src = proj_dir / "vocals_44k.wav"
    if not src.is_file():
        src = proj_dir / "source_44k_stereo.wav"
    if not src.is_file():
        src = Path(data.get("video") or "")
    if not src.is_file():
        return None
    start = float(seg.get("start") or 0)
    dur = max(0.5, float(seg.get("end") or start + 2) - start)
    out = proj_dir / "references" / f"manual_seg_{line_id}.wav"
    _media.extract_clip(src, out, start, dur, sr=44100, mono=True)
    seg["src_clip"] = str(out)
    seg["ref_audio"] = str(out)
    return str(out)


def op_add_speaker(spec: dict) -> int:
    """Manually add a new speaker to the project cast."""
    proj = spec.get("project") or ""
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    speakers = data.setdefault("speakers", {})

    label = (spec.get("speaker") or "").strip()
    if not label:
        idx = 1
        while f"S{idx}" in speakers:
            idx += 1
        label = f"S{idx}"

    ref = (spec.get("reference") or "").strip() or None
    if not ref and spec.get("from_segment") not in (None, ""):
        ref = _extract_seg_ref(proj, data, str(spec["from_segment"]))

    speakers[label] = {
        "label": label,
        "name": (spec.get("name") or "").strip(),
        "gender": (spec.get("gender") or "unknown").strip(),
        "voice_profile": (spec.get("voice_profile") or "").strip(),
        "reference": ref,
        "reference_text": None,
        "segments": 0,
        "total": 0.0,
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    emit(type="speaker-updated", speaker=label, info=speakers[label])
    return op_script(spec)


def op_delete_speaker(spec: dict) -> int:
    """Delete a speaker and reassign its lines to another speaker."""
    proj = spec.get("project") or ""
    label = str(spec.get("speaker") or "")
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    speakers = data.get("speakers") or {}
    if label in speakers:
        del speakers[label]
    fallback = next(iter(speakers.keys()), "S1")
    for seg in data.get("segments") or []:
        if seg.get("speaker") == label:
            seg["speaker"] = fallback
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return op_script(spec)


def op_update_speaker(spec: dict) -> int:
    """Update speaker tag/name, gender, reusable voice_profile, or reference clip."""
    proj = spec.get("project") or ""
    label = str(spec.get("speaker") or "")
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    speakers = data.setdefault("speakers", {})
    info = speakers.setdefault(label, {"label": label, "segments": 0, "total": 0.0})
    if "name" in spec and spec["name"] is not None:
        info["name"] = str(spec["name"])
    if "gender" in spec and spec["gender"] is not None:
        info["gender"] = str(spec["gender"])
    if "voice_profile" in spec and spec["voice_profile"] is not None:
        info["voice_profile"] = str(spec["voice_profile"])
    if "reference" in spec and spec["reference"]:
        info["reference"] = str(spec["reference"])
    if spec.get("from_segment") not in (None, ""):
        ref = _extract_seg_ref(proj, data, str(spec["from_segment"]))
        if ref:
            info["reference"] = ref
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    emit(type="speaker-updated", speaker=label, info=info)
    return op_script(spec)


def op_stretch_segment(spec: dict) -> int:
    """Non-destructively time-stretch a dubbed segment clip (<1 slower/longer, >1 faster/shorter)."""
    import soundfile as sf
    from dub.media import time_stretch

    proj = spec.get("project") or ""
    line_id = str(spec.get("line_id") or "")
    factor = max(0.55, min(1.75, float(spec.get("factor") or 1.0)))
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    seg = next((s for s in data.get("segments") or [] if str(s.get("id")) == line_id), None)
    if seg is None:
        emit(type="error", msg=f"line {line_id} not found")
        return 1
    raw = seg.get("raw_gen_path") or seg.get("gen_path")
    if not raw or not Path(raw).is_file():
        emit(type="error", msg="no dubbed clip yet — dub this segment first")
        return 1
    if not seg.get("raw_gen_path"):
        seg["raw_gen_path"] = raw

    if abs(factor - 1.0) <= 0.01:
        out = Path(raw)
    else:
        out_dir = DUB_ROOT / proj / "stretched_clips"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"seg_{line_id}_{factor:.2f}x.wav"
        time_stretch(raw, out, factor)

    info = sf.info(str(out))
    gen_dur = round(info.frames / float(info.samplerate), 3)
    seg["gen_path"] = str(out)
    seg["gen_dur"] = gen_dur
    seg["speed"] = round(factor, 3)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    emit(type="line-audio", line_id=line_id, audio=str(out), gen_dur=gen_dur, speed=seg["speed"], msg=f"stretched {factor:.2f}x")
    emit(type="segment-updated", line_id=line_id, segment=seg)
    emit(type="done", output=str(out))
    return 0


def op_split_segment(spec: dict) -> int:
    """Split a segment into two consecutive segments at split_at (or midpoint)."""
    proj = spec.get("project") or ""
    line_id = str(spec.get("line_id") or "")
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    segs = data.get("segments") or []
    idx = next((i for i, s in enumerate(segs) if str(s.get("id")) == line_id), None)
    if idx is None:
        emit(type="error", msg=f"line {line_id} not found")
        return 1
    orig = segs[idx]
    s_t, e_t = float(orig.get("start") or 0), float(orig.get("end") or 0)
    if e_t - s_t < 0.6:
        emit(type="error", msg="segment too short to split")
        return 1
    mid = float(spec.get("split_at") or ((s_t + e_t) / 2.0))
    mid = round(max(s_t + 0.25, min(e_t - 0.25, mid)), 3)
    max_id = max((int(s.get("id") or 0) for s in segs), default=0)
    second = dict(orig)
    second["id"] = max_id + 1
    second["start"] = mid
    second["end"] = round(e_t, 3)
    second["gen_path"] = None
    second["raw_gen_path"] = None
    second["gen_dur"] = 0.0
    second["dub_start"] = None
    second["src_clip"] = ""
    orig["end"] = mid
    orig["gen_path"] = None
    orig["raw_gen_path"] = None
    orig["gen_dur"] = 0.0
    segs.insert(idx + 1, second)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return op_script(spec)


def op_project_meta(spec: dict) -> int:
    """Update project language and settings (hindi_style, voice_engine, bg_gain, duck_db)."""
    proj = spec.get("project") or ""
    path = _project_file(proj)
    if not path.is_file():
        emit(type="error", msg=f"no such project: {proj}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("language") is not None:
        data["language"] = None if spec["language"] == "auto" else str(spec["language"])
    st = data.setdefault("settings", {})
    for k in ("source_lang", "hindi_style", "voice_engine", "separator", "asr_model",
              "bg_gain", "duck_db", "ref_mode", "use_emotion", "pitch_match",
              "style_match", "clone_check", "clone_check_threshold",
              "pitch_match_max_semitones", "auto_speed"):
        if k in spec and spec[k] is not None:
            st[k] = None if (k == "source_lang" and spec[k] == "auto") else spec[k]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    emit(type="meta-saved", project=proj, language=data.get("language"), settings=st)
    return 0


def op_rediarize(spec: dict) -> int:
    """Re-run speaker detection on an existing project — no transcription."""
    proj = spec.get("project") or ""
    dubber, _data = _dubber_for(proj)
    if spec.get("speakers"):
        dubber.settings.speakers = int(spec["speakers"])
    if spec.get("threshold"):
        dubber.settings.diar_threshold = float(spec["threshold"])
    emit(type="stage", i=1, n=1, msg="listening for speakers...")
    dubber.diarize(on_event=lambda k, i, n, m, **extra: emit(type=k, i=i, n=n, msg=m, **extra))
    dubber.save_project()
    emit(type="done", output=f"{len(dubber.speakers)} speaker(s)")
    return 0


def op_faces(spec: dict) -> int:
    """Find (or re-find) a face for every speaker, using only their own lines."""
    dubber, _data = _dubber_for(spec.get("project") or "")
    if spec.get("speakers"):
        dubber.settings.speakers = int(spec["speakers"])
    found = dubber.make_avatars()
    dubber.save_project()
    emit(type="avatars", items=[{"speaker": k, **v} for k, v in found.items()])
    emit(type="done", output=f"{len(found)} speaker face(s)")
    return 0


def op_capture_face(spec: dict) -> int:
    """Take the face on screen at `time` and give it to `speaker`."""
    project = spec.get("project") or ""
    speaker = spec.get("speaker") or ""
    stamp = float(spec.get("time") or 0)
    dubber, _data = _dubber_for(project)
    if speaker not in dubber.speakers:
        emit(type="error", msg=f"no such speaker: {speaker}")
        return 1
    from dub.faces import face_at

    video = dubber.info.get("video") or str(dubber.video)
    path = face_at(video, stamp, dubber.work / "avatars" / f"{speaker}.jpg")
    if not path:
        emit(type="error", msg=f"no face found at {stamp:.2f}s")
        return 1
    dubber.speakers[speaker].avatar = path
    dubber.speakers[speaker].avatar_group = ""
    dubber.save_project()
    emit(type="avatar", speaker=speaker, avatar=path, group="")
    emit(type="done", output=path)
    return 0


def op_set_avatar(spec: dict) -> int:
    """Use an image file as a speaker's face."""
    import shutil

    project = spec.get("project") or ""
    speaker = spec.get("speaker") or ""
    image = spec.get("image") or ""
    dubber, _data = _dubber_for(project)
    if speaker not in dubber.speakers:
        emit(type="error", msg=f"no such speaker: {speaker}")
        return 1
    if not image or not Path(image).is_file():
        emit(type="error", msg=f"no such image: {image}")
        return 1
    out_dir = dubber.work / "avatars"
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{speaker}.jpg"
    try:
        from PIL import Image as _Image

        _Image.open(image).convert("RGB").resize((160, 160)).save(dest, quality=92)
    except Exception:  # noqa: BLE001
        shutil.copyfile(image, dest)
    dubber.speakers[speaker].avatar = str(dest)
    dubber.speakers[speaker].avatar_group = ""
    dubber.save_project()
    emit(type="avatar", speaker=speaker, avatar=str(dest), group="")
    emit(type="done", output=str(dest))
    return 0


def op_pick_face(spec: dict) -> int:
    """Use one of the detected candidate faces for a speaker."""
    import shutil

    project = spec.get("project") or ""
    speaker = spec.get("speaker") or ""
    cluster = spec.get("cluster")
    dubber, _data = _dubber_for(project)
    if speaker not in dubber.speakers:
        emit(type="error", msg=f"no such speaker: {speaker}")
        return 1
    cand_file = dubber.work / "avatars" / "candidates.json"
    group_file = dubber.work / "avatars" / "groups.json"
    source = None
    if cand_file.is_file():
        data = json.loads(cand_file.read_text(encoding="utf-8"))
        options = data.get(speaker) or []
        chosen = next((o for o in options if str(o.get("cluster")) == str(cluster)), None)
        if chosen is not None:
            source = Path(chosen["avatar"])
    # Any face group can be assigned to any speaker by hand — show its cover.
    if source is None and group_file.is_file():
        groups = (json.loads(group_file.read_text(encoding="utf-8")).get("groups") or [])
        hit = next((g for g in groups if str(g.get("id")) == str(cluster)), None)
        if hit is not None:
            source = Path(hit["cover"])
    if source is None or not source.is_file():
        if not cand_file.is_file() and not group_file.is_file():
            emit(type="error", msg="no face candidates yet — run faces first")
        else:
            emit(type="error", msg=f"no face group {cluster} found")
        return 1
    dest = dubber.work / "avatars" / f"{speaker}.jpg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    dubber.speakers[speaker].avatar = str(dest)
    dubber.speakers[speaker].avatar_group = str(cluster)
    dubber.save_project()
    emit(type="avatar", speaker=speaker, avatar=str(dest), group=str(cluster))
    emit(type="done", output=str(dest))
    return 0


def op_merge_speakers(spec: dict) -> int:
    """Fold one speaker into another (same character split by diarization)."""
    project = spec.get("project") or ""
    src = spec.get("from") or ""
    dst = spec.get("into") or ""
    dubber, _data = _dubber_for(project)
    if src not in dubber.speakers or dst not in dubber.speakers:
        emit(type="error", msg=f"no such speaker: {src if src not in dubber.speakers else dst}")
        return 1
    if src == dst:
        emit(type="error", msg="cannot merge a speaker into itself")
        return 1
    moved = 0
    for seg in dubber.segments:
        if seg.speaker == src:
            seg.speaker = dst
            moved += 1
    keep = dubber.speakers[dst]
    drop = dubber.speakers.pop(src)
    keep.segments = (keep.segments or 0) + (drop.segments or 0)
    if not keep.avatar and drop.avatar:
        keep.avatar = drop.avatar
        keep.avatar_group = drop.avatar_group
    dubber.save_project()
    emit(type="speakers-merged", **{"from": src, "into": dst}, moved=moved)
    emit(type="done", output=f"{moved} line(s) moved {src} -> {dst}")
    return 0


def op_merge_face_groups(spec: dict) -> int:
    """Fold one face group into another (same person, different shots)."""
    import shutil

    project = spec.get("project") or ""
    source = str(spec.get("source") or spec.get("from") or "")
    target = str(spec.get("target") or spec.get("into") or "")
    if not source or not target:
        emit(type="error", msg="source and target group are required")
        return 1
    if source == target:
        emit(type="error", msg="cannot merge a face group into itself")
        return 1
    dubber, _data = _dubber_for(project)
    base = dubber.work / "avatars"
    group_file = base / "groups.json"
    if not group_file.is_file():
        emit(type="error", msg="no face groups yet — run faces first")
        return 1
    data = json.loads(group_file.read_text(encoding="utf-8"))
    groups = data.get("groups") or []
    src = next((g for g in groups if str(g.get("id")) == source), None)
    dst = next((g for g in groups if str(g.get("id")) == target), None)
    if src is None or dst is None:
        emit(type="error", msg=f"no such face group: {source if src is None else target}")
        return 1

    dst["faces"] = int(dst.get("faces") or 0) + int(src.get("faces") or 0)
    counts = dict(dst.get("speaker_counts") or {})
    for key, value in (src.get("speaker_counts") or {}).items():
        counts[key] = int(counts.get(key) or 0) + int(value or 0)
    dst["speaker_counts"] = counts
    dst["speakers"] = sorted(counts, key=lambda k: -int(counts[k]))
    dst["first"] = min(float(dst.get("first") or 0), float(src.get("first") or 0))
    dst["last"] = max(float(dst.get("last") or 0), float(src.get("last") or 0))
    groups = [g for g in groups if str(g.get("id")) != source]
    data["groups"] = groups

    # candidates per speaker: fold the merged group's option into the target
    cand_file = base / "candidates.json"
    if cand_file.is_file():
        cands = json.loads(cand_file.read_text(encoding="utf-8"))
        totals = {str(g.get("id")): int(g.get("faces") or 0) for g in groups}
        for speaker, options in cands.items():
            merged: list[dict] = []
            by_cluster: dict[str, dict] = {}
            for opt in options or []:
                cl = str(opt.get("cluster"))
                if cl == source:
                    cl = target
                if cl in by_cluster:
                    row = by_cluster[cl]
                    row["faces"] = int(row.get("faces") or 0) + int(opt.get("faces") or 0)
                    row["share"] = round(float(row.get("share") or 0.0) + float(opt.get("share") or 0.0), 2)
                    continue
                row = dict(opt)
                row["cluster"] = cl
                row["group"] = cl
                row["group_faces"] = totals.get(cl, int(row.get("faces") or 0))
                by_cluster[cl] = row
                merged.append(row)
            merged.sort(key=lambda o: -int(o.get("faces") or 0))
            cands[speaker] = merged
        cand_file.write_text(json.dumps(cands, indent=1), encoding="utf-8")

    # speakers whose avatar came from the absorbed group follow the target's face
    cover = Path(str(dst.get("cover") or ""))
    for key, sp in dubber.speakers.items():
        if str(getattr(sp, "avatar_group", "")) == source:
            if cover.is_file():
                dest = base / f"{key}.jpg"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cover, dest)
                sp.avatar = str(dest)
            sp.avatar_group = target

    group_file.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    dubber.save_project()
    emit(type="groups-merged", source=source, target=target)
    emit(type="done", output=f"merged face group {source} into {target}")
    return 0


OPS = {
    "dub": op_dub,
    "auto_dub": op_auto_dub,
    "episodes": op_episodes,
    "script": op_script,
    "models": op_models,
    "download": op_download,
    "batch": op_batch,
    "translit": op_translit,
    "queue": op_queue,
    "scan": op_scan,
    "english": op_english,
    "retranslate": op_retranslate,
    "rediarize": op_rediarize,
    "faces": op_faces,
    "capture_face": op_capture_face,
    "set_avatar": op_set_avatar,
    "pick_face": op_pick_face,
    "merge_speakers": op_merge_speakers,
    "merge_face_groups": op_merge_face_groups,
    "stage": op_stage,
    "set_timing": op_set_timing,
    "new_project": op_new_project,
    "delete_project": op_delete_project,
    "stats_loop": op_stats_loop,
    "save_line": op_save_line,
    "line_audio": op_line_audio,
    "update_segment": op_update_segment,
    "auto_layers": op_auto_layers,
    "process_queue": op_process_queue,
    "create_segment": op_create_segment,
    "extract_segment": op_extract_segment,
    "translate_segment": op_translate_segment,
    "delete_segment": op_delete_segment,
    "restore_segment": op_restore_segment,
    "set_muted_layers": op_set_muted_layers,
    "delete_layer": op_delete_layer,
    "voices": op_voices,
    "save_voice": op_save_voice,
    "add_speaker": op_add_speaker,
    "delete_speaker": op_delete_speaker,
    "update_speaker": op_update_speaker,
    "stretch_segment": op_stretch_segment,
    "split_segment": op_split_segment,
    "project_meta": op_project_meta,
}


def _release_runtime_models() -> None:
    """Stop bridge processes and drop GPU caches after an engine job."""
    try:
        from dub.tts_xtts import shutdown_engines

        shutdown_engines()
    except Exception:  # noqa: BLE001
        pass
    try:
        import audio8_core

        audio8_core.unload_engine()
    except Exception:  # noqa: BLE001
        pass
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:  # noqa: BLE001
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Dub Studio headless engine")
    parser.add_argument("--job", required=True, help="job json path, or - for a self-check")
    args = parser.parse_args()

    if args.job == "-":
        emit(type="ok", msg="engine ready", root=str(ROOT))
        return 0

    spec = json.loads(Path(args.job).read_text(encoding="utf-8-sig"))
    op = spec.get("op") or "dub"
    handler = OPS.get(op)
    if handler is None:
        emit(type="error", msg=f"unknown op: {op}")
        return 2
    rc = 1
    try:
        rc = handler(spec)
        return rc
    except Exception as exc:  # noqa: BLE001
        emit(type="error", msg=f"{type(exc).__name__}: {exc}")
        traceback.print_exc(file=sys.stderr)
        rc = 1
        return rc
    finally:
        # Always release bridge VRAM, even when a handler raised or was cancelled
        # between model use and its normal close path.
        _release_runtime_models()


if __name__ == "__main__":
    raise SystemExit(main())
