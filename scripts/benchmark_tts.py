"""Benchmark Dub Studio voice engines on real episode lines.

Run with the main engine venv:

    .venv\\Scripts\\python.exe rust-app\\scripts\\benchmark_tts.py --engines voxcpm,xtts,audio8

Measures per engine:
  * load latency, generation latency / RTF
  * GPU memory before, at peak, and after ``close()`` (verifies VRAM release)
  * Whisper-large-v3 round-trip word error rate on the generated Hindi
  * WavLM x-vector cosine similarity to the target speaker's reference clip

Audio + report.json are written under <root>/outputs/benchmark_tts/.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import statistics
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve()
ENGINE_DIR = HERE.parents[1] / "engine"
sys.path.insert(0, str(ENGINE_DIR))

from dub.config import DUB_ROOT, Settings  # noqa: E402
from dub.tts_xtts import make_tts  # noqa: E402

DEFAULT_PROJECT = "Mob.Psycho.100.S01E01.1080p.Blu-Ray.10-Bit.Dual-Audio.TrueHD.x265-iAHD"
DEFAULT_LINES = "4,34,33,144"


def gpu_used_mb() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=15,
        )
        return int(out.strip().splitlines()[0].strip())
    except Exception:  # noqa: BLE001
        return -1


class GpuMonitor:
    def __init__(self, interval: float = 0.35):
        self.interval = interval
        self.stop = threading.Event()
        self.samples: list[int] = []
        self.base = gpu_used_mb()
        self.peak_seen_outside = self.base
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop.is_set():
            v = gpu_used_mb()
            if v >= 0:
                self.samples.append(v)
            self.stop.wait(self.interval)

    def start(self):
        self.thread.start()
        return self

    def snapshot(self) -> int:
        return gpu_used_mb()

    def peak(self) -> int:
        vals = [self.base, self.peak_seen_outside] + self.samples
        return max(vals)

    def halt(self):
        self.stop.set()
        self.thread.join(timeout=5)


def normalize_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\u200c", "").replace("\u200d", "")
    text = text.replace("\u0964", " ").replace("\u0965", " ")
    text = text.lower()
    text = re.sub(r"[^0-9a-z\u0900-\u097F]+", " ", text)
    return [w for w in text.split() if w]


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> float:
    r, h = normalize_words(ref), normalize_words(hyp)
    if not r:
        return 0.0
    return edit_distance(r, h) / len(r)


def run_engine(engine: str, specs: list[dict], out_dir: Path) -> dict:
    audio_dir = out_dir / "audio" / engine
    audio_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache" / engine
    if cache_dir.exists():
        import shutil
        shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings()
    settings.voice_engine = engine
    result = {"engine": engine, "lines": [], "ok": False}
    mon = GpuMonitor().start()
    result["vram_base_mb"] = mon.base
    tts = None
    try:
        mon.base = gpu_used_mb()
        result["vram_base_mb"] = mon.base
        t0 = time.perf_counter()
        tts = make_tts(settings, cache_dir)
        if hasattr(tts, "ensure"):
            if not tts.ensure(wait=420.0):
                raise RuntimeError("engine bridge did not become ready in 420 s")
            result["load_mode"] = "bridge"
        else:
            tts.load()
            result["load_mode"] = "in-process"
        result["load_s"] = round(time.perf_counter() - t0, 2)
        time.sleep(0.7)
        result["vram_after_load_mb"] = mon.snapshot()
        result["vram_base_mb"] = mon.base

        for i, sp in enumerate(specs, 1):
            text = sp["hi_text"]
            ref = sp["reference"]
            ref_text = sp.get("reference_text") or ""
            t = time.perf_counter()
            try:
                if engine == "audio8":
                    path = tts.synthesize(text, sp["speaker"], ref, ref_text)
                else:
                    path = tts.synthesize(text, sp["speaker"], ref, ref_text, speed=1.0)
                elapsed = time.perf_counter() - t
                import soundfile as sf
                info = sf.info(str(path))
                dur = info.frames / float(info.samplerate)
                final_audio = audio_dir / f"line_{sp['id']}_{sp['speaker']}.wav"
                if Path(path).resolve() != final_audio.resolve():
                    import shutil
                    shutil.copyfile(path, final_audio)
                row = {
                    "id": sp["id"], "speaker": sp["speaker"], "text": text,
                    "wav": str(final_audio), "gen_s": round(elapsed, 2),
                    "audio_s": round(dur, 2), "sr": info.samplerate,
                    "rtf": round(elapsed / max(dur, 0.01), 3),
                    "ok": True,
                }
            except Exception as exc:  # noqa: BLE001
                row = {
                    "id": sp["id"], "speaker": sp["speaker"], "text": text,
                    "ok": False, "error": f"{type(exc).__name__}: {exc}",
                    "gen_s": round(time.perf_counter() - t, 2),
                }
            result["lines"].append(row)
            print(f"[{engine}] {i}/{len(specs)} line {sp['id']}: "
                  f"{row.get('gen_s')}s -> {row.get('audio_s')}s audio, ok={row['ok']}", flush=True)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[{engine}] FAILED: {result['error']}", flush=True)
    finally:
        result["vram_peak_seen_mb"] = mon.peak()
        if tts is not None:
            try:
                t0 = time.perf_counter()
                tts.close()
                result["close_s"] = round(time.perf_counter() - t0, 2)
            except Exception as exc:
                result["close_error"] = f"{type(exc).__name__}: {exc}"
        time.sleep(3.5)
        result["vram_after_close_mb"] = mon.snapshot()
        base = result.get("vram_base_mb", mon.base)
        result["peak_delta_mb"] = result["vram_peak_seen_mb"] - base
        result["after_close_delta_mb"] = result["vram_after_close_mb"] - base
        result["port_7871_open"] = _port_open(7871)
        result["port_7872_open"] = _port_open(7872)
        mon.halt()

    ok_rows = [r for r in result["lines"] if r.get("ok")]
    result["ok"] = bool(result.get("load_s") is not None and len(ok_rows) == len(specs))
    if ok_rows:
        result["summary"] = {
            "load_s": result.get("load_s"),
            "mean_gen_s": round(statistics.mean(r["gen_s"] for r in ok_rows), 2),
            "mean_audio_s": round(statistics.mean(r["audio_s"] for r in ok_rows), 2),
            "mean_rtf": round(statistics.mean(r["rtf"] for r in ok_rows), 3),
            "peak_delta_mb": result.get("peak_delta_mb"),
            "after_close_delta_mb": result.get("after_close_delta_mb"),
            "close_s": result.get("close_s"),
        }
    return result


def _port_open(port: int) -> bool:
    import socket
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def evaluate(results: list[dict], out_dir: Path) -> None:
    """ASR WER + speaker similarity, loading one model at a time and releasing it."""
    import torch
    import soundfile as sf
    from scipy.signal import resample_poly
    from dub.asr import WhisperASR
    from dub.diarize import Diarizer

    rows = [(res["engine"], row) for res in results for row in res["lines"] if row.get("ok")]
    if not rows:
        return
    print("[eval] loading Whisper large-v3 for intelligibility ...", flush=True)
    asr = WhisperASR(model_id="openai/whisper-large-v3")
    t0 = time.perf_counter()
    asr.load()
    print(f"[eval] Whisper loaded in {time.perf_counter()-t0:.1f}s", flush=True)
    for engine, row in rows:
        wav, sr = sf.read(row["wav"], dtype="float32", always_2d=True)
        mono = wav.mean(axis=1)
        if int(sr) != 16000:
            import math
            g = math.gcd(int(sr), 16000)
            mono = resample_poly(mono, 16000 // g, int(sr) // g).astype("float32")
        t = time.perf_counter()
        try:
            hyp = asr.transcribe_clip(mono.astype("float32"), sr, language="hi")
        except Exception as exc:  # noqa: BLE001
            hyp = ""
            row["asr_error"] = f"{type(exc).__name__}: {exc}"
        row["asr_text"] = hyp
        row["asr_s"] = round(time.perf_counter() - t, 2)
        row["wer"] = round(wer(row["text"], hyp), 3)
        print(f"[eval] {engine} line {row['id']}: WER {row['wer']:.2f} | {hyp[:80]}", flush=True)
    # free Whisper before loading the speaker model
    try:
        asr._pipe = None
    except Exception:  # noqa: BLE001
        pass
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

    print("[eval] loading WavLM speaker model ...", flush=True)
    diar = Diarizer()
    diar.load()
    ref_cache: dict[str, object] = {}

    def emb(path: str, cache_key: str | None = None):
        if cache_key and cache_key in ref_cache:
            return ref_cache[cache_key]
        wav, sr = sf.read(path, dtype="float32", always_2d=True)
        mono = wav.mean(axis=1)
        if sr != 16000:
            import math
            g = math.gcd(int(sr), 16000)
            mono = resample_poly(mono, 16000 // g, int(sr) // g).astype("float32")
        e = diar.embed(mono, 16000)
        if cache_key:
            ref_cache[cache_key] = e
        return e

    for engine, row in rows:
        # speaker reference is stored per result line as ref_path in specs
        ref = row["ref"]
        try:
            e_ref = emb(ref, ref)
            e_gen = emb(row["wav"])
            row["speaker_cos"] = round(float((e_ref * e_gen).sum()), 4)
        except Exception as exc:  # noqa: BLE001
            row["speaker_cos_error"] = f"{type(exc).__name__}: {exc}"
        print(f"[eval] {engine} line {row['id']}: speaker cosine {row.get('speaker_cos')}", flush=True)
    try:
        diar._model = None
        diar._fe = None
    except Exception:  # noqa: BLE001
        pass
    gc.collect()
    torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=DEFAULT_PROJECT)
    ap.add_argument("--lines", default=DEFAULT_LINES)
    ap.add_argument("--engines", default="voxcpm,xtts,audio8")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    project_json = DUB_ROOT / args.project / "project.json"
    data = json.loads(project_json.read_text(encoding="utf-8"))
    segs = {str(s.get("id")): s for s in data.get("segments") or []}
    speakers = data.get("speakers") or {}
    specs = []
    for lid in [x.strip() for x in args.lines.split(",") if x.strip()]:
        seg = segs.get(lid)
        if not seg:
            raise SystemExit(f"line {lid} not found")
        speaker = seg["speaker"]
        info = speakers.get(speaker) or {}
        specs.append({
            "id": lid, "speaker": speaker,
            "hi_text": (seg.get("hi_text") or "").strip(),
            "reference": info.get("reference"),
            "reference_text": info.get("reference_text") or "",
        })
    out_dir = Path(args.out) if args.out else Path(r"J:\Audio8-TTS\outputs\benchmark_tts")
    out_dir.mkdir(parents=True, exist_ok=True)
    print("benchmark lines:", [(s["id"], s["speaker"], len(s["hi_text"])) for s in specs], flush=True)

    results = []
    for engine in [e.strip() for e in args.engines.split(",") if e.strip()]:
        print(f"\n=== {engine} ===", flush=True)
        res = run_engine(engine, specs, out_dir)
        results.append(res)
        # persist incremental results (before evaluation)
        (out_dir / "report.json").write_text(
            json.dumps({"project": args.project, "specs": specs, "engines": results}, indent=2, ensure_ascii=False),
            encoding="utf-8")
        time.sleep(1.5)

    # eval metadata: keep ref path per row for similarity
    by_key = {(s["id"], s["speaker"]): s for s in specs}
    for res in results:
        for row in res["lines"]:
            if row.get("ok"):
                row["ref"] = by_key[(str(row["id"]), row["speaker"])]["reference"]

    evaluate(results, out_dir)

    # summaries with quality metrics
    for res in results:
        ok_rows = [r for r in res["lines"] if r.get("ok")]
        if not ok_rows:
            continue
        def mean(key: str):
            vals = [r[key] for r in ok_rows if isinstance(r.get(key), (int, float))]
            return round(statistics.mean(vals), 4) if vals else None
        res["summary"] = {
            "load_s": res.get("load_s"),
            "mean_gen_s": round(statistics.mean(r["gen_s"] for r in ok_rows), 2),
            "mean_audio_s": round(statistics.mean(r["audio_s"] for r in ok_rows), 2),
            "mean_rtf": round(statistics.mean(r["rtf"] for r in ok_rows), 3),
            "mean_wer": mean("wer"),
            "mean_speaker_cos": mean("speaker_cos"),
            "peak_delta_mb": res.get("peak_delta_mb"),
            "after_close_delta_mb": res.get("after_close_delta_mb"),
            "close_s": res.get("close_s"),
            "ports_closed": not (res.get("port_7871_open") or res.get("port_7872_open")),
        }
        print(f"SUMMARY {res['engine']}: {json.dumps(res['summary'], ensure_ascii=False)}", flush=True)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "project": args.project, "specs": specs, "engines": results,
        "notes": "weights smoke-timed on this GPU; WavLM cosine is app's x-vector (not a trained verification score)",
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nreport:", out_dir / "report.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
