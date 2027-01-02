"""Machine translation to Hindi with NLLB-200 (local, offline)."""

from __future__ import annotations

import os

# whisper / ISO-639-1 -> NLLB-200 language codes
NLLB_CODES = {
    "ja": "jpn_Jpan",
    "en": "eng_Latn",
    "zh": "zho_Hans",
    "ko": "kor_Hang",
    "ru": "rus_Cyrl",
    "ar": "arb_Arab",
    "th": "tha_Thai",
    "vi": "vie_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "id": "ind_Latn",
    "ms": "zms_Latn",
    "nl": "nld_Latn",
    "pl": "pol_Latn",
    "tr": "tur_Latn",
    "uk": "ukr_Cyrl",
    "cs": "ces_Latn",
    "fi": "fin_Latn",
    "sv": "swe_Latn",
    "no": "nob_Latn",
    "hi": "hin_Deva",
}
TARGET_CODE = "hin_Deva"


def nllb_code(lang: str | None, default: str = "jpn_Jpan") -> str:
    if not lang:
        return default
    return NLLB_CODES.get(lang.lower()[:2], default)


class Translator:
    """NLLB-200 seq2seq translator, batched."""

    def __init__(self, model_id: str = "facebook/nllb-200-distilled-600M", src_lang: str = "jpn_Jpan",
                 tgt_lang: str = TARGET_CODE):
        self.model_id = model_id
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self._tok = None
        self._model = None
        self._device = None

    def load(self):
        if self._model is not None:
            return self
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[translate] loading {self.model_id} ({self.src_lang} -> {self.tgt_lang}) ...", flush=True)
        self._tok = AutoTokenizer.from_pretrained(self.model_id, src_lang=self.src_lang)
        self._model = (
            AutoModelForSeq2SeqLM.from_pretrained(
                self.model_id, dtype=torch.float16 if device == "cuda" else torch.float32
            )
            .to(device)
            .eval()
        )
        self._device = device
        return self

    def translate_batch(self, texts: list[str], batch_size: int = 8, num_beams: int = 4) -> list[str]:
        self.load()
        import torch

        target_id = self._tok.convert_tokens_to_ids(self.tgt_lang)
        out: list[str] = []
        total = len(texts)
        for start in range(0, total, batch_size):
            batch = texts[start: start + batch_size]
            if start % 40 == 0:
                print(f"[translate] {start}/{total}", flush=True)
            enc = self._tok(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(self._device)
            with torch.inference_mode():
                generated = self._model.generate(
                    **enc,
                    forced_bos_token_id=target_id,
                    max_new_tokens=256,
                    num_beams=num_beams,
                    length_penalty=1.0,
                )
            out.extend(t.strip() for t in self._tok.batch_decode(generated, skip_special_tokens=True))
        return out

# ---------------------------------------------------------------------------
# Hy-MT3 (Tencent, Nov 2026): 102-language translator, 1.8B / 7B / 30B-A3B MoE.
# It is a prompted decoder-only model, not a seq2seq one: no forced_bos_token_id,
# it needs a chat template and plain generation.
# ---------------------------------------------------------------------------
HY_MT3_REPOS = {
    "hy-mt3": "tencent/Hy-MT3-1.8B",          # shorthand -> the light model
    "hy-mt3-1.8b": "tencent/Hy-MT3-1.8B",
    "hy-mt3-7b": "tencent/Hy-MT3-7B",
    "hy-mt3-30b-a3b": "tencent/Hy-MT3-30B-A3B",
    "tencent/hy-mt3-1.8b": "tencent/Hy-MT3-1.8B",
    "tencent/hy-mt3-7b": "tencent/Hy-MT3-7B",
    "tencent/hy-mt3-30b-a3b": "tencent/Hy-MT3-30B-A3B",
}

# approximate bf16 VRAM, GB (for the load-time warning)
HY_MT3_VRAM_GB = {"1.8B": 3.7, "7B": 15.2, "30B-A3B": 60.0}

# ISO-639-1 -> the full English name Hy-MT3 expects in its prompt
LANG_NAMES = {
    "af": "Afrikaans", "am": "Amharic", "ar": "Arabic", "as": "Assamese", "az": "Azerbaijani",
    "be": "Belarusian", "bg": "Bulgarian", "bn": "Bengali", "bo": "Tibetan", "ca": "Catalan",
    "ceb": "Cebuano", "cs": "Czech", "cy": "Welsh", "da": "Danish", "de": "German",
    "el": "Greek", "en": "English", "eo": "Esperanto", "es": "Spanish", "et": "Estonian",
    "eu": "Basque", "fa": "Persian", "fi": "Finnish", "fr": "French", "ga": "Irish",
    "gd": "Scottish Gaelic", "gl": "Galician", "gu": "Gujarati", "he": "Hebrew",
    "hi": "Hindi", "hr": "Croatian", "ht": "Haitian Creole", "hu": "Hungarian",
    "hy": "Armenian", "id": "Indonesian", "is": "Icelandic", "it": "Italian",
    "ja": "Japanese", "jv": "Javanese", "ka": "Georgian", "kk": "Kazakh", "km": "Khmer",
    "kn": "Kannada", "ko": "Korean", "ku": "Kurdish", "ky": "Kyrgyz", "lb": "Luxembourgish",
    "lo": "Lao", "lt": "Lithuanian", "lv": "Latvian", "mg": "Malagasy", "mk": "Macedonian",
    "ml": "Malayalam", "mn": "Mongolian", "mr": "Marathi", "ms": "Malay", "mt": "Maltese",
    "my": "Burmese", "nb": "Norwegian", "ne": "Nepali", "nl": "Dutch", "nn": "Norwegian Nynorsk",
    "or": "Odia", "pa": "Punjabi", "pl": "Polish", "ps": "Pashto", "pt": "Portuguese",
    "ro": "Romanian", "ru": "Russian", "sa": "Sanskrit", "sd": "Sindhi", "si": "Sinhala",
    "sk": "Slovak", "sl": "Slovenian", "so": "Somali", "sq": "Albanian", "sr": "Serbian",
    "su": "Sundanese", "sv": "Swedish", "sw": "Swahili", "ta": "Tamil", "te": "Telugu",
    "tg": "Tajik", "th": "Thai", "tl": "Filipino", "tr": "Turkish", "tt": "Tatar",
    "uk": "Ukrainian", "ur": "Urdu", "uz": "Uzbek", "vi": "Vietnamese", "yue": "Cantonese",
    "zh": "Chinese",
}
_NLLB_TO_ISO = {code: iso for iso, code in NLLB_CODES.items()}


def is_hy_mt3(model_id: str) -> bool:
    """True for 'hy-mt3', 'tencent/Hy-MT3-7B', or a local path holding one."""
    return "hy-mt3" in str(model_id).lower().replace("_", "-")


def hy_mt3_repo(model_id: str) -> str:
    """Map a shorthand ('hy-mt3-7b') or a full repo id to a HF repo id."""
    key = str(model_id).strip().lower()
    if key in HY_MT3_REPOS:
        return HY_MT3_REPOS[key]
    return str(model_id)


def _hy_cache_roots() -> list:
    """All plausible Hugging Face hub cache folders, most specific first."""
    from pathlib import Path

    roots = []
    if os.environ.get("HF_HUB_CACHE"):
        roots.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]) / "hub")
    try:
        from .config import ROOT
        roots.append(ROOT / "hf-cache" / "hub")
    except Exception:  # noqa: BLE001
        pass
    try:
        from huggingface_hub import constants as _hc
        if getattr(_hc, "HF_HUB_CACHE", None):
            roots.append(Path(_hc.HF_HUB_CACHE))
    except Exception:  # noqa: BLE001
        pass
    return roots


def _hy_local_snapshot_once(repo_id: str, reasons: list | None = None):
    """One complete pass over the local Hy-MT3 snapshot candidates.

    Loading by repo id can re-resolve the Hub ref; a transient/corrupt config
    resolution then raises AutoConfig 'Unrecognized model'. A validated local
    snapshot path is deterministic and works offline.
    """
    import json
    import time
    from pathlib import Path

    def note(message: str) -> None:
        if reasons is not None:
            reasons.append(message)

    repo_name = "models--" + repo_id.replace("/", "--")
    seen = set()
    for hub in _hy_cache_roots():
        try:
            hub = Path(hub).resolve()
        except Exception as exc:  # noqa: BLE001
            note(f"{hub}: path resolution failed ({type(exc).__name__}: {exc})")
            continue
        key = str(hub).lower()
        if key in seen:
            continue
        seen.add(key)
        repo_dir = hub / repo_name
        snap_root = repo_dir / "snapshots"
        if not snap_root.is_dir():
            note(f"{hub}: no snapshots folder for {repo_id}")
            continue
        candidates = []
        # Hugging Face keeps the current revision in refs/main. Try that exact
        # snapshot first so a transient directory-listing problem cannot hide it.
        ref_file = repo_dir / "refs" / "main"
        try:
            if ref_file.is_file():
                rev = ref_file.read_text(encoding="utf-8").strip()
                if rev:
                    # Do not gate this on is_dir(): validate it by reading the
                    # config below so a transient stat failure cannot hide it.
                    candidates.append(snap_root / rev)
        except Exception as exc:  # noqa: BLE001
            note(f"{hub}: refs/main unreadable ({type(exc).__name__}: {exc})")
        try:
            for snap in sorted(snap_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if snap not in candidates:
                    candidates.append(snap)
        except Exception as exc:  # noqa: BLE001
            note(f"{snap_root}: snapshot listing failed ({type(exc).__name__}: {exc})")
        if not candidates:
            note(f"{hub}: no snapshot directories")
        for snap in candidates:
            cfg = snap / "config.json"
            data = None
            last_exc = None
            for _attempt in range(3):
                try:
                    data = json.loads(cfg.read_text(encoding="utf-8-sig"))
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    time.sleep(0.15)
            if data is None:
                note(f"{snap}: config.json unreadable ({type(last_exc).__name__}: {last_exc})")
                continue
            if not data.get("model_type"):
                note(f"{snap}: config.json has no model_type")
                continue
            weights = ("model.safetensors", "model.safetensors.index.json",
                       "pytorch_model.bin", "pytorch_model.bin.index.json")
            w_exc = None
            for _attempt in range(3):
                try:
                    if any((snap / w).is_file() for w in weights):
                        return snap
                    w_exc = None
                except Exception as exc:  # noqa: BLE001
                    w_exc = exc
                time.sleep(0.15)
            if w_exc is not None:
                note(f"{snap}: model weights unreadable ({type(w_exc).__name__}: {w_exc})")
            else:
                note(f"{snap}: model weights missing")
    return None


def _hy_local_snapshot(repo_id: str, reasons: list | None = None):
    """Resolve a validated local snapshot, retrying the whole lookup 3 times.

    The retries cover transient failures in refs/main resolution, directory
    listing, config reading and weight checks before we ever consider the
    remote repo-id path.
    """
    import time

    collected = []
    for attempt in range(3):
        pass_issues = []
        snap = _hy_local_snapshot_once(repo_id, pass_issues)
        if snap is not None:
            if reasons is not None:
                reasons.extend(pass_issues)
            return snap
        collected.extend(pass_issues)
        if attempt < 2:
            time.sleep(0.2 * (attempt + 1))
    if reasons is not None:
        for message in dict.fromkeys(collected):
            reasons.append(message)
    return None


def hy_mt3_lang(code: str | None, default: str = "Japanese") -> str:
    """'ja', 'jpn_Jpan' or 'Japanese' -> the name Hy-MT3 wants in the prompt."""
    if not code:
        return default
    text = str(code).strip()
    if text in LANG_NAMES.values():
        return text
    if text in _NLLB_TO_ISO:
        return LANG_NAMES.get(_NLLB_TO_ISO[text], default)
    return LANG_NAMES.get(text.lower()[:2], default)


class HyMT3Translator:
    """Tencent Hy-MT3, prompted and batched. Same translate_batch() interface.

    1.8B runs beside Whisper on a 16 GB card; 7B needs the translator to be the
    only model resident, and 30B-A3B needs a 48 GB+ card (or offload).
    """

    BATCH = 4

    def __init__(self, model_id: str = "tencent/Hy-MT3-1.8B", src_lang: str = "Japanese",
                 tgt_lang: str = "Hindi", device: str | None = None,
                 sampling: bool | None = None, style: str | None = None):
        self.model_id = hy_mt3_repo(model_id)
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self._wanted_device = device
        self._tok = None
        self._model = None
        self._device = None
        # Hy-MT3 was trained with light sampling on; greedy is steadier for
        # subtitles, so it is the default here and sampling stays opt-in.
        self.sampling = bool(sampling)
        self.style = style

    # ---------------------------------------------------------------- loading
    def load(self):
        if self._model is not None:
            return self
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        device = self._wanted_device or ("cuda" if torch.cuda.is_available() else "cpu")
        want = HY_MT3_VRAM_GB.get(self.model_id.rsplit("-", 1)[-1].upper(), None) \
            or HY_MT3_VRAM_GB.get(self.model_id.rsplit("/", 1)[-1].replace("Hy-MT3-", "").upper(), 8.0)
        if device == "cuda":
            free_b, total_b = torch.cuda.mem_get_info()
            free_gb = free_b / 2**30
            print(
                f"[translate] {self.model_id}: needs ~{want:.1f} GB, "
                f"{free_gb:.1f} GB free of {total_b / 2**30:.1f} GB",
                flush=True,
            )
            # A model that clearly does not fit would silently spill to the CPU
            # and turn every line into a 30-second wait. Refuse it, with the way
            # out; a near miss only warns, because other apps free memory.
            if want > free_gb * 1.2 and os.environ.get("AUDIO8_ALLOW_CPU_OFFLOAD") != "1":
                raise RuntimeError(
                    f"{self.model_id} needs about {want:.1f} GB of VRAM but only "
                    f"{free_gb:.1f} GB is free. Close the other GPU apps, or set "
                    f"AUDIO8_ALLOW_CPU_OFFLOAD=1 to run it slowly on the CPU."
                )
            if want > free_gb:
                print(
                    f"[translate] warning: {want:.1f} GB wanted, {free_gb:.1f} GB free "
                    f"— the model may spill to the CPU and run slowly",
                    flush=True,
                )
        snapshot_issues: list[str] = []
        local_snap = _hy_local_snapshot(self.model_id, snapshot_issues)
        roots = ", ".join(dict.fromkeys(str(r) for r in _hy_cache_roots())) or "(none)"
        issue_text = "; ".join(dict.fromkeys(snapshot_issues[:4])) or "no valid snapshot found"
        if local_snap is not None:
            source = str(local_snap)
            local_only = True
            print(f"[translate] using validated local Hy-MT3 snapshot {source}", flush=True)
            print(f"[translate] loading {self.model_id} ({self.src_lang} -> {self.tgt_lang}) "
                  f"from local snapshot {source} ...", flush=True)
        else:
            repo_name = "models--" + self.model_id.replace("/", "--")
            cache_present = False
            for root in _hy_cache_roots():
                try:
                    if os.path.isdir(os.path.join(str(root), repo_name)):
                        cache_present = True
                        break
                except Exception:  # noqa: BLE001
                    pass
            if cache_present:
                # A downloaded-but-incomplete cache must raise the actionable
                # snapshot error, not fall back to repo-id resolution and turn
                # into a misleading 'Unrecognized model' error.
                raise RuntimeError(
                    f"Hy-MT3 cache folder exists but no usable local snapshot validated; "
                    f"HF_HOME={os.environ.get('HF_HOME')!r}, "
                    f"HF_HUB_CACHE={os.environ.get('HF_HUB_CACHE')!r}; "
                    f"searched local caches: {roots}; snapshot check: {issue_text}. "
                    "Re-download tencent/Hy-MT3-1.8B in Settings → Models."
                )
            # Fresh PC / model not downloaded yet: keep the normal Hugging Face
            # path (which downloads on demand), but surface the cache search
            # paths if loading still fails.
            source = self.model_id
            local_only = False
            print(f"[translate] no validated local Hy-MT3 snapshot found "
                  f"(searched: {roots}; snapshot check: {issue_text}); "
                  f"loading/downloading {source} ...", flush=True)
        try:
            cfg = AutoConfig.from_pretrained(source, local_files_only=local_only)
            if not getattr(cfg, "model_type", ""):
                raise ValueError("config.json has no model_type")
        except Exception as exc:  # noqa: BLE001
            where = f"local snapshot {source}" if local_only else source
            raise RuntimeError(
                f"Hy-MT3 model config could not be loaded from {where} "
                f"({type(exc).__name__}: {exc}). "
                f"HF_HOME={os.environ.get('HF_HOME')!r}, "
                f"HF_HUB_CACHE={os.environ.get('HF_HUB_CACHE')!r}; "
                f"searched local caches: {roots}; snapshot check: {issue_text}. "
                "Check network access and/or re-download tencent/Hy-MT3-1.8B in Settings → Models."
            ) from exc
        self._tok = AutoTokenizer.from_pretrained(source, local_files_only=local_only)
        # decoder-only: pad on the left so the last token is always the prompt's end
        self._tok.padding_side = "left"
        if self._tok.pad_token_id is None:
            self._tok.pad_token = self._tok.eos_token
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        try:
            self._model = AutoModelForCausalLM.from_pretrained(
                source, dtype=dtype, device_map=device, local_files_only=local_only
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if os.environ.get("AUDIO8_ALLOW_CPU_OFFLOAD") != "1":
                raise RuntimeError(
                    f"{self.model_id} did not fit in the free VRAM. Close other GPU "
                    f"apps, pick hy-mt3-1.8b, or set AUDIO8_ALLOW_CPU_OFFLOAD=1 to "
                    f"offload layers to the CPU (much slower)."
                ) from None
            # explicit opt-in: transformers puts the tail on the CPU, slowly
            print("[translate] out of VRAM, offloading layers to the CPU", flush=True)
            self._model = AutoModelForCausalLM.from_pretrained(
                source, dtype=dtype, device_map="auto", low_cpu_mem_usage=True,
                local_files_only=local_only,
            )
        self._model.eval()
        # the shipped generation_config carries sampling defaults that make
        # transformers warn on every greedy call; clear them, we set our own
        for flag in ("temperature", "top_p", "top_k"):
            if getattr(self._model.generation_config, flag, None) is not None:
                setattr(self._model.generation_config, flag, None)
        self._device = next(self._model.parameters()).device
        return self

    # --------------------------------------------------------------- prompting
    def _prompt(self, text: str) -> str:
        if self.style:
            return (
                f"Please translate the following text into {self.tgt_lang}. Note that the "
                f"translation style must strictly conform to [**{self.style}**]:\n\n{text}"
            )
        return (
            f"Translate the following text into {self.tgt_lang}. Note that you should only "
            f"output the translated result without any additional explanation:\n\n{text}"
        )

    def _prompt_contextual(self, meta: dict) -> str:
        """Prompt with speaker/listener gender so Hindi agreement is correct."""
        text = (meta.get("text") or "").strip()
        sg = str(meta.get("speaker_gender") or "")
        lg = str(meta.get("listener_gender") or "")
        parts = [
            f"You are a professional {self.src_lang}-to-{self.tgt_lang} dialogue translator for film dubbing. "
            f"Translate the following subtitle line into natural conversational {self.tgt_lang} in Devanagari script. "
            "Output only the translated line, with no explanation or quotes."
        ]
        if sg or lg:
            parts.append(
                "Dialogue information: "
                f"SPEAKER (the person saying this line, first person 'I') is {sg or 'of unknown gender'}; "
                f"LISTENER (the person being addressed as 'you') is {lg or 'of unknown gender'}."
            )
            parts.append(
                "Use correct Hindi grammatical gender agreement. First-person adjectives, participles and verbs "
                "(about 'I') must agree with the SPEAKER's gender: a female speaker says 'मैं थकी हुई थी', "
                "a male speaker says 'मैं थका हुआ था'. Second-person adjectives, participles and nouns "
                "(about 'you') must agree with the LISTENER's gender: to a female listener 'तुम आई हो', "
                "to a male listener 'तुम आए हो'. If a gender is unknown, use gender-neutral wording where natural. "
                "Keep the meaning and names unchanged; do not add information."
            )
        parts.append("Subtitle line:\n" + text)
        return "\n\n".join(parts)

    @staticmethod
    def _clean(out: str) -> str:
        text = (out or "").strip()
        for prefix in ("Translation:", "Hindi:", "Translated text:"):
            if text.lower().startswith(prefix.lower()):
                text = text[len(prefix):].strip()
        if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'“”":
            text = text[1:-1].strip()
        return text.replace("\u200b", "").strip()

    # -------------------------------------------------------------- inference
    def _generate(self, texts: list[str], max_new_tokens: int,
                  prompts: list[str] | None = None) -> tuple[list[str], list[bool]]:
        """Translate a chunk; the flag says whether generation reached EOS."""
        import torch

        if prompts is None:
            prompts = [self._prompt(t) for t in texts]
        prompts = [
            self._tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True,
            )
            for p in prompts
        ]
        enc = self._tok(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096
        ).to(self._device)
        # the Hunyuan dense forward pass takes no token_type_ids
        enc.pop("token_type_ids", None)
        kwargs: dict = {"max_new_tokens": max_new_tokens, "repetition_penalty": 1.05}
        if self.sampling:
            kwargs.update(do_sample=True, temperature=0.7, top_p=0.6, top_k=20)
        else:
            kwargs.update(do_sample=False)
        with torch.inference_mode():
            generated = self._model.generate(
                **enc, pad_token_id=self._tok.pad_token_id, **kwargs
            )
        new = generated[:, enc["input_ids"].shape[1]:]
        decoded = self._tok.batch_decode(new, skip_special_tokens=True)
        eos = self._tok.eos_token_id
        finished = [bool((row == eos).any().item()) for row in new]
        return [self._clean(d) for d in decoded], finished

    def translate_batch(self, texts: list[str], batch_size: int | None = None) -> list[str]:
        self.load()

        size = max(1, int(batch_size or self.BATCH))
        out: list[str] = []
        total = len(texts)
        for start in range(0, total, size):
            batch = texts[start:start + size]
            if start % 40 == 0:
                print(f"[translate] {start}/{total}", flush=True)
            chunk, finished = self._generate(batch, 512)
            out.extend(chunk)
            # A line that ran into the token ceiling, or came back empty, is
            # retried once with room to finish before it reaches the subtitles.
            bad = [i for i, (txt, done) in enumerate(zip(chunk, finished))
                   if not done or not txt.strip()]
            if bad:
                retry, _ = self._generate([batch[i] for i in bad], 1024)
                for i, txt in zip(bad, retry):
                    if txt.strip():
                        out[start + i] = txt
                    else:
                        print(f"[translate] line produced no text: {batch[i][:60]!r}",
                              flush=True)
        return out

    def translate_batch_contextual(self, items: list[dict], batch_size: int | None = None) -> list[str]:
        """Translate metadata items ({text, speaker_gender, listener_gender}) with gender guidance."""
        self.load()
        size = max(1, int(batch_size or self.BATCH))
        out: list[str] = []
        total = len(items)
        for start in range(0, total, size):
            if start % 40 == 0:
                print(f"[translate] {start}/{total}", flush=True)
            chunk = items[start:start + size]
            texts = [str(it.get("text") or "") for it in chunk]
            prompts = [self._prompt_contextual(it) for it in chunk]
            chunk_out, finished = self._generate(texts, 512, prompts=prompts)
            out.extend(chunk_out)
            bad = [i for i, (txt, done) in enumerate(zip(chunk_out, finished))
                   if not done or not txt.strip()]
            if bad:
                retry, _ = self._generate(
                    [texts[i] for i in bad], 1024, prompts=[prompts[i] for i in bad]
                )
                for i, txt in zip(bad, retry):
                    if txt.strip():
                        out[start + i] = txt
                    else:
                        print(f"[translate] line produced no text: {texts[i][:60]!r}", flush=True)
        return out



INDICTRANS_ID = "ai4bharat/indictrans2-en-indic-dist-200M"


class IndicTransTranslator:
    """Drop-in replacement for Translator with the same translate_batch()."""

    BATCH = 8

    def __init__(self, model_id: str = INDICTRANS_ID, src_lang: str = "eng_Latn",
                 tgt_lang: str = "hin_Deva", device: str | None = None):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        from IndicTransToolkit.processor import IndicProcessor

        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=dtype).to(self.device)
        self.model.eval()
        self.ip = IndicProcessor(inference=True)

    def translate_batch(self, texts: list[str]) -> list[str]:
        out: list[str] = []
        for start in range(0, len(texts), self.BATCH):
            chunk = [t for t in texts[start:start + self.BATCH]]
            prepared = self.ip.preprocess_batch(chunk, src_lang=self.src_lang,
                                                tgt_lang=self.tgt_lang)
            inputs = self.tok(prepared, truncation=True, padding="longest",
                              return_tensors="pt").to(self.device)
            with self._torch.inference_mode():
                ids = self.model.generate(
                    **inputs, max_length=192, num_beams=4, no_repeat_ngram_size=3,
                    use_cache=False,  # the remote code crashes with a KV cache
                )
            decoded = self.tok.batch_decode(ids, skip_special_tokens=True)
            out.extend(self.ip.postprocess_batch(decoded, lang=self.tgt_lang))
        return out


def make_translator(model_id: str, src_lang: str):
    """Pick the backend that fits the requested model id."""
    mid = str(model_id).strip().lower()
    if is_hy_mt3(mid):
        return HyMT3Translator(hy_mt3_repo(mid), src_lang=hy_mt3_lang(src_lang),
                               tgt_lang="Hindi")
    if mid.startswith("indic-trans") or "indictrans" in mid:
        return IndicTransTranslator(src_lang="eng_Latn" if src_lang == "eng_Latn" else "eng_Latn")
    return Translator(model_id, src_lang=src_lang)

ARTIFACT_MARKERS = ("वाह-", "अरे-", "ओह-", "हम्म-")
FORMAL_WORDS = ("सुनिश्चित", "प्रतीक्षा", "आवश्यक", "चर्चा", "अत्यंत", "कृपया", "संभवतः")
EVERYDAY_WORDS = ("बात", "ज़रूर", "ठीक", "अब", "तो", "क्या", "मैं", "तुम", "हम",
                  "कुछ", "बहुत", "यह", "वह", "नहीं", "हाँ", "दो", "कर", "जा")


def _strip_artifacts(hindi: str) -> str:
    """Remove stray interjections the MT model invents before a dash."""
    import re

    import re as _re

    out = hindi or ""
    for marker in ARTIFACT_MARKERS:
        if out.startswith(marker):
            out = out[len(marker):]
    # "व्हाह-यह" style junk: a leading fragment that is not a prefix of the next word
    m = _re.match(r"^([^\s-]{1,8})-([^\s-].*)$", out.strip())
    if m and not m.group(2).startswith(m.group(1)[:1]):
        out = m.group(2)
    elif m and not m.group(2).startswith(m.group(1)):
        out = m.group(2)
    return _re.sub(r"^\s*-+", "", out).strip()


def _stutter(src_text: str, hindi: str) -> str:
    """'Wh-What is this?' -> 'य-यह क्या है?' (keep the stammer, in Hindi)."""
    import re

    hindi = _strip_artifacts(hindi)
    m = re.match(r"^\s*([A-Za-z]{1,4})[-–]\s*([A-Za-z]+)", src_text or "")
    if not m:
        return hindi
    words = (hindi or "").strip().split()
    if not words:
        return hindi
    first = words[0]
    if first.endswith("-") or len(first) < 2:
        return hindi
    words[0] = f"{first[0]}-{first}"
    return " ".join(words)


def _score(src_text: str, hindi: str) -> float:
    """Heuristic: everyday wording, no artefacts, sane length."""
    import re

    if not hindi or not hindi.strip():
        return -99
    score = 0.0
    low = hindi
    if re.search(r"[A-Za-z]{3,}", low):          # English left in the output
        score -= 3
    for marker in ARTIFACT_MARKERS:
        if marker in low:
            score -= 2
    if re.match(r"^\S{1,4}-", low):               # stray "Wh-"
        score -= 2
    for w in EVERYDAY_WORDS:
        score += low.count(w) * 0.5
    for w in FORMAL_WORDS:
        score -= low.count(w) * 1.5
    words = low.split()
    if len(words) > 1:
        for w in set(words):
            if words.count(w) >= 3:
                score -= 2
    src_words = max(len((src_text or "").split()), 1)
    ratio = len(words) / src_words
    score -= abs(ratio - 1.1) * 2
    if len(words) > src_words * 2.5:
        score -= 3
    return score


def best_of_both(src_texts: list[str], primary, secondary) -> list[str]:
    """Translate with two engines and keep the better-sounding line."""
    a = primary.translate_batch(src_texts)
    b = secondary.translate_batch(src_texts)
    out = []
    for src, x, y in zip(src_texts, a, b):
        # score the clean versions, then add the stammer to the winner
        x_clean, y_clean = _strip_artifacts(x), _strip_artifacts(y)
        winner = x if _score(src, x_clean) >= _score(src, y_clean) else y
        out.append(_stutter(src, winner))
    return out
