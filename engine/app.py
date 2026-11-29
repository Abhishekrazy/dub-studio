"""
app.py -- local web UI for Audio8-TTS-Realistic-0.6b (text-to-speech + voice cloning).

Run:  run_web.bat        (or)  .venv\\Scripts\\python.exe app.py
Then open http://127.0.0.1:7860
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import gradio as gr

from audio8_core import (
    DEFAULT_MAX_NEW_TOKENS,
    MODEL_DIR,
    OUTPUT_DIR,
    VOICE_DIR,
    get_engine,
    list_voices,
)

CSS = """
#title { text-align: center; margin-bottom: 0.2rem; }
#subtitle { text-align: center; color: #666; margin-top: 0; margin-bottom: 1rem; }
footer { visibility: hidden; }
"""

HEADER = f"""
<h1 id="title">Audio8 TTS — Realistic 0.6B</h1>
<p id="subtitle">Local multilingual text-to-speech with zero-shot voice cloning · 23 languages · 44.1 kHz</p>
"""


def engine_status() -> str:
    """Human-readable status line about the model / device."""
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            total = torch.cuda.get_device_properties(0).total_memory / 1e9
            return (
                f"**GPU:** {name} ({total:.1f} GB) · CUDA {torch.version.cuda} · "
                f"PyTorch {torch.__version__}  \n"
                f"**Model:** `{MODEL_DIR.name}` · loaded on first generation · "
                f"outputs → `{OUTPUT_DIR}`"
            )
        return (
            f"**CPU mode** (no CUDA GPU detected) · PyTorch {torch.__version__}  \n"
            f"**Model:** `{MODEL_DIR.name}` · outputs → `{OUTPUT_DIR}`"
        )
    except Exception as exc:  # noqa: BLE001
        return f"Environment check failed: {exc}"


def voice_choices() -> list[str]:
    return [Path(v).name for v in list_voices()]


def generate(
    text: str,
    ref_path: str | None,
    ref_text: str,
    voice_name: str | None,
    temperature: float,
    top_p: float,
    top_k: int,
    max_new_tokens: int,
    split: bool,
    progress: gr.Progress = gr.Progress(),
):
    if not (text or "").strip():
        return None, "Please enter some text to speak.", ""

    reference = ref_path
    if voice_name:
        candidate = Path(VOICE_DIR) / voice_name
        if candidate.is_file():
            reference = str(candidate)

    if reference and not (ref_text or "").strip():
        return None, (
            "Voice cloning needs the **exact transcript** of the reference recording "
            "(the words actually spoken in it). Add it in the 'Reference transcript' box."
        ), ""

    engine = get_engine()
    progress(0.05, desc="Loading model (first run takes ~20-60 s)...")
    try:
        engine.load()
    except Exception as exc:  # noqa: BLE001
        return None, f"**Model failed to load:** {exc}", ""

    progress(0.25, desc="Generating speech...")
    try:
        result = engine.synthesize(
            text,
            reference_audio=reference,
            reference_text=(ref_text or None) if reference else None,
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            max_new_tokens=int(max_new_tokens),
            split=bool(split),
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"**Generation failed:** {exc}", ""

    progress(0.9, desc="Writing WAV...")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = OUTPUT_DIR / f"ui_{stamp}.wav"
    engine.save(result, out_path)

    mode = "voice clone" if reference else "default voice"
    status = (
        f"**Done.** {result.duration:.2f} s of audio in {result.elapsed:.1f} s "
        f"(RTF {result.rtf:.2f}) · {result.chunks} chunk(s) · {mode}"
    )
    return str(out_path), status, str(out_path)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Audio8 TTS — Realistic 0.6B") as demo:
        gr.Markdown(HEADER)
        gr.Markdown(engine_status())

        with gr.Row():
            with gr.Column(scale=3):
                text = gr.Textbox(
                    label="Text to speak",
                    placeholder="Type what you want the voice to say. Any of the 23 supported languages works.",
                    lines=6,
                )

                with gr.Accordion("Voice cloning (optional)", open=False):
                    gr.Markdown(
                        "Upload a clean 5–15 s recording **and type its exact transcript**. "
                        "The model copies that speaker's voice. Leave empty to use a freshly "
                        "sampled default voice.\n\n"
                        f"Recordings dropped into `{VOICE_DIR}` appear in the list below."
                    )
                    ref_audio = gr.Audio(
                        label="Reference recording", type="filepath", sources=["upload", "microphone"]
                    )
                    ref_text = gr.Textbox(
                        label="Reference transcript (exact words spoken in the recording)",
                        lines=2,
                        placeholder="e.g. The quick brown fox jumps over the lazy dog.",
                    )
                    voice_pick = gr.Dropdown(
                        label="…or pick a saved recording from the voices folder",
                        choices=voice_choices(),
                        value=None,
                        allow_custom_value=False,
                    )
                    refresh = gr.Button("Refresh list", size="sm", variant="secondary")

                with gr.Accordion("Generation settings", open=False):
                    temperature = gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="Temperature (higher = more varied)")
                    top_p = gr.Slider(0.1, 1.0, value=0.95, step=0.01, label="Top-p")
                    top_k = gr.Slider(1, 200, value=50, step=1, label="Top-k")
                    max_tokens = gr.Slider(
                        128, 2048, value=DEFAULT_MAX_NEW_TOKENS, step=64,
                        label="Max new tokens (~21.5 frames/s; 1024 ≈ 47 s of audio)",
                    )
                    split = gr.Checkbox(
                        value=True, label="Auto-split long text into chunks (recommended)"
                    )

                btn = gr.Button("Generate speech", variant="primary", size="lg")

            with gr.Column(scale=2):
                out_audio = gr.Audio(label="Result", type="filepath", interactive=False)
                status = gr.Markdown("")
                out_file = gr.File(label="Download WAV", interactive=False)
                gr.Markdown(
                    "**Tips**  \n"
                    "- Longer text → raise *Max new tokens*.  \n"
                    "- Noisy reference audio or a mismatched transcript hurts cloning quality.  \n"
                    "- Newly added languages (Hindi, Arabic, Thai, …) are more variable than "
                    "English/Chinese/Japanese.\n"
                )

        refresh.click(lambda: gr.Dropdown(choices=voice_choices()), None, voice_pick)
        btn.click(
            generate,
            inputs=[text, ref_audio, ref_text, voice_pick, temperature, top_p, top_k, max_tokens, split],
            outputs=[out_audio, status, out_file],
        )
    return demo


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    demo = build_ui()
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=int(os.environ.get("AUDIO8_PORT", "7860")),
        inbrowser=os.environ.get("AUDIO8_NO_BROWSER") != "1",
        css=CSS,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
