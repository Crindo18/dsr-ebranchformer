"""Speak and Compare: record or upload speech and see the three transcriptions side by side.

Usage:
    python demo/app.py --config configs/eval.yaml
    python demo/app.py --config configs/eval.yaml --share      # public link (e.g. from Colab)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dsr.data import load_audio, normalize_text  # noqa: E402
from dsr.decode import load_systems_from_config  # noqa: E402
from dsr.metrics import utterance_errors  # noqa: E402
from dsr.model import load_yaml  # noqa: E402
from dsr.train import pick_device  # noqa: E402

TITLES = {"baseline": "Baseline E-Branchformer", "finetune": "Fine-tuned E-Branchformer",
          "adapter": "Adapter-enhanced E-Branchformer"}


def load(config: str, device: str = "auto"):
    cfg = load_yaml(config)
    return load_systems_from_config(cfg, pick_device(device))


def compare(systems, audio_path: str, reference: str = ""):
    """Returns (table rows, list of transcripts) for one recording."""
    wav = load_audio(audio_path)
    secs = len(wav) / 16000
    table, texts = [], []
    for name, s in systems.items():
        r = s.transcribe(wav)
        row = [TITLES.get(name, name), r["text"] or "(empty)", f"{r['latency']:.2f}",
               f"{r['latency'] / max(secs, 1e-6):.2f}"]
        if reference.strip():
            e = utterance_errors(normalize_text(reference, s.case), r["text"])
            row += [f"{100 * e['word_errors'] / max(e['word_ref'], 1):.1f}",
                    f"{100 * e['char_errors'] / max(e['char_ref'], 1):.1f}"]
        else:
            row += ["", ""]
        table.append(row)
        texts.append(r["text"])
    return table, texts


def build_ui(systems):
    import gradio as gr

    with gr.Blocks(title="Speak and Compare") as ui:
        gr.Markdown("## Speak and Compare\nRecord or upload a short utterance. The same audio is "
                    "transcribed by all three models with identical decoding settings.")
        with gr.Row():
            audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Speech")
            ref = gr.Textbox(label="What was said (optional, to score WER/CER)", lines=2)
        btn = gr.Button("Transcribe with all three models", variant="primary")
        boxes = [gr.Textbox(label=TITLES.get(n, n), interactive=False) for n in systems]
        table = gr.Dataframe(headers=["Model", "Transcript", "Latency (s)", "RTF", "WER (%)", "CER (%)"],
                             interactive=False)

        def run(path, reference):
            if not path:
                raise gr.Error("Record or upload audio first.")
            rows, texts = compare(systems, path, reference or "")
            return [*texts, rows]

        btn.click(run, [audio, ref], [*boxes, table])
    return ui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    systems = load(a.config, a.device)
    build_ui(systems).launch(share=a.share, server_port=a.port)


if __name__ == "__main__":
    main()
