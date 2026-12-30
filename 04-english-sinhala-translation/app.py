"""Gradio translator: English <-> Sinhala.

python app.py --system nllb_lora --lora-dir results/nllb_lora
python app.py --system scratch --scratch-dir results/scratch
"""
import argparse

import gradio as gr

from evaluate import get_translator

ap = argparse.ArgumentParser()
ap.add_argument("--system", default="nllb_lora", choices=["nllb", "nllb_lora", "scratch"])
ap.add_argument("--scratch-dir", default="results/scratch")
ap.add_argument("--lora-dir", default="results/nllb_lora")
ap.add_argument("--beam", type=int, default=4)
ap.add_argument("--share", action="store_true")
a = ap.parse_args()
translate = get_translator(a.system, a)


def run(text: str, direction: str) -> str:
    src, tgt = ("en", "si") if direction.startswith("English") else ("si", "en")
    lines = [l for l in text.split("\n") if l.strip()]
    return "\n".join(translate(lines, src, tgt)) if lines else ""


examples = [["Where is the nearest hospital?", "English → Sinhala"],
            ["මට උදව් කරන්න පුළුවන්ද?", "Sinhala → English"]]
gr.Interface(run, [gr.Textbox(lines=4, label="Text (one sentence per line)"),
                   gr.Radio(["English → Sinhala", "Sinhala → English"], value="English → Sinhala",
                            label="Direction")],
             gr.Textbox(lines=4, label="Translation"), examples=examples,
             title=f"English ↔ Sinhala translator ({a.system})").launch(share=a.share)
