"""Gradio demo: toxicity score for a comment.

python app.py --model results/distill_odd/model
"""
import argparse
import json
import os

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="results/distill_odd/model")
ap.add_argument("--share", action="store_true")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForSequenceClassification.from_pretrained(a.model).eval()
thr_file = os.path.join(a.model, "threshold.json")
thr = json.load(open(thr_file))["threshold"] if os.path.exists(thr_file) else 0.5


@torch.no_grad()
def classify(text):
    p = model(**tok(text, return_tensors="pt", truncation=True, max_length=128)).logits.softmax(-1)[0, 1].item()
    verdict = "TOXIC" if p >= thr else "not toxic"
    return {"toxic": p, "non-toxic": 1 - p}, f"{verdict} (P(toxic) = {p:.3f}, threshold {thr:.2f})"


gr.Interface(classify, gr.Textbox(lines=3, label="Comment"), [gr.Label(label="Scores"), gr.Textbox(label="Decision")],
             examples=[["Thanks for fixing the references, much appreciated."], ["You are an idiot and nobody wants you here."]],
             title="Toxic comment classifier").launch(share=a.share)
