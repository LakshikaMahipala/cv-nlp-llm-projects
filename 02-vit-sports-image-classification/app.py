"""Gradio demo: upload a sports photo, get the top-5 predicted sports.

python app.py --ckpt results/vit_b16/best.pt
"""
import argparse

import gradio as gr
import torch
from PIL import Image

from sportsvit.data import build_transforms
from sportsvit.models import build_model


def load(ckpt_path: str):
    ck = torch.load(ckpt_path, map_location="cpu")
    model = build_model(ck["model"], len(ck["classes"]), pretrained=False)
    model.load_state_dict(ck["state_dict"]); model.eval()
    return model, ck["classes"], build_transforms(False, ck.get("image_size", 224))


def make_predict(model, classes, tf):
    @torch.no_grad()
    def predict(img: Image.Image):
        prob = model(tf(img.convert("RGB")).unsqueeze(0)).softmax(1)[0]
        top = prob.topk(5)
        return {classes[i]: float(p) for p, i in zip(top.values, top.indices)}
    return predict


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/vit_b16/best.pt")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    fn = make_predict(*load(a.ckpt))
    gr.Interface(fn, gr.Image(type="pil"), gr.Label(num_top_classes=5),
                 title="Sports image classifier (ViT-B/16, 100 classes)").launch(share=a.share)
