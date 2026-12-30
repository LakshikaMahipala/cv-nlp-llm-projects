"""Gradio side-by-side chat: base model vs DPO model.

python app.py --adapter results/dpo/adapter
"""
import argparse

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
ap.add_argument("--adapter", default="results/dpo/adapter")
ap.add_argument("--share", action="store_true")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(a.model)
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(a.model).to(dev), a.adapter).eval()


@torch.no_grad()
def reply(msg, use_adapter):
    text = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt").to(dev)
    kw = dict(max_new_tokens=256, do_sample=False, repetition_penalty=1.1)
    if use_adapter:
        out = model.generate(**enc, **kw)
    else:
        with model.disable_adapter():
            out = model.generate(**enc, **kw)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def both(msg):
    return reply(msg, False), reply(msg, True)


gr.Interface(both, gr.Textbox(lines=3, label="Your message"),
             [gr.Textbox(label="Base model"), gr.Textbox(label="After DPO")],
             examples=[["How can I improve my sleep?"], ["My neighbour's dog barks all night. What should I do?"]],
             title="Before vs after DPO").launch(share=a.share)
