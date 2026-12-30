"""Gradio demo: sentence similarity and semantic search with the trained encoder.

python app.py --ckpt results/bert_base/encoder.pt
"""
import argparse

import gradio as gr
import torch

from sbert.build import build_encoder
from sbert.evaluation import embed
from sbert.model import cosine_scores

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="results/bert_base/encoder.pt")
ap.add_argument("--share", action="store_true")
a = ap.parse_args()

from transformers import AutoTokenizer  # noqa: E402

ck = torch.load(a.ckpt, map_location="cpu")
tok = AutoTokenizer.from_pretrained(ck["tokenizer"])
encoder = build_encoder(ck["init"], tok.vocab_size, tok.pad_token_id)
encoder.load_state_dict(ck["state_dict"]); encoder.eval()
dev = torch.device("cpu")


def similarity(s1, s2):
    u, v = embed(encoder, tok, [s1, s2], dev)
    return f"cosine similarity = {cosine_scores(u[None], v[None]).item():.3f}"


def search(query, corpus, k):
    docs = [d.strip() for d in corpus.split("\n") if d.strip()]
    if not docs:
        return []
    q, d = embed(encoder, tok, [query], dev), embed(encoder, tok, docs, dev)
    s = cosine_scores(q, d)
    top = s.topk(min(int(k), len(docs)))
    return [[docs[i], round(float(x), 3)] for x, i in zip(top.values, top.indices)]


with gr.Blocks(title="Sentence-BERT") as demo:
    gr.Markdown("## Sentence-BERT: similarity and semantic search")
    with gr.Tab("Similarity"):
        a1, a2 = gr.Textbox(label="Sentence 1", value="A man is playing a guitar."), gr.Textbox(label="Sentence 2", value="Someone plays an instrument.")
        gr.Button("Compare").click(similarity, [a1, a2], gr.Textbox(label="Result"))
    with gr.Tab("Search"):
        q = gr.Textbox(label="Query", value="How do I reset my password?")
        c = gr.Textbox(lines=8, label="Documents (one per line)",
                       value="Click 'forgot password' on the login page.\nOur office opens at 9 am.\nYou can change your account email in settings.\nRefunds take five working days.")
        k = gr.Slider(1, 10, 3, step=1, label="Top k")
        gr.Button("Search").click(search, [q, c, k], gr.Dataframe(headers=["document", "score"]))
demo.launch(share=a.share)
