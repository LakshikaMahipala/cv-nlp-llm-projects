from __future__ import annotations

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from .model import cosine_scores


@torch.no_grad()
def embed(encoder, tok, sentences, device, batch_size=128, max_len=128):
    encoder.eval()
    out = []
    for i in range(0, len(sentences), batch_size):
        b = tok(sentences[i:i + batch_size], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        out.append(encoder(b["input_ids"], b["attention_mask"]).float().cpu())
    return torch.cat(out)


def sts_eval(encoder, tok, ds, device) -> dict:
    u = embed(encoder, tok, list(ds["sentence1"]), device)
    v = embed(encoder, tok, list(ds["sentence2"]), device)
    sims = cosine_scores(u, v).numpy()
    gold = np.asarray(ds["score"], dtype=float)
    return {"spearman": float(spearmanr(sims, gold).statistic * 100),
            "pearson": float(pearsonr(sims, gold).statistic * 100)}
