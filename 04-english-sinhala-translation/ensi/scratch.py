"""Load / run the from-scratch Transformer."""
from __future__ import annotations

import torch

from .model import NMTConfig, TransformerNMT
from .text import normalize
from .tokenizer import PAD, Tokenizer


def load(ckpt_path: str, spm_path: str, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location="cpu")
    model = TransformerNMT(NMTConfig(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), Tokenizer(spm_path)


@torch.no_grad()
def translate(model, tok, texts, src: str, tgt: str, beam: int = 5, batch_size: int = 64):
    dev = next(model.parameters()).device
    ids = [tok.encode_src(normalize(t), tgt, model.cfg.max_len) for t in texts]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out = [None] * len(ids)
    for s in range(0, len(order), batch_size):
        chunk = order[s:s + batch_size]
        m = max(len(ids[i]) for i in chunk)
        src_t = torch.tensor([ids[i] + [PAD] * (m - len(ids[i])) for i in chunk], device=dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            hyps = model.beam_search(src_t, beam=beam)
        for i, h in zip(chunk, hyps):
            out[i] = tok.decode(h)
    return out
