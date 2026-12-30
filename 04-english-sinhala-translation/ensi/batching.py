"""Length-bucketed batches with a token budget (much faster than fixed-size batches)."""
from __future__ import annotations

import random

import torch

from .tokenizer import PAD


def token_batches(examples, max_tokens: int = 8000, shuffle: bool = True, seed: int = 0):
    """examples: list of (src_ids, tgt_ids). Yields lists of indices."""
    order = sorted(range(len(examples)), key=lambda i: (len(examples[i][0]), len(examples[i][1])))
    batches, cur, cur_max = [], [], 0
    for i in order:
        n = max(len(examples[i][0]), len(examples[i][1]))
        if cur and max(cur_max, n) * (len(cur) + 1) > max_tokens:
            batches.append(cur); cur, cur_max = [], 0
        cur.append(i); cur_max = max(cur_max, n)
    if cur:
        batches.append(cur)
    if shuffle:
        random.Random(seed).shuffle(batches)
    return batches


def collate(examples, idx, device=None):
    def pad(seqs):
        m = max(map(len, seqs))
        return torch.tensor([s + [PAD] * (m - len(s)) for s in seqs], dtype=torch.long, device=device)
    src = pad([examples[i][0] for i in idx])
    tgt = pad([examples[i][1] for i in idx])
    return src, tgt[:, :-1], tgt[:, 1:]
