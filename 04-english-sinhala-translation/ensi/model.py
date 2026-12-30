"""Transformer encoder-decoder (Vaswani et al., 2017) with pre-layer-norm.

Differences from the original assignment model (which produced almost no
usable output):
* sub-word tokens (SentencePiece) instead of whitespace words, so unseen
  words are still translatable;
* proper causal + padding masks (the old code passed no masks, letting the
  decoder see the answer during training);
* auto-regressive beam-search decoding at inference instead of a single
  forward pass fed with the source sentence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from .tokenizer import BOS, EOS, PAD


@dataclass
class NMTConfig:
    vocab_size: int = 16000
    d_model: int = 512
    nhead: int = 8
    enc_layers: int = 6
    dec_layers: int = 6
    ff: int = 2048
    dropout: float = 0.1
    max_len: int = 256


class PositionalEncoding(nn.Module):
    def __init__(self, d: int, max_len: int):
        super().__init__()
        pos = torch.arange(max_len)[:, None]
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe = torch.zeros(max_len, d)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe[None], persistent=False)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerNMT(nn.Module):
    def __init__(self, cfg: NMTConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=PAD)
        self.pos = PositionalEncoding(cfg.d_model, cfg.max_len + 2)
        self.drop = nn.Dropout(cfg.dropout)
        self.transformer = nn.Transformer(cfg.d_model, cfg.nhead, cfg.enc_layers, cfg.dec_layers, cfg.ff,
                                          cfg.dropout, batch_first=True, norm_first=True)
        self.out = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.out.weight = self.embed.weight                     # tied input/output embeddings
        nn.init.normal_(self.embed.weight, std=cfg.d_model ** -0.5)
        with torch.no_grad():
            self.embed.weight[PAD].zero_()

    def _emb(self, ids):
        return self.drop(self.pos(self.embed(ids) * math.sqrt(self.cfg.d_model)))

    def encode(self, src):
        pad = src.eq(PAD)
        return self.transformer.encoder(self._emb(src), src_key_padding_mask=pad), pad

    def decode(self, tgt_in, memory, src_pad):
        causal = nn.Transformer.generate_square_subsequent_mask(tgt_in.size(1), device=tgt_in.device,
                                                                dtype=torch.bool)
        h = self.transformer.decoder(self._emb(tgt_in), memory, tgt_mask=causal,
                                     tgt_key_padding_mask=tgt_in.eq(PAD), memory_key_padding_mask=src_pad,
                                     tgt_is_causal=True)
        return self.out(h)

    def forward(self, src, tgt_in):
        memory, src_pad = self.encode(src)
        return self.decode(tgt_in, memory, src_pad)

    @torch.no_grad()
    def beam_search(self, src, beam: int = 5, max_len: int = 200, len_penalty: float = 1.0):
        """Batched beam search. Returns a list (one per source) of token-id lists."""
        self.eval()
        b = src.size(0)
        memory, src_pad = self.encode(src)
        memory = memory.repeat_interleave(beam, 0)
        src_pad = src_pad.repeat_interleave(beam, 0)
        seqs = torch.full((b * beam, 1), BOS, dtype=torch.long, device=src.device)
        scores = torch.zeros(b, beam, device=src.device)
        scores[:, 1:] = float("-inf")                   # start with one live beam per sentence
        finished = [[] for _ in range(b)]
        alive = torch.ones(b, dtype=torch.bool, device=src.device)
        limit = min(max_len, int(src.size(1) * 2 + 10))
        for step in range(limit):
            logp = self.decode(seqs, memory, src_pad)[:, -1].float().log_softmax(-1)  # [b*beam, V]
            v = logp.size(-1)
            cand = (scores.view(-1, 1) + logp).view(b, beam * v)
            top, idx = cand.topk(2 * beam, dim=1)
            beam_idx, tok = idx // v, idx % v
            new_seqs, new_scores = [], torch.full((b, beam), float("-inf"), device=src.device)
            base = torch.arange(b, device=src.device)[:, None] * beam
            next_rows = torch.zeros(b, beam, dtype=torch.long, device=src.device)
            next_tok = torch.full((b, beam), PAD, dtype=torch.long, device=src.device)
            for i in range(b):
                if not alive[i]:
                    continue
                k = 0
                for s, bi, t in zip(top[i].tolist(), beam_idx[i].tolist(), tok[i].tolist()):
                    if s == float("-inf"):
                        break
                    if t == EOS:
                        hyp = seqs[base[i, 0] + bi, 1:].tolist()
                        finished[i].append((s / ((len(hyp) + 1) ** len_penalty), hyp))
                        continue
                    next_rows[i, k], next_tok[i, k], new_scores[i, k] = base[i, 0] + bi, t, s
                    k += 1
                    if k == beam:
                        break
                best_alive = new_scores[i].max().item() / ((step + 2) ** len_penalty)
                if len(finished[i]) >= beam and max(f[0] for f in finished[i]) >= best_alive:
                    alive[i] = False
            if not alive.any():
                break
            seqs = torch.cat([seqs[next_rows.view(-1)], next_tok.view(-1, 1)], 1)
            scores = new_scores
        out = []
        for i in range(b):
            if not finished[i]:  # fall back to the best unfinished hypothesis
                j = int(scores[i].argmax())
                finished[i].append((0.0, seqs[i * beam + j, 1:].tolist()))
            out.append(max(finished[i], key=lambda f: f[0])[1])
        return out
