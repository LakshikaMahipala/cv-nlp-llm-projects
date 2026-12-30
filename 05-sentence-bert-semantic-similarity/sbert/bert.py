"""A compact BERT (Devlin et al., 2018) written from scratch.

Only standard PyTorch layers are used so every step is visible:
token + position + segment embeddings -> N transformer encoder layers ->
(a) masked-language-model head (tied to the token embeddings) and
(b) optional next-sentence-prediction head on [CLS].
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BertConfig:
    vocab_size: int = 30522
    hidden: int = 256
    layers: int = 4
    heads: int = 4
    intermediate: int = 1024
    max_len: int = 512
    type_vocab: int = 2
    dropout: float = 0.1
    pad_id: int = 0


class Embeddings(nn.Module):
    def __init__(self, c: BertConfig):
        super().__init__()
        self.tok = nn.Embedding(c.vocab_size, c.hidden, padding_idx=c.pad_id)
        self.pos = nn.Embedding(c.max_len, c.hidden)
        self.seg = nn.Embedding(c.type_vocab, c.hidden)
        self.norm = nn.LayerNorm(c.hidden, eps=1e-12)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, ids, segments=None):
        pos = torch.arange(ids.size(1), device=ids.device)[None]
        segments = torch.zeros_like(ids) if segments is None else segments
        return self.drop(self.norm(self.tok(ids) + self.pos(pos) + self.seg(segments)))


class EncoderLayer(nn.Module):
    """Post-LN layer exactly as in the BERT paper."""

    def __init__(self, c: BertConfig):
        super().__init__()
        self.heads = c.heads
        self.qkv = nn.Linear(c.hidden, 3 * c.hidden)
        self.proj = nn.Linear(c.hidden, c.hidden)
        self.norm1 = nn.LayerNorm(c.hidden, eps=1e-12)
        self.ff = nn.Sequential(nn.Linear(c.hidden, c.intermediate), nn.GELU(), nn.Linear(c.intermediate, c.hidden))
        self.norm2 = nn.LayerNorm(c.hidden, eps=1e-12)
        self.drop = nn.Dropout(c.dropout)
        self.p = c.dropout

    def forward(self, x, attn_mask):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        # attn_mask: [B, 1, 1, T] bool, True = may attend
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.p if self.training else 0.0)
        x = self.norm1(x + self.drop(self.proj(a.transpose(1, 2).reshape(b, t, d))))
        return self.norm2(x + self.drop(self.ff(x)))


class BertModel(nn.Module):
    def __init__(self, c: BertConfig):
        super().__init__()
        self.config = c
        self.emb = Embeddings(c)
        self.layers = nn.ModuleList(EncoderLayer(c) for _ in range(c.layers))
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_id)
        mask = attention_mask.bool()[:, None, None, :]
        x = self.emb(input_ids, token_type_ids)
        for layer in self.layers:
            x = layer(x, mask)
        return x                                           # [B, T, H]


class BertForPretraining(nn.Module):
    def __init__(self, c: BertConfig, nsp: bool = False):
        super().__init__()
        self.bert = BertModel(c)
        self.mlm_transform = nn.Sequential(nn.Linear(c.hidden, c.hidden), nn.GELU(), nn.LayerNorm(c.hidden, eps=1e-12))
        self.mlm_bias = nn.Parameter(torch.zeros(c.vocab_size))
        self.nsp = nn.Linear(c.hidden, 2) if nsp else None

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, mlm_labels=None, nsp_labels=None):
        h = self.bert(input_ids, attention_mask, token_type_ids)
        logits = self.mlm_transform(h) @ self.bert.emb.tok.weight.T + self.mlm_bias   # tied weights
        loss = None
        if mlm_labels is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), mlm_labels.view(-1), ignore_index=-100)
            if self.nsp is not None and nsp_labels is not None:
                loss = loss + F.cross_entropy(self.nsp(h[:, 0]), nsp_labels)
        return loss, logits


def mask_tokens(ids: torch.Tensor, vocab_size: int, mask_id: int, special_mask: torch.Tensor, p: float = 0.15):
    """BERT masking: pick 15% of non-special tokens; 80% -> [MASK], 10% -> random, 10% unchanged."""
    labels = ids.clone()
    prob = torch.full(ids.shape, p, device=ids.device).masked_fill(special_mask, 0.0)
    chosen = torch.bernoulli(prob).bool()
    labels[~chosen] = -100
    ids = ids.clone()
    to_mask = torch.bernoulli(torch.full(ids.shape, 0.8, device=ids.device)).bool() & chosen
    ids[to_mask] = mask_id
    to_rand = torch.bernoulli(torch.full(ids.shape, 0.5, device=ids.device)).bool() & chosen & ~to_mask
    ids[to_rand] = torch.randint(vocab_size, ids.shape, device=ids.device)[to_rand]
    return ids, labels
