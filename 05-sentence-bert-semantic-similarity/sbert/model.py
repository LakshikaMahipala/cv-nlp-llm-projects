"""Sentence-BERT (Reimers & Gurevych, 2019).

A siamese network: the *same* encoder embeds sentence A and sentence B,
token vectors are mean-pooled into sentence vectors u and v, and

* for NLI training, a softmax classifier is applied to [u, v, |u - v|]
  (3 classes: entailment / neutral / contradiction);
* at inference, similarity = cosine(u, v) - no classifier needed, so a corpus
  can be embedded once and searched quickly.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def mean_pool(token_emb: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    m = attention_mask.unsqueeze(-1).to(token_emb.dtype)
    return (token_emb * m).sum(1) / m.sum(1).clamp(min=1e-9)


class SentenceEncoder(nn.Module):
    """Wraps either a Hugging Face AutoModel or our from-scratch BertModel."""

    def __init__(self, backbone: nn.Module, hidden: int, is_hf: bool):
        super().__init__()
        self.backbone, self.hidden, self.is_hf = backbone, hidden, is_hf

    def forward(self, input_ids, attention_mask):
        if self.is_hf:
            h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        else:
            h = self.backbone(input_ids, attention_mask)
        return mean_pool(h, attention_mask)


class SBERTClassifier(nn.Module):
    def __init__(self, encoder: SentenceEncoder, num_labels: int = 3):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(3 * encoder.hidden, num_labels)

    def forward(self, a_ids, a_mask, b_ids, b_mask):
        u, v = self.encoder(a_ids, a_mask), self.encoder(b_ids, b_mask)
        return self.classifier(torch.cat([u, v, (u - v).abs()], -1))


def cosine_scores(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(u, v, dim=-1)
