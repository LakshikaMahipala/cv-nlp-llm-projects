"""Construct a SentenceEncoder from an --init string.

  random              from-scratch BERT config, random weights (no pre-training)
  path/to/bert.pt     our BERT pre-trained with pretrain_bert.py
  hf:<model name>     a Hugging Face checkpoint, e.g. hf:bert-base-uncased
"""
from __future__ import annotations

import torch

from .bert import BertConfig, BertModel
from .model import SentenceEncoder


def build_encoder(init: str, vocab_size: int = 30522, pad_id: int = 0):
    if init.startswith("hf:"):
        from transformers import AutoModel
        m = AutoModel.from_pretrained(init[3:])
        return SentenceEncoder(m, m.config.hidden_size, is_hf=True)
    if init == "random":
        cfg = BertConfig(vocab_size=vocab_size, pad_id=pad_id, max_len=128)
        return SentenceEncoder(BertModel(cfg), cfg.hidden, is_hf=False)
    ck = torch.load(init, map_location="cpu")
    cfg = BertConfig(**ck["config"])
    m = BertModel(cfg)
    m.load_state_dict(ck["state_dict"])
    return SentenceEncoder(m, cfg.hidden, is_hf=False)
