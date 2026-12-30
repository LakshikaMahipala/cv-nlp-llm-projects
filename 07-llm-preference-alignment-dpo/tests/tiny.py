"""A tiny random Qwen2-style model + word-level tokenizer with a chat template.

Lets the whole DPO pipeline run offline in seconds (no downloads)."""
from __future__ import annotations

import torch

CHAT_TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|> {{ m['content'] }} <|end|> {% endfor %}"
                 "{% if add_generation_prompt %}<|assistant|> {% endif %}")
WORDS = ("hello how are you i am fine thanks good bad help me please sure no can what is the weather "
         "sunny rain tell a joke why").split()


def tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    specials = ["<pad>", "<unk>", "<eos>", "<|user|>", "<|assistant|>", "<|system|>", "<|end|>"]
    vocab = {t: i for i, t in enumerate(specials + WORDS)}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>")
    tok.chat_template = CHAT_TEMPLATE
    return tok


def tiny_model_and_tokenizer():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    tok = tiny_tokenizer()
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128,
                      pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return Qwen2ForCausalLM(cfg), tok


def tiny_preferences(n: int):
    from datasets import Dataset
    rows = [{"prompt": [{"role": "user", "content": "can you help me please"}],
             "chosen": [{"role": "assistant", "content": "sure i can help"}],
             "rejected": [{"role": "assistant", "content": "no"}]}] * n
    return Dataset.from_list(rows)
