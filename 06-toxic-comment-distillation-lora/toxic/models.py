"""Model builders.

teacher       bert-base-uncased (12 layers, 110M) fully fine-tuned
distill_odd   6-layer student initialised from teacher layers 1,3,5,7,9,11 (1-indexed)
distill_even  6-layer student initialised from teacher layers 2,4,6,8,10,12
lora          bert-base-uncased frozen + LoRA (r=8) on query/value + trainable classifier
"""
from __future__ import annotations

import copy

import torch.nn as nn

ODD = [0, 2, 4, 6, 8, 10]    # 0-indexed positions of layers 1,3,...,11
EVEN = [1, 3, 5, 7, 9, 11]   # layers 2,4,...,12


def make_student(teacher: nn.Module, keep: list[int]) -> nn.Module:
    """Copy the teacher and keep only the selected encoder layers.

    Embeddings, pooler and classifier come from the (fine-tuned) teacher, so
    the student starts from a sensible point instead of random weights.
    """
    student = copy.deepcopy(teacher)
    layers = student.bert.encoder.layer
    student.bert.encoder.layer = nn.ModuleList(layers[i] for i in keep)
    student.config.num_hidden_layers = len(keep)
    return student


def add_lora(model: nn.Module, r: int = 8, alpha: int = 16, dropout: float = 0.1):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=["query", "value"],
                     task_type="SEQ_CLS")          # SEQ_CLS keeps the classifier trainable
    return get_peft_model(model, cfg)


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
