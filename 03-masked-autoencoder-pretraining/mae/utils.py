import math

import torch


def cosine_lr(optimizer, base_lr: float, step: int, total: int, warmup: int, min_lr: float = 1e-6):
    if step < warmup:
        lr = base_lr * (step + 1) / warmup
    else:
        lr = min_lr + (base_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    for g in optimizer.param_groups:
        g["lr"] = lr * g.get("lr_scale", 1.0)
    return lr


def param_groups(model, weight_decay: float):
    """No weight decay on biases, norms, tokens and position embeddings."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or "token" in n else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
