from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn


def cosine_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * t))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def train_one_epoch(model, loader, optimizer, scheduler, device, scaler, label_smoothing=0.1,
                    max_grad_norm=1.0):
    model.train()
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    n = correct = 0
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=scaler is not None):
            logits = model(x)
            loss = crit(logits, y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer); scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
        scheduler.step()
        loss_sum += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return loss_sum / n, correct / n


@torch.no_grad()
def predict(model, loader, device):
    """Return (logits [N, C] float32, labels [N]) for a whole loader."""
    model.eval()
    outs, ys = [], []
    for x, y in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            outs.append(model(x.to(device)).float().cpu())
        ys.append(y)
    return torch.cat(outs), torch.cat(ys)


def metrics_from_logits(logits: torch.Tensor, labels: torch.Tensor, num_classes: int) -> dict:
    pred = logits.argmax(1)
    top5 = logits.topk(min(5, num_classes), 1).indices.eq(labels[:, None]).any(1).float().mean().item()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (labels.numpy(), pred.numpy()), 1)
    tp = cm.diagonal().astype(float)
    prec = tp / cm.sum(0).clip(min=1)
    rec = tp / cm.sum(1).clip(min=1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec + 1e-12), 0.0)
    return dict(top1=float(tp.sum() / cm.sum()), top5=top5, macro_f1=float(f1.mean()),
                per_class_recall=rec.tolist(), confusion=cm)


def top_confusions(cm: np.ndarray, classes, k: int = 10):
    off = cm.copy(); np.fill_diagonal(off, 0)
    idx = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:k], off.shape))[0]
    return [(classes[i], classes[j], int(off[i, j])) for i, j in idx if off[i, j] > 0]
