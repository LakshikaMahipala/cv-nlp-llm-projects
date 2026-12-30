"""Training / evaluation loops shared by all models."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from .models import loss_with_aux


def train_one_epoch(model, loader, optimizer, scheduler, device, scaler=None, aux_weight=0.3,
                    label_smoothing=0.0):
    model.train()
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=scaler is not None):
            out = model(x)
            loss = loss_with_aux(out, y, crit, aux_weight)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        logits = out.logits if hasattr(out, "logits") else out
        loss_sum += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device, num_classes=10):
    """Return loss, accuracy and the confusion matrix (rows = true class)."""
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    loss_sum, total = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += crit(logits.float(), y).item()
        pred = logits.argmax(1)
        np.add.at(cm, (y.cpu().numpy(), pred.cpu().numpy()), 1)
        total += y.size(0)
    return loss_sum / total, np.trace(cm) / cm.sum(), cm


@torch.no_grad()
def measure_latency(model, device, batch_size=1, iters=50, warmup=10):
    """Median forward latency in milliseconds for a batch of 32x32 images."""
    model.eval()
    x = torch.randn(batch_size, 3, 32, 32, device=device)
    times = []
    for i in range(warmup + iters):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))
