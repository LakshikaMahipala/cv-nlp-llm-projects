"""Fine-tune a backbone on the 100-sports dataset and evaluate it on the test split.

python train.py --data /kaggle/input/sports-classification --model vit_b16 --epochs 6
python train.py --data /kaggle/input/sports-classification --model resnet50 --epochs 6
python train.py --data /kaggle/input/sports-classification --model vit_b16_linear --epochs 6 --lr 1e-3
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from sportsvit.data import get_loaders
from sportsvit.engine import (cosine_with_warmup, metrics_from_logits, predict, top_confusions,
                              train_one_epoch)
from sportsvit.models import build_model, head_parameters


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--model", default="vit_b16")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-5, help="backbone LR")
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="results")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dl, val_dl, test_dl, classes = get_loaders(a.data, a.batch_size, a.workers, a.image_size)
    print(f"{len(classes)} classes | train {len(train_dl.dataset)} | val {len(val_dl.dataset)} "
          f"| test {len(test_dl.dataset)}")

    model = build_model(a.model, len(classes), pretrained=not a.no_pretrained).to(device)
    body, head = head_parameters(model)
    groups = [{"params": head, "lr": a.head_lr}] + ([{"params": body, "lr": a.lr}] if body else [])
    opt = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
    total = a.epochs * len(train_dl)
    sched = cosine_with_warmup(opt, warmup_steps=max(1, total // 20), total_steps=total)
    scaler = torch.amp.GradScaler() if device.type == "cuda" else None
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    out = os.path.join(a.out, a.model)
    os.makedirs(out, exist_ok=True)
    best, hist, t0 = -1.0, [], time.time()
    for ep in range(1, a.epochs + 1):
        tl, ta = train_one_epoch(model, train_dl, opt, sched, device, scaler)
        vm = metrics_from_logits(*predict(model, val_dl, device), len(classes))
        hist.append(dict(epoch=ep, train_loss=tl, train_acc=ta, val_top1=vm["top1"], val_f1=vm["macro_f1"]))
        print(f"epoch {ep}/{a.epochs} train loss {tl:.3f} acc {ta:.4f} | val top1 {vm['top1']:.4f} "
              f"macro-F1 {vm['macro_f1']:.4f}", flush=True)
        if vm["top1"] > best:
            best = vm["top1"]
            torch.save({"model": a.model, "classes": classes, "state_dict": model.state_dict(),
                        "image_size": a.image_size}, os.path.join(out, "best.pt"))
    minutes = (time.time() - t0) / 60

    ck = torch.load(os.path.join(out, "best.pt"), map_location=device)
    model.load_state_dict(ck["state_dict"])
    tm = metrics_from_logits(*predict(model, test_dl, device), len(classes))
    worst = sorted(zip(classes, tm["per_class_recall"]), key=lambda t: t[1])[:10]
    summary = dict(model=a.model, trainable_params_m=trainable / 1e6, epochs=a.epochs,
                   best_val_top1=best, test_top1=tm["top1"], test_top5=tm["top5"],
                   test_macro_f1=tm["macro_f1"], train_minutes=minutes,
                   worst_classes=worst, top_confusions=top_confusions(tm["confusion"], classes))
    np.savetxt(os.path.join(out, "test_confusion.csv"), tm["confusion"], fmt="%d", delimiter=",")
    with open(os.path.join(out, "history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0])); w.writeheader(); w.writerows(hist)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
