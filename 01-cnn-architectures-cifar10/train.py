"""Train one or more CIFAR-10 models and save metrics to results/<model>/.

Example
-------
python train.py --models alexnet_lrn alexnet_bn googlenet googlenet_noaux --epochs 30
python train.py --models googlenet --epochs 1 --limit 512   # quick smoke test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from cnnarch.data import CLASSES, get_loaders
from cnnarch.engine import evaluate, measure_latency, train_one_epoch
from cnnarch.models import build_model, count_parameters

# Networks without BatchNorm cannot take the large learning rate safely.
DEFAULT_LR = {"alexnet_lrn": 0.02, "alexnet_none": 0.02}


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def run(name: str, args, loaders, device) -> dict:
    seed_everything(args.seed)
    train_dl, val_dl, test_dl = loaders
    model = build_model(name).to(device)
    lr = args.lr or DEFAULT_LR.get(name, 0.1)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True,
                          weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=args.epochs,
                                                steps_per_epoch=len(train_dl), pct_start=0.15)
    scaler = torch.amp.GradScaler() if device.type == "cuda" else None
    out_dir = os.path.join(args.out, name)
    os.makedirs(out_dir, exist_ok=True)

    history, best_acc, t0 = [], -1.0, time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_dl, opt, sched, device, scaler,
                                          label_smoothing=args.label_smoothing)
        va_loss, va_acc, _ = evaluate(model, val_dl, device)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc))
        print(f"[{name}] epoch {epoch:3d}/{args.epochs} train {tr_loss:.3f}/{tr_acc:.4f} "
              f"val {va_loss:.3f}/{va_acc:.4f}", flush=True)
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
    train_minutes = (time.time() - t0) / 60

    # Test once, with the checkpoint chosen on the validation split.
    model.load_state_dict(torch.load(os.path.join(out_dir, "best.pt"), map_location=device))
    te_loss, te_acc, cm = evaluate(model, test_dl, device)
    per_class = (cm.diagonal() / cm.sum(1).clip(min=1)).tolist()
    summary = dict(model=name, params_m=count_parameters(model) / 1e6, epochs=args.epochs, lr=lr,
                   best_val_acc=best_acc, test_acc=float(te_acc), test_loss=te_loss,
                   train_minutes=train_minutes,
                   latency_ms_bs1=measure_latency(model, device),
                   per_class_acc=dict(zip(CLASSES, per_class)))
    with open(os.path.join(out_dir, "history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader(); w.writerows(history)
    np.savetxt(os.path.join(out_dir, "confusion_matrix.csv"), cm, fmt="%d", delimiter=",")
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_class_acc"}, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["alexnet_lrn", "alexnet_bn", "googlenet", "googlenet_noaux"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=None, help="peak LR (default depends on model)")
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=None, help="use a small subset (smoke test)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fake-data", action="store_true", help="random images, no download (CI)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = get_loaders(args.data, args.batch_size, args.workers, limit=args.limit, seed=args.seed,
                          fake=args.fake_data)
    rows = [run(m, args, loaders, device) for m in args.models]
    with open(os.path.join(args.out, "comparison.csv"), "w", newline="") as f:
        keys = ["model", "params_m", "best_val_acc", "test_acc", "train_minutes", "latency_ms_bs1"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
