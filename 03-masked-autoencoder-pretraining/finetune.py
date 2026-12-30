"""Evaluate an encoder on labelled data.

Modes
  linear    freeze the encoder, train only a linear classifier on pooled features
  finetune  train encoder + head end-to-end
Init
  --ckpt path/to/mae.pt   start from MAE pre-trained weights
  (no --ckpt)             random init = supervised-from-scratch baseline

python finetune.py --dataset cifar10 --mode linear   --ckpt results/pretrain/cifar10_p4_m75/mae.pt
python finetune.py --dataset cifar10 --mode finetune --ckpt results/pretrain/cifar10_p4_m75/mae.pt
python finetune.py --dataset cifar10 --mode finetune                       # scratch baseline
python finetune.py --dataset cifar10 --mode finetune --label-fraction 0.1 --ckpt ...
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn as nn

from mae.data import SHAPE, get_split, label_subset, loader
from mae.model import MAEConfig, ViTClassifier
from mae.utils import cosine_lr, device, param_groups


@torch.no_grad()
def accuracy(model, dl, dev):
    model.eval()
    c = n = 0
    for x, y in dl:
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            c += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
        n += y.numel()
    return c / n


@torch.no_grad()
def extract(model, dl, dev):
    model.eval()
    fs, ys = [], []
    for x, y in dl:
        fs.append(model.features(x.to(dev)).float()); ys.append(y.to(dev))
    return torch.cat(fs), torch.cat(ys)


def linear_probe(model, tr_dl, te_dl, dev, epochs=100, lr=1e-3):
    """Features are extracted once; a linear layer (with BN, as in MAE) is trained on them."""
    ftr, ytr = extract(model, tr_dl, dev)
    fte, yte = extract(model, te_dl, dev)
    head = nn.Sequential(nn.BatchNorm1d(ftr.shape[1], affine=False), nn.Linear(ftr.shape[1], 10)).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        head.train()
        perm = torch.randperm(len(ftr), device=dev)
        for i in range(0, len(ftr), 1024):
            idx = perm[i:i + 1024]
            loss = nn.functional.cross_entropy(head(ftr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    head.eval()
    return (head(fte).argmax(1) == yte).float().mean().item()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "mnist", "fake"])
    p.add_argument("--mode", default="finetune", choices=["linear", "finetune"])
    p.add_argument("--ckpt", default=None)
    p.add_argument("--label-fraction", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patch", type=int, default=4, help="only used without --ckpt")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results/eval")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    dev = device()
    if a.ckpt:
        ck = torch.load(a.ckpt, map_location="cpu")
        cfg = MAEConfig(**ck["config"])
    else:
        chans, size = SHAPE[a.dataset]
        cfg = MAEConfig(image_size=size, patch_size=a.patch, in_chans=chans)
    model = ViTClassifier(cfg, 10).to(dev)
    if a.ckpt:
        model.load_mae_encoder(ck["state_dict"])
    init = "mae" if a.ckpt else "scratch"
    tag = f"{a.dataset}_{a.mode}_{init}_labels{int(a.label_fraction * 100)}"
    if a.ckpt:
        tag += "_" + os.path.basename(os.path.dirname(a.ckpt))

    train_aug = get_split(a.dataset, a.data, True, augment=(a.mode == "finetune"))
    train_ds = label_subset(train_aug, a.label_fraction, a.seed)
    test_dl = loader(get_split(a.dataset, a.data, False, False), 512, False, a.workers)
    t0 = time.time()
    if a.mode == "linear":
        acc = linear_probe(model, loader(train_ds, 512, False, a.workers), test_dl, dev)
    else:
        dl = loader(train_ds, a.batch_size, True, a.workers)
        opt = torch.optim.AdamW(param_groups(model, 0.05), lr=a.lr, betas=(0.9, 0.999))
        scaler = torch.amp.GradScaler() if dev.type == "cuda" else None
        crit = nn.CrossEntropyLoss(label_smoothing=0.1)
        total, step = a.epochs * len(dl), 0
        for ep in range(1, a.epochs + 1):
            model.train()
            for x, y in dl:
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                cosine_lr(opt, a.lr, step, total, warmup=max(1, total // 20)); step += 1
                with torch.autocast(dev.type, dtype=torch.float16, enabled=scaler is not None):
                    loss = crit(model(x), y)
                opt.zero_grad(set_to_none=True)
                if scaler:
                    scaler.scale(loss).backward(); scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
                else:
                    loss.backward(); opt.step()
            if ep % 10 == 0 or ep == a.epochs:
                print(f"[{tag}] epoch {ep}/{a.epochs} loss {loss.item():.3f}", flush=True)
        acc = accuracy(model, test_dl, dev)
    res = dict(tag=tag, dataset=a.dataset, mode=a.mode, init=init, label_fraction=a.label_fraction,
               train_images=len(train_ds), test_acc=acc, minutes=(time.time() - t0) / 60,
               ckpt=a.ckpt, patch=cfg.patch_size, mask_ratio=cfg.mask_ratio if a.ckpt else None)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, tag + ".json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
