"""Self-supervised MAE pre-training (no labels are used).

python pretrain.py --dataset cifar10 --epochs 200 --mask-ratio 0.75 --patch 4
python pretrain.py --dataset mnist   --epochs 50  --mask-ratio 0.75 --patch 4
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import torch
import torchvision.utils as vutils

from mae.data import SHAPE, STATS, get_split, loader
from mae.model import MAE, MAEConfig
from mae.utils import cosine_lr, device, param_groups


def save_reconstructions(model, imgs, path, name):
    model.eval()
    masked, rec = model.reconstruct(imgs)
    mean = torch.tensor(STATS[name][0], device=imgs.device).view(1, -1, 1, 1)
    std = torch.tensor(STATS[name][1], device=imgs.device).view(1, -1, 1, 1)
    rows = [(t * std + mean).clamp(0, 1) for t in (imgs, masked, rec)]
    grid = vutils.make_grid(torch.cat(rows), nrow=imgs.shape[0], padding=1)
    vutils.save_image(grid, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "mnist", "fake"])
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--patch", type=int, default=4)
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results/pretrain")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    dev = device()
    chans, size = SHAPE[a.dataset]
    cfg = MAEConfig(image_size=size, patch_size=a.patch, in_chans=chans, dim=a.dim, depth=a.depth,
                    heads=max(1, a.dim // 64), mask_ratio=a.mask_ratio)
    model = MAE(cfg).to(dev)
    ds = get_split(a.dataset, a.data, train=True, augment=True)
    dl = loader(ds, a.batch_size, True, a.workers)
    opt = torch.optim.AdamW(param_groups(model, 0.05), lr=a.lr, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler() if dev.type == "cuda" else None
    total, warm = a.epochs * len(dl), a.warmup_epochs * len(dl)

    tag = f"{a.dataset}_p{a.patch}_m{int(a.mask_ratio * 100)}"
    out = os.path.join(a.out, tag)
    os.makedirs(out, exist_ok=True)
    fixed = next(iter(loader(get_split(a.dataset, a.data, False, False), 8, False, 0)))[0].to(dev)
    hist, step, t0 = [], 0, time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        s = n = 0
        for x, _ in dl:
            x = x.to(dev, non_blocking=True)
            cosine_lr(opt, a.lr, step, total, warm)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=scaler is not None):
                loss, _, _ = model(x)
            opt.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                loss.backward(); opt.step()
            s += loss.item() * x.shape[0]; n += x.shape[0]; step += 1
        hist.append({"epoch": ep, "loss": s / n})
        if ep == 1 or ep % 10 == 0 or ep == a.epochs:
            print(f"[{tag}] epoch {ep}/{a.epochs} loss {s / n:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    torch.save({"config": cfg.__dict__, "state_dict": model.state_dict()}, os.path.join(out, "mae.pt"))
    save_reconstructions(model, fixed, os.path.join(out, "reconstructions.png"), a.dataset)
    with open(os.path.join(out, "history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "loss"]); w.writeheader(); w.writerows(hist)
    json.dump({"tag": tag, "final_loss": hist[-1]["loss"], "epochs": a.epochs,
               "minutes": (time.time() - t0) / 60, **cfg.__dict__},
              open(os.path.join(out, "summary.json"), "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
