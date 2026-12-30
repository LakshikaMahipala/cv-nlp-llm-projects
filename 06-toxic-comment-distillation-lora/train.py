"""Train one method and evaluate it on the wiki_toxic test split.

python train.py --method teacher
python train.py --method distill_odd  --teacher results/teacher/model
python train.py --method distill_even --teacher results/teacher/model
python train.py --method lora
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from toxic.data import load_split, tokenize
from toxic.losses import kd_loss
from toxic.metrics import best_threshold, report
from toxic.models import EVEN, ODD, add_lora, count_params, make_student


def loader(ds, tok, bs, shuffle):
    from transformers import DataCollatorWithPadding
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, collate_fn=DataCollatorWithPadding(tok),
                                       num_workers=2)


@torch.no_grad()
def predict_probs(model, dl, dev):
    model.eval()
    probs, labels = [], []
    for b in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            logits = model(**{k: v for k, v in b.items() if k != "labels"}).logits
        probs.append(logits.float().softmax(-1)[:, 1].cpu()); labels.append(b["labels"].cpu())
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


@torch.no_grad()
def latency_ms(model, tok, dev, n=50):
    model.eval()
    x = tok(["you are a wonderful person and I enjoyed reading this article"] * 32, return_tensors="pt",
            padding="max_length", max_length=128).to(dev)
    times = []
    for i in range(n + 5):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            model(**x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        if i >= 5:
            times.append((time.perf_counter() - t) * 1e3)
    return float(np.median(times))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=["teacher", "distill_odd", "distill_even", "lora"])
    p.add_argument("--base", default="bert-base-uncased")
    p.add_argument("--teacher", default="results/teacher/model")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--out", default="results")
    a = p.parse_args()
    lr = a.lr or {"teacher": 2e-5, "distill_odd": 5e-5, "distill_even": 5e-5, "lora": 5e-4}[a.method]

    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.base)
    train = tokenize(load_split("train", a.train_limit), tok, a.max_len)
    val = tokenize(load_split("validation"), tok, a.max_len)
    test = tokenize(load_split("test"), tok, a.max_len)
    print(f"train {len(train):,} | val {len(val):,} | test {len(test):,} | "
          f"toxic share (train) {np.mean(train['labels']):.3f}", flush=True)

    teacher = None
    if a.method == "teacher":
        model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=2)
    elif a.method == "lora":
        model = add_lora(AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=2))
    else:
        teacher = AutoModelForSequenceClassification.from_pretrained(a.teacher).to(dev).eval()
        for q in teacher.parameters():
            q.requires_grad = False
        model = make_student(teacher, ODD if a.method == "distill_odd" else EVEN)
    model.to(dev)
    total, trainable = count_params(model)
    print(f"{a.method}: {total / 1e6:.1f}M params, {trainable / 1e6:.2f}M trainable, lr {lr}", flush=True)

    dl = loader(train, tok, a.batch_size, True)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=lr, weight_decay=0.01)
    steps = a.epochs * len(dl)
    warm = int(0.06 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(1, warm), max(0.0, (steps - s) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler() if dev.type == "cuda" else None
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        for i, b in enumerate(dl):
            b = {k: v.to(dev) for k, v in b.items()}
            inputs = {k: v for k, v in b.items() if k != "labels"}
            with torch.autocast(dev.type, dtype=torch.float16, enabled=scaler is not None):
                logits = model(**inputs).logits
                if teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher(**inputs).logits
                    loss = kd_loss(logits.float(), t_logits.float(), b["labels"], a.alpha, a.temperature)
                else:
                    loss = torch.nn.functional.cross_entropy(logits.float(), b["labels"])
            opt.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
            else:
                loss.backward(); opt.step()
            sched.step()
            if i % 500 == 0:
                print(f"epoch {ep + 1} step {i}/{len(dl)} loss {loss.item():.4f} ({(time.time() - t0) / 60:.0f} min)", flush=True)
    minutes = (time.time() - t0) / 60

    vp, vl = predict_probs(model, loader(val, tok, 128, False), dev)
    thr = best_threshold(vp, vl)
    tp, tl = predict_probs(model, loader(test, tok, 128, False), dev)
    res = {"method": a.method, "params_m": total / 1e6, "trainable_params_m": trainable / 1e6,
           "train_minutes": minutes, "latency_ms_bs32": latency_ms(model, tok, dev),
           "test_at_0.5": report(tp, tl, 0.5), "test_at_tuned_threshold": report(tp, tl, thr)}
    out = os.path.join(a.out, a.method)
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=2)
    save = model.merge_and_unload() if a.method == "lora" else model
    save.save_pretrained(os.path.join(out, "model")); tok.save_pretrained(os.path.join(out, "model"))
    json.dump({"threshold": thr}, open(os.path.join(out, "model", "threshold.json"), "w"))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
