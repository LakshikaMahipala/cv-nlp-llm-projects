"""Train Sentence-BERT on SNLI+MNLI (softmax objective) and evaluate.

python train_sbert.py --init hf:bert-base-uncased --tag bert_base
python train_sbert.py --init results/bert_mini/bert.pt --tag bert_mini_ours
python train_sbert.py --init random --tag random_init
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score

from sbert.build import build_encoder
from sbert.data import LABELS, load_nli, load_stsb
from sbert.evaluation import sts_eval
from sbert.model import SBERTClassifier


def tok_pair(tok, batch, max_len, dev):
    a = tok(batch["premise"], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
    b = tok(batch["hypothesis"], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
    return a["input_ids"], a["attention_mask"], b["input_ids"], b["attention_mask"]


@torch.no_grad()
def nli_eval(model, tok, ds, dev, max_len, bs=256):
    model.eval()
    preds = []
    for i in range(0, len(ds), bs):
        b = ds[i:i + bs]
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            preds.append(model(*tok_pair(tok, b, max_len, dev)).argmax(-1).cpu())
    pred, gold = torch.cat(preds).numpy(), np.asarray(ds["label"])
    return {"accuracy": float((pred == gold).mean() * 100), "macro_f1": float(f1_score(gold, pred, average="macro") * 100),
            "report": classification_report(gold, pred, target_names=LABELS, digits=3)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", default="hf:bert-base-uncased")
    p.add_argument("--tag", default="bert_base")
    p.add_argument("--tokenizer", default="bert-base-uncased")
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--time-budget-min", type=float, default=120)
    p.add_argument("--out", default="results")
    a = p.parse_args()
    if a.init in ("random",) or a.init.endswith(".pt"):
        a.lr = max(a.lr, 1e-4)       # small / un-pretrained encoders need a larger LR

    from transformers import AutoTokenizer
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    train = load_nli("train", limit=a.train_limit)
    test = load_nli("test", use_mnli=False)
    stsb = load_stsb("test")
    print(f"train {len(train):,} | snli test {len(test):,} | sts-b test {len(stsb):,}", flush=True)

    enc = build_encoder(a.init, tok.vocab_size, tok.pad_token_id)
    model = SBERTClassifier(enc).to(dev)
    out = os.path.join(a.out, a.tag)
    os.makedirs(out, exist_ok=True)
    before = sts_eval(model.encoder, tok, stsb, dev)
    print("STS-B before NLI training:", before, flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * len(train) // a.batch_size
    warm = int(0.1 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(1, warm), max(0.0, (steps - s) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler() if dev.type == "cuda" else None
    crit = nn.CrossEntropyLoss()
    t0, step, done = time.time(), 0, False
    for ep in range(a.epochs):
        model.train()
        for i in range(0, len(train) - a.batch_size + 1, a.batch_size):
            b = train[i:i + a.batch_size]
            y = torch.tensor(b["label"], device=dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=scaler is not None):
                loss = crit(model(*tok_pair(tok, b, a.max_len, dev)), y)
            opt.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
            else:
                loss.backward(); opt.step()
            sched.step(); step += 1
            if step % 1000 == 0:
                print(f"step {step}/{steps} loss {loss.item():.3f} ({(time.time() - t0) / 60:.0f} min)", flush=True)
            if time.time() - t0 > a.time_budget_min * 60:
                done = True
                break
        if done:
            break
    minutes = (time.time() - t0) / 60
    nli = nli_eval(model, tok, test, dev, a.max_len)
    sts = sts_eval(model.encoder, tok, stsb, dev)
    print(nli["report"])
    summary = {"tag": a.tag, "init": a.init, "steps": step, "train_pairs_seen": step * a.batch_size,
               "train_minutes": minutes, "snli_test_acc": nli["accuracy"], "snli_test_macro_f1": nli["macro_f1"],
               "stsb_spearman_before": before["spearman"], "stsb_spearman": sts["spearman"],
               "stsb_pearson": sts["pearson"]}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
    open(os.path.join(out, "snli_report.txt"), "w").write(nli["report"])
    torch.save({"init": a.init, "tokenizer": a.tokenizer, "state_dict": model.encoder.state_dict()},
               os.path.join(out, "encoder.pt"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
