"""Masked-language-model pre-training of the from-scratch BERT on WikiText-103.

python pretrain_bert.py --out results/bert_mini --time-budget-min 60
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

from sbert.bert import BertConfig, BertForPretraining, mask_tokens


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/bert_mini")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--max-steps", type=int, default=100000)
    p.add_argument("--time-budget-min", type=float, default=60)
    p.add_argument("--tokenizer", default="bert-base-uncased")
    a = p.parse_args()

    from transformers import AutoTokenizer
    from sbert.data import load_wikitext

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    ds = load_wikitext("train")
    print(f"{len(ds):,} paragraphs", flush=True)
    enc = ds.map(lambda b: tok(b["text"], truncation=True, max_length=a.seq_len, padding="max_length"),
                 batched=True, remove_columns=ds.column_names, num_proc=4)
    enc.set_format("torch", columns=["input_ids", "attention_mask"])
    dl = torch.utils.data.DataLoader(enc, batch_size=a.batch_size, shuffle=True, drop_last=True, num_workers=2)

    cfg = BertConfig(vocab_size=tok.vocab_size, hidden=a.hidden, layers=a.layers, heads=a.hidden // 64,
                     intermediate=4 * a.hidden, max_len=a.seq_len, pad_id=tok.pad_token_id)
    model = BertForPretraining(cfg).to(dev)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
    warm = 2000
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.05, 1 - s / a.max_steps)))
    scaler = torch.amp.GradScaler() if dev.type == "cuda" else None
    special = torch.tensor(tok.all_special_ids, device=dev)
    t0, step, log = time.time(), 0, []
    model.train()
    while step < a.max_steps:
        for b in dl:
            ids, am = b["input_ids"].to(dev), b["attention_mask"].to(dev)
            inp, labels = mask_tokens(ids, tok.vocab_size, tok.mask_token_id, torch.isin(ids, special))
            with torch.autocast(dev.type, dtype=torch.float16, enabled=scaler is not None):
                loss, _ = model(inp, am, mlm_labels=labels)
            opt.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
            else:
                loss.backward(); opt.step()
            sched.step(); step += 1
            if step % 500 == 0:
                m = (time.time() - t0) / 60
                log.append({"step": step, "mlm_loss": loss.item(), "minutes": m})
                print(f"step {step} mlm loss {loss.item():.3f} ppl {math.exp(loss.item()):.1f} ({m:.0f} min)", flush=True)
            if step >= a.max_steps or time.time() - t0 > a.time_budget_min * 60:
                break
        if time.time() - t0 > a.time_budget_min * 60:
            break
    os.makedirs(a.out, exist_ok=True)
    torch.save({"config": cfg.__dict__, "state_dict": model.bert.state_dict()}, os.path.join(a.out, "bert.pt"))
    json.dump({"steps": step, "log": log, "minutes": (time.time() - t0) / 60, **cfg.__dict__},
              open(os.path.join(a.out, "summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
