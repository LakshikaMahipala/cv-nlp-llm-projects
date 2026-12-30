"""Fine-tune NLLB-200 (600M) on cleaned OPUS-100 en<->si with LoRA adapters.

LoRA (Hu et al., 2021) trains small low-rank matrices next to the attention
and feed-forward weights, so the 600M-parameter model fits a 16 GB T4 GPU.

python finetune_nllb.py --out results/nllb_lora --train-pairs 200000 --time-budget-min 150
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch

from ensi.data import load_opus100
from ensi.nllb import CODES, DEFAULT_MODEL
from ensi.text import clean_corpus


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--out", default="results/nllb_lora")
    p.add_argument("--train-pairs", type=int, default=200000, help="cleaned pairs (each used in both directions)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--time-budget-min", type=float, default=150)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs, stats = clean_corpus(load_opus100("train"))
    random.shuffle(pairs)
    pairs = pairs[: a.train_pairs]
    examples = [(en, si, "en", "si") for en, si in pairs] + [(si, en, "si", "en") for en, si in pairs]
    random.shuffle(examples)
    print(f"cleaning {stats}; using {len(examples):,} directional examples", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    # fp32 master weights: LoRA params must not be fp16 for stable AdamW updates.
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model, dtype=torch.float32)
    lcfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="SEQ_2_SEQ_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])
    model = get_peft_model(model, lcfg).to(dev)
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = int(len(examples) * a.epochs / (a.batch_size * a.accum))
    warm = max(1, steps // 30)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    scaler = torch.amp.GradScaler() if dev.type == "cuda" else None

    def batch_iter():
        # every yielded batch has a single (src_lang, tgt_lang) pair
        n = int(len(examples) * a.epochs)
        for i in range(0, n, a.batch_size):
            chunk = [examples[j % len(examples)] for j in range(i, min(i + a.batch_size, n))]
            for s, t in (("en", "si"), ("si", "en")):
                sub = [c for c in chunk if c[2] == s]
                if sub:
                    yield sub, s, t

    model.train()
    t0, step, micro, log = time.time(), 0, 0, []
    for sub, s, t in batch_iter():
        tok.src_lang, tok.tgt_lang = CODES[s], CODES[t]
        enc = tok([c[0] for c in sub], text_target=[c[1] for c in sub], return_tensors="pt", padding=True,
                  truncation=True, max_length=128).to(dev)
        enc["labels"][enc["labels"] == tok.pad_token_id] = -100
        with torch.autocast(dev.type, dtype=torch.float16, enabled=scaler is not None):
            loss = model(**enc).loss / a.accum
        (scaler.scale(loss) if scaler else loss).backward()
        micro += 1
        if micro % a.accum:
            continue
        if scaler:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        (scaler.step(opt) if scaler else opt.step())
        if scaler:
            scaler.update()
        opt.zero_grad(set_to_none=True); sched.step(); step += 1
        if step % 200 == 0:
            m = (time.time() - t0) / 60
            log.append({"step": step, "loss": loss.item() * a.accum, "minutes": m})
            print(f"step {step}/{steps} loss {loss.item() * a.accum:.3f} ({m:.0f} min)", flush=True)
        if step >= steps or time.time() - t0 > a.time_budget_min * 60:
            break
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    json.dump({"steps": step, "examples_seen": step * a.batch_size * a.accum, "log": log,
               "minutes": (time.time() - t0) / 60, "args": vars(a)},
              open(os.path.join(a.out, "train_summary.json"), "w"), indent=2)
    print("saved adapters to", a.out)


if __name__ == "__main__":
    main()
