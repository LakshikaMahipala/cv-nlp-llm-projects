"""Train a bidirectional English<->Sinhala Transformer from scratch on OPUS-100.

python train_scratch.py --out results/scratch --time-budget-min 180
python train_scratch.py --smoke          # tiny offline run used by the tests
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn as nn

from ensi.batching import collate, token_batches
from ensi.metrics import score
from ensi.model import NMTConfig, TransformerNMT
from ensi.scratch import translate
from ensi.text import clean_corpus
from ensi.tokenizer import PAD, train_spm


def encode_both_directions(pairs, tok, max_len):
    ex = []
    for en, si in pairs:
        ex.append((tok.encode_src(en, "si", max_len), tok.encode_tgt(si, max_len)))
        ex.append((tok.encode_src(si, "en", max_len), tok.encode_tgt(en, max_len)))
    return ex


def smoke_pairs():
    base = [("hello", "ආයුබෝවන්"), ("thank you", "ස්තූතියි"), ("good morning", "සුභ උදෑසනක්"),
            ("how are you", "ඔබට කොහොමද"), ("i am a student", "මම ශිෂ්‍යයෙක්"),
            ("this is a book", "මෙය පොතකි"), ("the school is big", "පාසල විශාලයි")]
    return base * 40


@torch.no_grad()
def dev_loss(model, ex, crit, dev, max_tokens):
    model.eval()
    tot = n = 0.0
    for idx in token_batches(ex, max_tokens, shuffle=False):
        src, tin, tout = collate(ex, idx, dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            logits = model(src, tin)
        loss = crit(logits.float().reshape(-1, logits.size(-1)), tout.reshape(-1))
        k = tout.ne(PAD).sum().item()
        tot += loss.item() * k; n += k
    model.train()
    return tot / n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results/scratch")
    p.add_argument("--vocab", type=int, default=16000)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--max-tokens", type=int, default=12000, help="tokens per batch (src or tgt side)")
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--warmup", type=int, default=4000)
    p.add_argument("--max-steps", type=int, default=60000)
    p.add_argument("--time-budget-min", type=float, default=180)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()

    # ---------------- data ----------------
    if a.smoke:
        train_raw, dev_raw, test_raw = smoke_pairs(), smoke_pairs()[:7], smoke_pairs()[:7]
        a.vocab, a.d_model, a.layers, a.max_steps, a.eval_every, a.warmup = 120, 64, 2, 300, 100, 50
        a.max_tokens, a.accum, a.lr = 600, 1, 3e-3
    else:
        from ensi.data import load_opus100
        train_raw = load_opus100("train", a.train_limit)
        dev_raw, test_raw = load_opus100("validation"), load_opus100("test")
    train, stats = clean_corpus(train_raw)
    dev_pairs, _ = clean_corpus(dev_raw)
    print("cleaning:", stats, flush=True)
    json.dump(stats, open(os.path.join(a.out, "cleaning_stats.json"), "w"), indent=2)

    spm_prefix = os.path.join(a.out, "spm")
    tok = train_spm((s for pair in train for s in pair), spm_prefix, a.vocab)
    cfg = NMTConfig(vocab_size=len(tok), d_model=a.d_model, nhead=max(1, a.d_model // 64),
                    enc_layers=a.layers, dec_layers=a.layers, ff=4 * a.d_model)
    train_ex = encode_both_directions(train, tok, cfg.max_len)
    dev_ex = encode_both_directions(dev_pairs, tok, cfg.max_len)
    print(f"train examples (both directions): {len(train_ex):,} | dev {len(dev_ex):,}", flush=True)

    # ---------------- model ----------------
    model = TransformerNMT(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params / 1e6:.1f}M", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.98), eps=1e-9)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / a.warmup, math.sqrt(a.warmup / (s + 1))))  # inverse-sqrt
    crit = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)
    scaler = torch.amp.GradScaler() if dev.type == "cuda" else None

    step, epoch, best, log = 0, 0, float("inf"), []
    budget_s = a.time_budget_min * 60
    done = False
    while not done:
        epoch += 1
        batches = token_batches(train_ex, a.max_tokens, seed=a.seed + epoch)
        for bi, idx in enumerate(batches):
            src, tin, tout = collate(train_ex, idx, dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=scaler is not None):
                logits = model(src, tin)
                loss = crit(logits.reshape(-1, logits.size(-1)), tout.reshape(-1)) / a.accum
            (scaler.scale(loss) if scaler else loss).backward()
            if (bi + 1) % a.accum:
                continue
            if scaler:
                scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            (scaler.step(opt) if scaler else opt.step())
            if scaler:
                scaler.update()
            opt.zero_grad(set_to_none=True); sched.step(); step += 1
            if step % a.eval_every == 0:
                dl = dev_loss(model, dev_ex, crit, dev, a.max_tokens)
                elapsed = (time.time() - t_start) / 60
                log.append({"step": step, "epoch": epoch, "train_loss": loss.item() * a.accum,
                            "dev_loss": dl, "minutes": elapsed})
                print(f"step {step} ep {epoch} train {loss.item() * a.accum:.3f} dev {dl:.3f} "
                      f"ppl {math.exp(dl):.1f} ({elapsed:.0f} min)", flush=True)
                if dl < best:
                    best = dl
                    torch.save({"config": cfg.__dict__, "state_dict": model.state_dict(), "step": step},
                               os.path.join(a.out, "best.pt"))
            if step >= a.max_steps or time.time() - t_start > budget_s:
                done = True
                break
    if not os.path.exists(os.path.join(a.out, "best.pt")):
        torch.save({"config": cfg.__dict__, "state_dict": model.state_dict(), "step": step},
                   os.path.join(a.out, "best.pt"))
    json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"), indent=2)

    # quick in-domain check (full evaluation: evaluate.py)
    ck = torch.load(os.path.join(a.out, "best.pt"), map_location=dev)
    model.load_state_dict(ck["state_dict"])
    test, _ = clean_corpus(test_raw)
    sample = test[:300]
    res = {}
    for s, t in (("en", "si"), ("si", "en")):
        srcs = [p[0] if s == "en" else p[1] for p in sample]
        refs = [p[1] if s == "en" else p[0] for p in sample]
        res[f"{s}->{t}"] = score(translate(model, tok, srcs, s, t), refs)
    summary = {"params_m": n_params / 1e6, "steps": step, "best_dev_loss": best, "quick_test_300": res,
               "train_minutes": (time.time() - t_start) / 60, "config": cfg.__dict__}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
