"""Evaluate one or more systems on OPUS-100 test and FLORES+ devtest, both directions.

python evaluate.py --systems nllb nllb_lora scratch \
    --scratch-dir results/scratch --lora-dir results/nllb_lora --out results/eval
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from ensi.data import load_flores, load_opus100
from ensi.metrics import score
from ensi.text import clean_corpus


def get_translator(name, a):
    if name == "scratch":
        from ensi import scratch
        model, tok = scratch.load(os.path.join(a.scratch_dir, "best.pt"), os.path.join(a.scratch_dir, "spm.model"))
        return lambda texts, s, t: scratch.translate(model, tok, texts, s, t, beam=a.beam)
    from ensi import nllb
    model, tok = nllb.load(lora_dir=a.lora_dir if name == "nllb_lora" else None)
    return lambda texts, s, t: nllb.translate(model, tok, texts, s, t, beam=a.beam)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--systems", nargs="+", default=["nllb", "nllb_lora", "scratch"])
    p.add_argument("--scratch-dir", default="results/scratch")
    p.add_argument("--lora-dir", default="results/nllb_lora")
    p.add_argument("--beam", type=int, default=5)
    p.add_argument("--limit", type=int, default=None, help="sentences per test set")
    p.add_argument("--out", default="results/eval")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    opus, _ = clean_corpus(load_opus100("test"))
    sets = {"opus100_test": opus}
    flores = load_flores("devtest")
    if flores:
        sets["flores_devtest"] = flores
    rows = []
    for system in a.systems:
        tr = get_translator(system, a)
        for set_name, pairs in sets.items():
            pairs = pairs[: a.limit] if a.limit else pairs
            for s, t in (("en", "si"), ("si", "en")):
                srcs = [p_[0] if s == "en" else p_[1] for p_ in pairs]
                refs = [p_[1] if s == "en" else p_[0] for p_ in pairs]
                hyps = tr(srcs, s, t)
                sc = score(hyps, refs)
                rows.append({"system": system, "test_set": set_name, "direction": f"{s}->{t}", **sc})
                print(rows[-1], flush=True)
                with open(os.path.join(a.out, f"{system}.{set_name}.{s}-{t}.tsv"), "w") as f:
                    for x, r, h in zip(srcs, refs, hyps):
                        f.write(f"{x}\t{r}\t{h}\n")
        del tr
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "scores.csv"), index=False)
    print(df.to_markdown(index=False))


if __name__ == "__main__":
    main()
