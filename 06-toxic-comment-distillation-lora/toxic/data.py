"""wiki_toxic (OxAISH-AL-LLM/wiki_toxic): Wikipedia talk-page comments from the
Jigsaw Toxic Comment challenge, relabelled as binary toxic / non-toxic.
Splits: train 127,656 | validation 31,915 | test 63,978. About 9-10 % toxic.

Because the data is imbalanced, accuracy alone is misleading: a model that
always answers "non-toxic" already scores about 90 %. We therefore report
toxic-class precision / recall / F1 and PR-AUC, and choose the decision
threshold on the validation split.
"""
from __future__ import annotations


def load_split(split: str, limit: int | None = None, seed: int = 0):
    from datasets import load_dataset
    ds = load_dataset("OxAISH-AL-LLM/wiki_toxic", split=split)
    if limit and limit < len(ds):
        ds = ds.shuffle(seed=seed).select(range(limit))
    return ds


def tokenize(ds, tok, max_len: int = 128):
    enc = ds.map(lambda b: tok(b["comment_text"], truncation=True, max_length=max_len), batched=True,
                 remove_columns=[c for c in ds.column_names if c != "label"])
    return enc.rename_column("label", "labels")
