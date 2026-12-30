"""Datasets (all from the Hugging Face Hub).

* SNLI  (stanfordnlp/snli)         550k train / 10k test
* MNLI  (nyu-mll/glue, "mnli")     393k train / 9.8k validation_matched
* STS-B (sentence-transformers/stsb) 1,379 test pairs, gold similarity in [0, 1]
* WikiText-103 (Salesforce/wikitext) raw text for MLM pre-training
Rows with label -1 (no annotator agreement) are removed from NLI data.
"""
from __future__ import annotations

LABELS = ["entailment", "neutral", "contradiction"]


def load_nli(split: str, use_mnli: bool = True, limit: int | None = None):
    from datasets import concatenate_datasets, load_dataset
    parts = [load_dataset("stanfordnlp/snli", split=split)]
    if use_mnli and split == "train":
        parts.append(load_dataset("nyu-mll/glue", "mnli", split="train")
                     .select_columns(["premise", "hypothesis", "label"]))
    ds = concatenate_datasets(parts).filter(lambda r: r["label"] in (0, 1, 2))
    ds = ds.shuffle(seed=0)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return ds


def load_stsb(split: str = "test"):
    from datasets import load_dataset
    return load_dataset("sentence-transformers/stsb", split=split)


def load_wikitext(split: str = "train"):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    return ds.filter(lambda r: len(r["text"].split()) > 8 and not r["text"].strip().startswith("="))
