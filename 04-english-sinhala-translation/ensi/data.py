"""Corpus loading.

* Training / in-domain test: OPUS-100 en-si (Helsinki-NLP/opus-100, config "en-si"):
  ~979k training pairs, 2,000 dev, 2,000 test; mixed web/subtitle domain.
* General-domain benchmark (optional): FLORES+ devtest (openlanguagedata/flores_plus,
  eng_Latn / sin_Sinh, 1,012 sentences). It is gated on the Hugging Face Hub:
  accept the terms once and set HF_TOKEN, otherwise it is skipped.
"""
from __future__ import annotations

import os


def load_opus100(split: str, limit: int | None = None):
    from datasets import load_dataset
    ds = load_dataset("Helsinki-NLP/opus-100", "en-si", split=split)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return [(r["translation"]["en"], r["translation"]["si"]) for r in ds]


def load_flores(split: str = "devtest"):
    """Return aligned (en, si) pairs, or None if the gated dataset is not accessible."""
    try:
        from datasets import load_dataset
        tok = os.environ.get("HF_TOKEN")
        en = load_dataset("openlanguagedata/flores_plus", "eng_Latn", split=split, token=tok)
        si = load_dataset("openlanguagedata/flores_plus", "sin_Sinh", split=split, token=tok)
    except Exception as e:  # noqa: BLE001 - any auth/network error means "skip"
        print(f"[flores] skipped: {type(e).__name__}: {str(e)[:120]}")
        return None
    si_by_id = {r["id"]: r["text"] for r in si}
    return [(r["text"], si_by_id[r["id"]]) for r in en if r["id"] in si_by_id]
