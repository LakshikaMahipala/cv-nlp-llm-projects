"""Anthropic HH-RLHF -> conversational preference format.

Each raw row holds two full dialogues ("chosen" and "rejected") that share
every turn except the last assistant reply::

    \\n\\nHuman: ... \\n\\nAssistant: ... \\n\\nHuman: ... \\n\\nAssistant: <final reply>

We split them into
    prompt   = list of chat messages before the final reply (shared)
    chosen   = [{"role": "assistant", "content": preferred reply}]
    rejected = [{"role": "assistant", "content": other reply}]
which is the conversational format TRL's DPOTrainer expects; the model's own
chat template is applied during training. The original assignment used plain
GPT-2 with raw text, so the policy never saw a proper chat structure.
"""
from __future__ import annotations

import re

_TURN = re.compile(r"\n\n(Human|Assistant): ")


def parse_dialogue(text: str) -> list[dict]:
    parts = _TURN.split("\n\n" + text.lstrip("\n") if not text.startswith("\n\n") else text)
    msgs = []
    for role, content in zip(parts[1::2], parts[2::2]):
        msgs.append({"role": "user" if role == "Human" else "assistant", "content": content.strip()})
    return msgs


def to_preference(row: dict) -> dict | None:
    c, r = parse_dialogue(row["chosen"]), parse_dialogue(row["rejected"])
    if len(c) < 2 or len(r) < 2 or c[-1]["role"] != "assistant" or r[-1]["role"] != "assistant":
        return None
    if c[:-1] != r[:-1] or c[-2]["role"] != "user":
        return None                       # prompts must be identical
    if not c[-1]["content"] or not r[-1]["content"] or c[-1]["content"] == r[-1]["content"]:
        return None
    return {"prompt": c[:-1], "chosen": [c[-1]], "rejected": [r[-1]]}


def load_hh(split: str, subset: str = "helpful-base", limit: int | None = None, seed: int = 0):
    from datasets import Dataset, load_dataset
    raw = load_dataset("Anthropic/hh-rlhf", data_dir=subset, split=split)
    rows = [x for x in map(to_preference, raw) if x is not None]
    ds = Dataset.from_list(rows).shuffle(seed=seed)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return ds
