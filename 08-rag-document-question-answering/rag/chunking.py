"""Split documents into overlapping word windows that respect sentence boundaries."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_SENT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int
    meta: dict = field(default_factory=dict)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(re.sub(r"\s+", " ", text)) if s.strip()]


def chunk_text(text: str, source: str, max_words: int = 180, overlap_words: int = 40) -> list[Chunk]:
    sents = split_sentences(text)
    chunks, cur, cur_len = [], [], 0
    for s in sents:
        n = len(s.split())
        if cur and cur_len + n > max_words:
            chunks.append(" ".join(cur))
            # keep trailing sentences (up to overlap_words) as context for the next chunk
            keep, k = [], 0
            for prev in reversed(cur):
                k += len(prev.split())
                if k > overlap_words:
                    break
                keep.insert(0, prev)
            cur, cur_len = keep, sum(len(x.split()) for x in keep)
        cur.append(s); cur_len += n
    if cur:
        chunks.append(" ".join(cur))
    return [Chunk(c, source, i) for i, c in enumerate(chunks)]


def load_file(path: str) -> str:
    if path.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()
