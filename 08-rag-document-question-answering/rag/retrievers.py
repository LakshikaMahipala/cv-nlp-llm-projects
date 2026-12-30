"""Sparse, dense and hybrid retrievers.

* BM25        - classic lexical ranking (Robertson & Zaragoza); strong on exact names/numbers.
* Dense       - bi-encoder embeddings (default BAAI/bge-small-en-v1.5) + cosine similarity;
                handles paraphrases. A numpy matrix is enough for tens of thousands of
                chunks; swap in FAISS for millions.
* Hybrid      - Reciprocal Rank Fusion (Cormack et al., 2009) of BM25 and dense ranks.
* Reranker    - cross-encoder (cross-encoder/ms-marco-MiniLM-L-6-v2) that re-scores the
                top candidates by reading query and chunk together.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to in on for and or is are was were be by with as at from that this it its "
           "what which who whom when where why how did does do".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.len = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = self.len.mean() if len(self.len) else 0.0
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.docs))
        for w in set(tokenize(query)):
            if w not in self.idf:
                continue
            tf = np.array([d.get(w, 0) for d in self.docs], dtype=float)
            s += self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.len / self.avg))
        return s

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        s = self.scores(query)
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx]


class DenseRetriever:
    """`embed` maps a list of strings to an [N, D] array; queries may need a prefix (BGE does)."""

    def __init__(self, texts: list[str], embed, query_prefix: str = ""):
        self.embed, self.query_prefix = embed, query_prefix
        self.matrix = self._norm(np.asarray(embed(texts), dtype=np.float32))

    @staticmethod
    def _norm(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        q = self._norm(np.asarray(self.embed([self.query_prefix + query]), dtype=np.float32))[0]
        s = self.matrix @ q
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx]


def rrf(rankings: list[list[tuple[int, float]]], k: int, c: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum_r 1 / (c + rank_r(d))."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (doc, _) in enumerate(ranking):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (c + rank + 1)
    return sorted(fused.items(), key=lambda t: -t[1])[:k]


class HybridRetriever:
    def __init__(self, bm25: BM25, dense: DenseRetriever, pool: int = 30):
        self.bm25, self.dense, self.pool = bm25, dense, pool

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        return rrf([self.bm25.search(query, self.pool), self.dense.search(query, self.pool)], k)


def sentence_transformer_embedder(name: str = "BAAI/bge-small-en-v1.5", device: str | None = None):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(name, device=device)
    return lambda texts: model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)


class CrossEncoderReranker:
    def __init__(self, name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: str | None = None):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(name, device=device)

    def rerank(self, query: str, texts: list[str], candidates: list[tuple[int, float]], k: int):
        if not candidates:
            return []
        scores = self.model.predict([(query, texts[i]) for i, _ in candidates])
        order = np.argsort(-np.asarray(scores))[:k]
        return [(candidates[j][0], float(scores[j])) for j in order]
