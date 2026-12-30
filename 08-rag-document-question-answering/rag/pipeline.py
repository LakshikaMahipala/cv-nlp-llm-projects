"""End-to-end pipeline: chunks -> retriever (-> reranker) -> LLM answer with sources."""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

from .chunking import Chunk, chunk_text, load_file
from .generator import build_messages
from .retrievers import BM25, DenseRetriever, HybridRetriever


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Chunk]


class RAGPipeline:
    def __init__(self, chunks: list[Chunk], embed=None, generator=None, reranker=None, mode: str = "hybrid",
                 k: int = 4, query_prefix: str = "Represent this sentence for searching relevant passages: "):
        self.chunks, self.generator, self.reranker, self.k = chunks, generator, reranker, k
        texts = [c.text for c in chunks]
        self.texts = texts
        bm25 = BM25(texts)
        dense = DenseRetriever(texts, embed, query_prefix) if embed is not None else None
        if mode == "bm25" or dense is None:
            self.retriever = bm25
        elif mode == "dense":
            self.retriever = dense
        else:
            self.retriever = HybridRetriever(bm25, dense)

    @classmethod
    def from_folder(cls, folder: str, patterns=("*.md", "*.txt", "*.pdf"), **kw):
        chunks = []
        for pat in patterns:
            for path in sorted(glob.glob(os.path.join(folder, "**", pat), recursive=True)):
                chunks += chunk_text(load_file(path), os.path.relpath(path, folder))
        return cls(chunks, **kw)

    def retrieve(self, question: str, k: int | None = None) -> list[int]:
        k = k or self.k
        if self.reranker is not None:
            cand = self.retriever.search(question, max(20, 4 * k))
            return [i for i, _ in self.reranker.rerank(question, self.texts, cand, k)]
        return [i for i, _ in self.retriever.search(question, k)]

    def ask(self, question: str) -> Answer:
        idx = self.retrieve(question)
        passages = [self.texts[i] for i in idx]
        ans = self.generator([build_messages(question, passages)])[0] if self.generator else ""
        return Answer(question, ans, [self.chunks[i] for i in idx])
