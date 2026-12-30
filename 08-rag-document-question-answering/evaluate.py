"""Benchmark retrieval and answer quality on rag-mini-wikipedia.

Dataset: rag-datasets/rag-mini-wikipedia (CC-BY-SA, Wikipedia-derived)
  text-corpus      3,200 passages
  question-answer    918 question / short-answer pairs

Retrieval metric: answer recall@k = share of questions whose gold answer
string occurs in at least one of the top-k chunks (the corpus has no gold
passage ids, so this is the standard proxy).
Answer metrics: exact match, token F1 and "contains answer" against gold.
Systems: closed-book LLM (no retrieval), BM25, dense, hybrid, hybrid+rerank.

python evaluate.py --n 300 --out results
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from rag.chunking import Chunk
from rag.generator import Generator, build_messages
from rag.metrics import contains, exact_match, f1, normalize, strip_citations
from rag.retrievers import BM25, CrossEncoderReranker, DenseRetriever, HybridRetriever, sentence_transformer_embedder

BGE_PREFIX = "Represent this sentence for searching relevant passages: "


def load_data(n):
    from datasets import load_dataset
    corpus = load_dataset("rag-datasets/rag-mini-wikipedia", "text-corpus", split="passages")
    qa = load_dataset("rag-datasets/rag-mini-wikipedia", "question-answer", split="test")
    qa = qa.filter(lambda r: r["answer"] and normalize(str(r["answer"])) not in ("yes", "no"))
    qa = qa.shuffle(seed=0).select(range(min(n, len(qa))))
    texts = [t for t in corpus["passage"] if t and len(t.split()) > 3]
    return texts, list(qa["question"]), [str(x) for x in qa["answer"]]


def answer_recall(texts, rankings, answers, k):
    hits = [any(normalize(ans) in normalize(texts[i]) for i, _ in r[:k]) for r, ans in zip(rankings, answers)]
    return float(np.mean(hits) * 100)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--embedder", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    texts, questions, answers = load_data(a.n)
    print(f"{len(texts):,} passages | {len(questions)} questions", flush=True)
    t0 = time.time()
    embed = sentence_transformer_embedder(a.embedder)
    bm25, dense = BM25(texts), DenseRetriever(texts, embed, BGE_PREFIX)
    hybrid = HybridRetriever(bm25, dense)
    reranker = CrossEncoderReranker()
    print(f"indexing {time.time() - t0:.0f}s", flush=True)

    rankings = {"bm25": [bm25.search(q, 20) for q in questions],
                "dense": [dense.search(q, 20) for q in questions],
                "hybrid": [hybrid.search(q, 20) for q in questions]}
    rankings["hybrid+rerank"] = [reranker.rerank(q, texts, r, 20) for q, r in zip(questions, rankings["hybrid"])]
    retrieval = [{"retriever": name, **{f"recall@{k}": answer_recall(texts, r, answers, k) for k in (1, 4, 10)}}
                 for name, r in rankings.items()]
    pd.DataFrame(retrieval).to_csv(os.path.join(a.out, "retrieval.csv"), index=False)
    print(pd.DataFrame(retrieval).to_markdown(index=False, floatfmt=".1f"), flush=True)

    gen = Generator(a.llm)
    systems = {"closed_book": None, **rankings}
    rows, samples = [], {}
    for name, ranks in systems.items():
        preds = []
        for i in range(0, len(questions), 8):
            batch = []
            for j in range(i, min(i + 8, len(questions))):
                passages = None if ranks is None else [texts[d] for d, _ in ranks[j][:a.k]]
                batch.append(build_messages(questions[j], passages))
            preds += gen(batch)
        clean = [strip_citations(x) for x in preds]
        idk = np.mean(["don't know" in x.lower() for x in clean]) * 100
        rows.append({"system": name, "exact_match": np.mean([exact_match(x, g) for x, g in zip(clean, answers)]) * 100,
                     "f1": np.mean([f1(x, g) for x, g in zip(clean, answers)]) * 100,
                     "contains_answer": np.mean([contains(x, g) for x, g in zip(clean, answers)]) * 100,
                     "abstained_%": idk})
        samples[name] = [{"q": q, "gold": g, "pred": x} for q, g, x in zip(questions[:25], answers[:25], preds[:25])]
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "answers.csv"), index=False)
    json.dump(samples, open(os.path.join(a.out, "samples.json"), "w"), indent=2)
    print(df.to_markdown(index=False, floatfmt=".1f"))


if __name__ == "__main__":
    main()
