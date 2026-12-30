import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from rag.chunking import chunk_text
from rag.generator import build_messages
from rag.metrics import contains, exact_match, f1, strip_citations
from rag.pipeline import RAGPipeline
from rag.retrievers import BM25, DenseRetriever, rrf

DOCS = ["Colombo is the commercial capital of Sri Lanka.",
        "The Eiffel Tower is in Paris and was completed in 1889.",
        "Photosynthesis converts light energy into chemical energy in plants."]


def bag_of_words_embed(texts):
    vocab = sorted({w for d in DOCS for w in d.lower().replace(".", "").split()})
    return np.array([[t.lower().count(w) for w in vocab] for t in texts], dtype=float) + 1e-3


def test_chunking_overlap_and_limits():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    ch = chunk_text(text, "doc", max_words=50, overlap_words=10)
    assert len(ch) > 3 and all(len(c.text.split()) <= 50 for c in ch)
    assert ch[0].text.split(".")[-2].strip() in ch[1].text      # last sentence repeated as overlap


def test_bm25_and_dense_find_right_doc():
    assert BM25(DOCS).search("When was the Eiffel Tower completed?", 1)[0][0] == 1
    assert DenseRetriever(DOCS, bag_of_words_embed).search("light energy plants", 1)[0][0] == 2


def test_rrf_prefers_docs_ranked_high_by_both():
    fused = rrf([[(1, 9.), (2, 5.), (3, 1.)], [(2, .9), (1, .8), (4, .1)]], k=4)
    assert {fused[0][0], fused[1][0]} == {1, 2} and fused[-1][0] in (3, 4)


def test_pipeline_retrieves_and_passes_context():
    seen = {}

    def fake_llm(batch):
        seen["msgs"] = batch[0]
        return ["Colombo [1]"]

    from rag.chunking import Chunk
    rag = RAGPipeline([Chunk(d, f"d{i}", 0) for i, d in enumerate(DOCS)], embed=bag_of_words_embed,
                      generator=fake_llm, k=1)
    res = rag.ask("What is the commercial capital of Sri Lanka?")
    assert res.sources[0].source == "d0" and "[1] Colombo" in seen["msgs"][1]["content"]
    assert strip_citations(res.answer) == "Colombo"


def test_metrics():
    assert exact_match("The Colombo.", "colombo") == 1.0
    assert 0 < f1("in Colombo city", "Colombo") < 1
    assert contains("It was finished in 1889 [2]", "1889") == 1.0
    assert build_messages("q", None)[0]["role"] == "system"
