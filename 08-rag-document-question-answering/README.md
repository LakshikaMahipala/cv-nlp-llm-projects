# 08 · Retrieval-augmented generation: ask questions about your documents

This project is a document question-answering system that answers **only from your files and cites its sources**. It also includes a benchmark showing how much each retrieval stage contributes. Everything is built from small parts (no LangChain), so each stage can be inspected and tested.

| | |
|---|---|
| **Retrieval** | BM25 (own implementation) · dense bi-encoder `BAAI/bge-small-en-v1.5` · hybrid (Reciprocal Rank Fusion) · cross-encoder re-ranker `ms-marco-MiniLM-L-6-v2` |
| **Generation** | `Qwen/Qwen2.5-1.5B-Instruct`, grounded prompt with numbered passages, citations and abstention |
| **Benchmark** | `rag-datasets/rag-mini-wikipedia`: 3,200 passages, 918 QA pairs (300 sampled) |
| **App** | Gradio: upload PDF/TXT/MD files or use the default index (this repository's READMEs) |

## Pipeline

```
documents ──► sentence-aware chunking (≈180 words, 40-word overlap)
                      │
question ──► BM25 ─┐  │
             dense ┴─► RRF fusion ─► cross-encoder rerank ─► top-4 passages
                                                              │
                         LLM prompt: "answer only from [1]..[4], cite, or say I don't know"
                                                              │
                                               answer + cited sources
```

- **BM25** is strong on rare exact terms such as names and numbers. **Dense retrieval** catches paraphrases.
- **RRF** fuses the two rankings without score calibration: `score = Σ 1/(60 + rank)`.
- The **cross-encoder** reads the question and passage together. It is more accurate than the bi-encoder, but too slow for the whole corpus, so it re-scores only the top 20 candidates.
- The prompt tells the model to abstain when the passages do not contain the answer. This is the main defence against hallucination.

## Benchmark design

- **Retrieval:** answer recall@k, the share of questions whose gold answer appears in the top-k chunks. The dataset has no gold passage ids, so this is the standard proxy.
- **Answers:** SQuAD-style exact match, token F1, "contains the gold answer", and the abstention rate.
- **Systems:** closed-book LLM (no retrieval) → BM25 → dense → hybrid → hybrid + rerank.

## Results

> ⏳ **Pending a run on the Kaggle T4 (about 40 min).**

| Retriever | Recall@1 | Recall@4 | Recall@10 |
|---|---|---|---|
| BM25 | – | – | – |
| Dense (bge-small) | – | – | – |
| Hybrid (RRF) | – | – | – |
| Hybrid + rerank | – | – | – |

| System | Exact match | F1 | Contains answer | Abstained |
|---|---|---|---|---|
| Closed-book LLM | – | – | – | – |
| RAG, BM25 | – | – | – | – |
| RAG, hybrid + rerank | – | – | – | – |

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q tests          # chunking, BM25, dense, RRF, pipeline wiring, metrics
python evaluate.py --n 300
python app.py                      # ask about this repository
python app.py --folder ~/my_docs   # or about your own documents
```

## Origin and privacy

Rebuilt from my NLP assignment 6 (AIT). That chatbot answered questions about my own CV and social-media profiles, so none of those files or answers are included here. This version is general-purpose: any document folder, a public benchmark, and no personal data.
