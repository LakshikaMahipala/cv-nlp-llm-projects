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

Kaggle T4, 1 January 2027: 3,048 passages and 300 questions (the yes/no questions are removed), with k = 4 passages given to the LLM. The environment is recorded in [`results/environment.txt`](results/environment.txt), and the plot is made by `plot_results.py`.

![RAG results](results/rag_results.png)

**Retrieval.** Answer recall@k is the share of questions whose gold answer appears in the top-k chunks ([`results/retrieval.csv`](results/retrieval.csv)):

| Retriever | Recall@1 | Recall@4 | Recall@10 |
|---|---|---|---|
| BM25 | 51.3 | 63.7 | 68.3 |
| Dense (bge-small) | 49.0 | 63.3 | 69.0 |
| Hybrid (RRF) | 55.3 | 66.3 | 72.0 |
| **Hybrid + rerank** | **63.0** | **72.3** | **73.0** |

**Answers** from Qwen2.5-1.5B-Instruct ([`results/answers.csv`](results/answers.csv)):

| System | Exact match | F1 | Contains answer | Abstained |
|---|---|---|---|---|
| Closed-book LLM (no retrieval) | 2.0 | 13.9 | 12.0 | 0.0 |
| RAG, BM25 | 18.7 | 39.3 | 37.3 | 4.3 |
| RAG, dense | 19.7 | 38.8 | 37.0 | 4.7 |
| RAG, hybrid | 20.3 | 40.3 | 38.0 | 3.3 |
| **RAG, hybrid + rerank** | **23.0** | **44.4** | **43.0** | **0.7** |

### What the numbers show

- **Retrieval is what makes a small model useful.** On its own, the 1.5B model gets 12 % of the answers right (by "contains answer"). With retrieval it gets 37–43 %, **3.6× more**. The questions ask about specific Wikipedia facts that a small model has not memorised.
- **BM25 and dense retrieval are nearly tied, but they succeed on different questions.** Fusing them with RRF beats both (recall@1 55.3 vs 51.3 and 49.0). That is the main argument for hybrid search.
- **The cross-encoder reranker gives the largest single gain.** It raises recall@1 by 7.7 points. Recall@10 hardly moves (72 → 73), which shows the reranker is mostly **re-ordering** the candidates the hybrid stage already found, putting the right passage first. That ordering is what the LLM needs: answer F1 rises from 40.3 to 44.4.
- **Better context means fewer refusals.** The abstention rate falls from 4.3 % with BM25 to 0.7 % with reranking, because the model less often receives passages that lack the answer.
- **Retrieval is not the only bottleneck.** With reranking, the answer sits in the top 4 passages for 72.3 % of questions, yet it is produced only 43 % of the time. The remaining gap comes from the 1.5B reader model (and from the strict string matching of the metrics). A larger reader model is the next lever.

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q tests          # chunking, BM25, dense, RRF, pipeline wiring, metrics
python evaluate.py --n 300
python plot_results.py              # redraw results/rag_results.png
python app.py                      # ask about this repository
python app.py --folder ~/my_docs   # or about your own documents
```

## Origin and privacy

Rebuilt from my NLP assignment 6 (AIT). That chatbot answered questions about my own CV and social-media profiles, so none of those files or answers are included here. This version is general-purpose: any document folder, a public benchmark, and no personal data.
