# 05 · BERT from scratch and Sentence-BERT for semantic similarity

This project writes BERT from scratch, pre-trains a small version with masked-language modelling, and turns encoders into **Sentence-BERT** sentence-embedding models trained on natural-language inference. Every encoder is scored on NLI accuracy and on STS-B semantic similarity. A Gradio app provides similarity checking and semantic search.

| | |
|---|---|
| **Pre-training** | our BERT-mini (4 layers, 256 hidden, ≈11M params) with MLM on WikiText-103 |
| **Sentence model** | Siamese SBERT with mean pooling and a softmax head on `[u, v, |u−v|]` (Reimers & Gurevych, 2019) |
| **Training data** | SNLI + MultiNLI (≈940k labelled pairs) |
| **Evaluation** | SNLI test accuracy / macro-F1; STS-B test Spearman ρ (cosine similarity vs human scores) |

## The key experiment

The same SBERT recipe is trained from three starting points:

| Init | What it shows |
|---|---|
| random weights | what NLI training alone can do |
| our BERT-mini (MLM on WikiText-103, ~1 h) | how much a small, cheap pre-training helps |
| `bert-base-uncased` (Google, 110M) | the value of large-scale pre-training |

This explains the coursework result. The original SBERT was trained on a BERT pre-trained for a few minutes on a tiny corpus and reached 32–35 % NLI accuracy, which is **chance level for three classes**. Pre-training quality, not the SBERT head, was the bottleneck.

## What is in this project

```
sbert/bert.py         BERT: embeddings (token+position+segment), post-LN encoder with SDPA,
                      tied MLM head, optional NSP head, 80/10/10 masking
sbert/model.py        mean pooling, SentenceEncoder (wraps ours or Hugging Face), SBERT classifier
sbert/evaluation.py   batched embedding, STS-B Spearman / Pearson
pretrain_bert.py      MLM pre-training with a time budget
train_sbert.py        NLI training → SNLI test + STS-B before/after
app.py                Gradio: similarity score and top-k semantic search
tests/                padding invariance, masking statistics, shapes
```

## Method notes

- **MLM masking:** 15 % of non-special tokens are selected. Of these, 80 % become `[MASK]`, 10 % a random token and 10 % stay unchanged, and the loss is computed only on the selected tokens. A test checks these proportions statistically.
- **Mean pooling** ignores padding. A test proves that padding a sentence does not change its embedding.
- **Why `[u, v, |u−v|]`:** the classifier sees both sentences and their element-wise distance. At inference the head is dropped and cosine(u, v) is used, so a corpus can be embedded once and searched quickly. A cross-encoder would have to re-read every pair.

## Results

> ⏳ **Pending a run on the Kaggle T4 (about 3.5 h).**

| Encoder init | SNLI test acc. | SNLI macro-F1 | STS-B ρ before NLI | STS-B ρ after NLI |
|---|---|---|---|---|
| Random | – | – | – | – |
| Our BERT-mini (MLM) | – | – | – | – |
| bert-base-uncased | – | – | – | – |

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q tests
python pretrain_bert.py --time-budget-min 60
python train_sbert.py --init hf:bert-base-uncased --tag bert_base
python train_sbert.py --init results/bert_mini/bert.pt --tag bert_mini_ours
python train_sbert.py --init random --tag random_init
python app.py --ckpt results/bert_base/encoder.pt
```

## Origin

Rebuilt from my NLP assignment 4 (AIT): BERT from scratch plus SBERT on SNLI/MNLI. Compared with that version, this one adds:
- the three-way initialisation study;
- STS-B evaluation;
- a tested package and a semantic-search app.
