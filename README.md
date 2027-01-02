# Computer Vision · NLP · LLM Projects

Eight deep-learning projects, ordered as a learning path: classic CNNs → Vision Transformers → self-supervised learning → machine translation → sentence embeddings → model compression → LLM alignment → retrieval-augmented generation.

Every project is a small, tested Python package with command-line scripts, a Kaggle notebook that reproduces its results on a free T4 GPU, and (where it makes sense) a Gradio app.

[![tests](https://github.com/LakshikaMahipala/cv-nlp-llm-projects/actions/workflows/tests.yml/badge.svg)](https://github.com/LakshikaMahipala/cv-nlp-llm-projects/actions/workflows/tests.yml)

## Projects

| # | Project | What it demonstrates | Data | App |
|---|---|---|---|---|
| 01 | [AlexNet vs GoogLeNet on CIFAR-10](01-cnn-architectures-cifar10) | CNN architectures from the papers, LRN vs BatchNorm and auxiliary-loss ablations, fair evaluation protocol. **Result:** GoogLeNet 94.0 % test; BatchNorm beats LRN by 6 points | CIFAR-10 | CLI |
| 02 | [ViT sports image classification](02-vit-sports-image-classification) | Transfer learning with ViT-B/16 vs ResNet-50, linear probe vs full fine-tune, error analysis. **Result:** 98.4–98.8 % test accuracy; the linear probe alone reaches 96.8 % | 100 Sports | ✅ |
| 03 | [Masked autoencoder pre-training](03-masked-autoencoder-pretraining) | MAE from scratch, self-supervised vs supervised, label efficiency, mask-ratio sweep | CIFAR-10, MNIST | – |
| 04 | [English ↔ Sinhala translation](04-english-sinhala-translation) | Transformer NMT from scratch (beam search, SentencePiece) vs NLLB-200 + LoRA; Sinhala-safe text processing | OPUS-100, FLORES+ | ✅ |
| 05 | [Sentence-BERT semantic similarity](05-sentence-bert-semantic-similarity) | BERT from scratch + MLM pre-training, Siamese SBERT on NLI, STS-B evaluation, semantic search | WikiText-103, SNLI, MNLI, STS-B | ✅ |
| 06 | [Toxic comments: distillation vs LoRA](06-toxic-comment-distillation-lora) | Knowledge distillation into 6-layer students, LoRA, imbalance-aware metrics | wiki_toxic | ✅ |
| 07 | [LLM alignment with DPO](07-llm-preference-alignment-dpo) | DPO + LoRA on Qwen2.5-0.5B-Instruct, judged by an independent reward model | Anthropic HH-RLHF | ✅ |
| 08 | [RAG document question answering](08-rag-document-question-answering) | BM25 / dense / hybrid retrieval, cross-encoder rerank, grounded answers with citations. **Result:** retrieval + rerank lifts a 1.5B model from 12 % to 43 % correct answers | rag-mini-wikipedia | ✅ |

## Repository layout

```
<project>/
├── README.md                 problem, method, results, how to run
├── <package>/                model, data and training code (importable, unit-tested)
├── train*.py / evaluate.py   command-line entry points
├── app.py                    Gradio demo (where relevant)
├── tests/                    fast CPU tests, no downloads (also run in CI)
├── notebooks/run_on_kaggle.ipynb
├── results/                  metrics, tables and plots from the Kaggle runs
└── requirements.txt
```

## Reproducing results

1. Open a project's `notebooks/run_on_kaggle.ipynb` on Kaggle (**File → Import Notebook**).
2. Choose **GPU T4 x1** and turn **Internet ON**; project 02 also needs a Kaggle dataset, as its README explains.
3. Run all cells. The notebook clones this repository, installs pinned dependencies, runs the unit tests and the experiments, and packages `results/` as a zip.

The notebooks are generated from one template: `python tools/make_notebooks.py`.

**Tested with:** Python 3.11–3.13, PyTorch 2.6+, transformers 5.27.1, peft 0.22.0, trl 1.21.0, datasets 5.2.0.

## Principles used throughout

- **Honest evaluation.** Model selection uses validation data only, and the test set is touched once. Baselines are reported (majority class, from-scratch, closed-book). Metrics are chosen to suit the data, such as toxic-class F1 under class imbalance and chrF++ for Sinhala.
- **Reproducibility.** Fixed seeds, pinned library versions, saved configurations, and every number in a README traceable to a file in `results/`.
- **Readable implementations.** The core methods are written out (BERT, the MAE, the Transformer NMT, beam search, BM25, RRF, KD loss). Libraries are used where re-implementing them would add nothing (Hugging Face models, TRL, PEFT).

## Background

These projects began as coursework in my master's studies at the Asian Institute of Technology (AIT), in the Recent Trends in Machine Learning (RTML) and NLP courses. Each one has since been rebuilt: bugs fixed, baselines and proper metrics added, and code restructured into tested packages. Each README ends with an *Origin* section describing what changed.

## License

[MIT](LICENSE) for the code. Datasets and pre-trained models keep their own licences (for example, NLLB-200 is CC-BY-NC-4.0), as noted in each project.
