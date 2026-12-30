# 04 · English ↔ Sinhala neural machine translation

This project builds a usable translator between English and Sinhala (සිංහල) in both directions, compares a model **built from scratch** with a **pre-trained multilingual model**, and serves the result in a Gradio app.

| | |
|---|---|
| **Data** | OPUS-100 en–si (about 979k sentence pairs, cleaned); FLORES+ devtest as a general-domain benchmark (optional) |
| **System A** | Transformer encoder–decoder trained from scratch (6+6 layers, d=512, joint 16k SentencePiece vocabulary, one model for both directions) |
| **System B** | NLLB-200 distilled 600M (Meta, 2022): zero-shot |
| **System C** | NLLB-200 + LoRA fine-tuned on cleaned OPUS-100 |
| **Metrics** | chrF++ (primary) and spBLEU (FLORES-200 tokenizer), via sacreBLEU |

## Why the original version did not work

The coursework "translator" had four separate problems:
1. **It translated words, not sentences.** It was trained on a word-to-word dictionary file (`En-Si-dict-FastText`) as if the entries were sentence pairs.
2. **No masks.** The decoder could see the answer during training (no causal mask) and attended to padding (no padding mask).
3. **No decoding.** At inference the *source* sentence was fed into the decoder and one argmax pass was taken, so there was no auto-regressive generation.
4. **Whitespace tokenisation with `min_freq=2`.** Most Sinhala words became `<unk>`.

## What this project does instead

**Data cleaning** (`ensi/text.py`):
- Unicode NFC normalisation.
- Removal of invisible characters **except ZERO WIDTH JOINER (U+200D)**. Sinhala needs ZWJ for yansaya (්‍ය), rakaransaya (්‍ර) and touching letters, and many generic clean-up scripts silently delete it.
- Script checks (the Sinhala side must be mostly U+0D80–U+0DFF), length and length-ratio filters, URL removal and de-duplication.
- The cleaning statistics are saved.

**Tokeniser:**
- A joint unigram SentencePiece model with `character_coverage=1.0`.
- SentencePiece's own normalisation is turned off, so ZWJ sequences survive; a unit test round-trips Sinhala with ZWJ.
- A target-language tag (`<2si>` / `<2en>`) is prepended to the source, so a single model translates both ways (Johnson et al., 2017).

**Transformer from scratch** (`ensi/model.py`):
- pre-LayerNorm with tied embeddings;
- causal and padding masks;
- label smoothing 0.1;
- inverse-square-root LR with warmup;
- token-budget length-bucketed batches;
- mixed precision and a training time budget;
- **batched beam search** with a length penalty.

**NLLB-200 + LoRA:**
- The 600M model with low-rank adapters (r=16) on the attention and FFN projections.
- It is trained on both directions of the cleaned corpus and fits a 16 GB T4.

**Evaluation:** each system is scored in both directions on the OPUS-100 test set (in-domain) and on FLORES+ devtest (Wikipedia-style general domain). Hypotheses are saved as TSV files for error analysis.

## Results

> ⏳ **Pending a run on the Kaggle T4 (about 6.5 h, run as a background commit).** `evaluate.py` writes `results/eval/scores.csv`.

| System | OPUS-100 en→si chrF++ | OPUS-100 si→en chrF++ | FLORES+ en→si chrF++ | FLORES+ si→en chrF++ |
|---|---|---|---|---|
| Transformer from scratch | – | – | – | – |
| NLLB-200 600M zero-shot | – | – | – | – |
| NLLB-200 600M + LoRA | – | – | – | – |

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q tests                  # includes a Sinhala ZWJ round-trip and a beam-search copy task
python train_scratch.py --smoke            # 10-second offline run on toy pairs
python train_scratch.py --time-budget-min 150
python finetune_nllb.py --time-budget-min 120
python evaluate.py --systems nllb nllb_lora scratch
python app.py --system nllb_lora           # web UI, both directions
```

## Licences

- OPUS-100 is distributed for research use.
- NLLB-200 weights are **CC-BY-NC-4.0**, so systems B and C are non-commercial.
- The from-scratch model (system A) has no such restriction beyond the data licence.

## Origin

Rebuilt from my NLP assignment 3 (AIT). The text-simplification half of that assignment is not carried over.
