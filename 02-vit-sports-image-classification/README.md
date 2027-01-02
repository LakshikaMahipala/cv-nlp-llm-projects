# 02 · Vision Transformer fine-tuning: 100-class sports classification

This project fine-tunes ViT-B/16 (Dosovitskiy et al., 2020) to recognise 100 sports from photos and compares it against two baselines:
- the same ViT with its backbone frozen (a linear probe);
- a ResNet-50 CNN.

A Gradio app serves the best model.

| | |
|---|---|
| **Dataset** | [100 Sports Image Classification](https://www.kaggle.com/datasets/gpiosenka/sports-classification): 13.5k train / 500 valid / 500 test, 224×224 |
| **Models** | ViT-B/16 (ImageNet-1k), ResNet-50 (ImageNet-1k V2) |
| **Techniques** | transfer learning, layer-wise learning rates, RandAugment, label smoothing, warmup + cosine, AMP, gradient clipping |
| **Metrics** | top-1, top-5, macro-F1, per-class recall, most-confused class pairs |

## What is in this project

```
sportsvit/data.py     ImageFolder loaders; skips the non-image file shipped in the dataset
sportsvit/models.py   vit_b16 | vit_b16_linear | resnet50 (+ a tiny ViT for tests)
sportsvit/engine.py   train loop, prediction, metrics (top-k, macro-F1, confusion pairs)
train.py              fine-tune → choose by validation → evaluate once on test
compare.py            comparison table + validation-accuracy plot
app.py                Gradio demo (upload an image → top-5 sports)
tests/                dataset filtering, linear-probe freezing, metric correctness
```

## Method

- **Why ViT works here.** ViT cuts the image into 16×16 patches, embeds each one as a token, and runs a standard Transformer over the 196 tokens plus a [CLS] token. ViT has fewer built-in image priors than a CNN. It therefore needs large-scale pre-training, and fine-tuning reuses that pre-training.
- **Two learning rates.**
  - The new 100-way head starts random, so it trains at 1e-3.
  - The pre-trained backbone moves gently, at 3e-5 for ViT and 1e-4 for ResNet, so the features it already learned are not destroyed.
  - Both use AdamW with weight decay 0.05, 5 % warmup and cosine decay.
- **Regularisation:** RandomResizedCrop, flips and RandAugment, label smoothing 0.1, and gradient clipping at 1.0.
- **Protocol:** the best epoch is chosen on `valid/`, and `test/` is evaluated once with that checkpoint.

## Results

> ⏳ **Pending a run on the Kaggle T4 (about 60 min).** `compare.py` prints this table.

| Model | Trainable params | Val top-1 | Test top-1 | Test top-5 | Test macro-F1 |
|---|---|---|---|---|---|
| ViT-B/16, full fine-tune | 85.9M | – | – | – | – |
| ViT-B/16, linear probe | 0.08M | – | – | – | – |
| ResNet-50, full fine-tune | 23.7M | – | – | – | – |

## How to run

**On Kaggle:** import the notebook, choose GPU T4 with Internet ON, then Run All. The dataset *gpiosenka/sports-classification* is used from Add Input if it is attached; otherwise the notebook downloads it with `kagglehub`.

**Locally:**
```bash
pip install -r requirements.txt
python -m pytest -q tests
python train.py --data path/to/sports-classification --model vit_b16 --epochs 6
python compare.py
python app.py --ckpt results/vit_b16/best.pt
```

## Origin and what changed

Rebuilt from my RTML assignment 3 (AIT). That version trained ViT-B/16 in several resumed sessions: a checkpoint at about 70 % accuracy was continued to 96.4 % **validation** accuracy. It never reported test accuracy, and it dropped a corrupt file by its hard-coded row number. This version:
- trains end-to-end in a single run;
- reports test-set top-1, top-5 and macro-F1, with error analysis;
- adds the linear-probe and CNN baselines;
- filters invalid files robustly;
- adds a Gradio app and tests.
