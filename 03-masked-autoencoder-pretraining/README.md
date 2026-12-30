# 03 · Masked Autoencoders: self-supervised pre-training for Vision Transformers

This project implements MAE (He et al., 2021) from scratch, pre-trains a small ViT on CIFAR-10 and MNIST **without labels**, and then measures what the pre-training buys:
- linear-probe accuracy;
- fine-tuning accuracy against a ViT trained from scratch;
- a label-efficiency test with only 10 % of the labels;
- a mask-ratio sweep.

| | |
|---|---|
| **Idea** | hide 75 % of the image patches and train the network to repaint them |
| **Encoder** | ViT, 6 layers, width 192, 3 heads, 4×4 patches (about 2.7M params) |
| **Decoder** | 2 layers, width 128; discarded after pre-training |
| **Datasets** | CIFAR-10, MNIST |

## How MAE works

1. Split a 32×32 image into 64 patches of 4×4 pixels and embed each patch linearly, adding fixed 2-D sine-cosine position embeddings.
2. **Randomly drop 75 % of the patches.** The encoder sees only the 16 visible patches plus [CLS], which also makes pre-training about 4× cheaper.
3. A lightweight decoder gets the encoded visible tokens and one shared, learned **[MASK] token** for every missing position (put back in the original order), then predicts the pixels.
4. **Loss** = mean-squared error on the **masked patches only**. Each target patch is normalised by its own mean and standard deviation (`norm_pix_loss`), which forces the model to learn structure rather than average brightness.
5. Afterwards the decoder is thrown away. The encoder is reused with a linear head for classification, with mean-pooled patch tokens and a LayerNorm.

`mae/model.py` covers all of this with no external MAE library. The unit tests check:
- that patchify and unpatchify are exact inverses;
- the masking counts, and that visible patches are restored in the right order;
- that the loss ignores visible patches;
- that encoder weights transfer correctly into the classifier.

## Experiments

| Experiment | Question |
|---|---|
| Linear probe: MAE encoder vs random encoder | Do the self-supervised features separate the classes? |
| Fine-tune: MAE init vs scratch (100 % labels) | Does pre-training still help when every label is available? |
| Fine-tune with 10 % of labels | How much does pre-training help when labels are scarce? |
| Mask ratio 0.5 / 0.75 / 0.9 | How hard should the pretext task be? |
| MNIST pre-train → probe / fine-tune | A sanity check on an easy domain |

## Results

> ⏳ **Pending a run on the Kaggle T4 (about 3 h).** `summarize.py` writes `results/all_results.csv`, and reconstructions are saved as PNG files.

| CIFAR-10 setting | Linear probe | Fine-tune (100 % labels) | Fine-tune (10 % labels) |
|---|---|---|---|
| Random init (no pre-training) | – | – | – |
| MAE pre-trained (mask 0.75) | – | – | – |

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q tests
python pretrain.py --dataset cifar10 --epochs 200 --mask-ratio 0.75
python finetune.py --dataset cifar10 --mode linear   --ckpt results/pretrain/cifar10_p4_m75/mae.pt
python finetune.py --dataset cifar10 --mode finetune --ckpt results/pretrain/cifar10_p4_m75/mae.pt
python finetune.py --dataset cifar10 --mode finetune                  # scratch baseline
python summarize.py
```
On Kaggle, run `notebooks/run_on_kaggle.ipynb` with GPU T4 and Internet ON.

## Origin and what changed

Rebuilt from my RTML assignment 4 (AIT). That notebook reached 99.0 % on MNIST and 68.9 % on CIFAR-10. However, it had:
- no scratch baseline, so the value of pre-training was never measured;
- no linear probe, so feature quality was never measured;
- no fixed protocol, with the whole experiment living in one 860 KB notebook.

This version adds:
- a tested MAE package with the paper's loss details (normalised pixel targets, masked-only loss, sin-cos positions);
- warmup + cosine schedules and AdamW without decay on norms or tokens;
- baselines, a label-efficiency study and a mask-ratio sweep.
