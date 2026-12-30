# 01 · AlexNet vs GoogLeNet on CIFAR-10

Two landmark CNNs are rebuilt from their papers, adapted to 32×32 images, and compared fairly: same data split, same training recipe, one test-set evaluation at the end. Two ablations go with the comparison: Local Response Normalisation vs BatchNorm in AlexNet, and GoogLeNet with vs without its auxiliary classifiers.

| | |
|---|---|
| **Task** | 10-class image classification (CIFAR-10, 50k train / 10k test) |
| **Models** | AlexNet (Krizhevsky et al., 2012), GoogLeNet / Inception-v1 (Szegedy et al., 2014) |
| **Techniques** | LRN, Inception modules, auxiliary losses, OneCycle LR, mixed precision, label smoothing |
| **Stack** | PyTorch, torchvision |

## What is in this project

```
cnnarch/models.py   AlexNetCIFAR (LRN | BN | none), GoogLeNetCIFAR (9 Inception modules, 2 aux heads)
cnnarch/data.py     CIFAR-10 loaders, 45k/5k train/val split, standard augmentation
cnnarch/engine.py   training loop (AMP), evaluation + confusion matrix, latency
train.py            trains a list of models, saves history, best checkpoint, test metrics
plot_results.py     learning curves and confusion matrices
predict.py          classify your own image with a checkpoint
tests/              shape, auxiliary-loss, channel-count and training-step tests
notebooks/run_on_kaggle.ipynb
```

## Method

**Adapting to 32×32.** The ImageNet stems (an 11×11 stride-4 conv for AlexNet; a 7×7 stride-2 conv plus max-pool for GoogLeNet) would shrink a CIFAR image to a few pixels. Both stems are replaced with 3×3 convolutions, and the pooling schedule is shortened. Everything that defines each network is kept:

- **AlexNet:** 5 conv + 3 FC layers, ReLU, dropout 0.5, and LRN after conv1/conv2 with the paper's constants (n=5, α=1e-4, β=0.75, k=2).
- **GoogLeNet:** the nine Inception modules 3a–5b with the paper's channel widths, two auxiliary classifiers (after 4a and 4d), and global average pooling. The training loss is `L = L_main + 0.3·(L_aux1 + L_aux2)`. The auxiliary heads are dropped at inference, leaving 5.9M parameters.

**Fair protocol.** Every model uses:
- the same 45k/5k split, with the checkpoint chosen on the 5k validation images;
- random-crop and flip augmentation;
- SGD with Nesterov momentum and a OneCycle schedule (peak LR 0.1; 0.02 for the networks without BatchNorm, which diverge at 0.1);
- label smoothing 0.1 and 30 epochs.

The 10k test set is used once, at the end.

## Results

> ⏳ **Pending a run on the Kaggle T4 (about 75 min).** The notebook writes `results/comparison.csv`; this table is filled from it.

| Model | Params (inference) | Test acc. | Train time | Latency (bs 1) |
|---|---|---|---|---|
| AlexNet + LRN | 7.5M | – | – | – |
| AlexNet + BatchNorm | 7.5M | – | – | – |
| GoogLeNet (aux heads) | 5.9M | – | – | – |
| GoogLeNet (no aux) | 5.9M | – | – | – |

The questions the results answer:
1. Does LRN help once BatchNorm exists?
2. Do the auxiliary classifiers still help a network that already uses BatchNorm?
3. Is GoogLeNet more accurate per parameter than AlexNet?

## How to run

**On Kaggle:** import `notebooks/run_on_kaggle.ipynb`, choose GPU T4 and turn Internet ON, then Run All.

**Locally:**
```bash
pip install -r requirements.txt
python -m pytest -q tests                      # 9 unit tests, CPU, offline
python train.py --models googlenet alexnet_lrn --epochs 30
python plot_results.py
python predict.py my_photo.jpg --model googlenet --ckpt results/googlenet/best.pt
python train.py --models googlenet --epochs 1 --fake-data   # 1-minute offline smoke test
```

## Origin and what changed

Rebuilt from my RTML assignment 1 (AIT). That version resized CIFAR images to 112×112 to fit ImageNet-style networks, picked models using test accuracy, and ran in a single notebook. This version:
- adapts the architectures to the native 32×32 resolution;
- uses a proper validation split, with the test set touched once;
- adds the LRN-vs-BN and aux-vs-no-aux ablations;
- adds unit tests, a CLI and reproducible seeds.
