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

Kaggle Tesla T4, 1–2 January 2027, 30 epochs per model. All four models share the same 45k/5k split and recipe, and each is scored once on the 10k test set using its best-validation checkpoint. Each model's per-epoch history and summary are in `results/<model>/`, and the table is also in [`results/comparison.csv`](results/comparison.csv). The confusion matrices were not included in this upload; `plot_results.py` draws them when the CSV files are present.

| Model | Params (inference) | Best val acc. | **Test acc.** | Train time | Latency (bs 1, T4) |
|---|---|---|---|---|---|
| AlexNet + LRN | 7.51M | 83.8 % | **84.2 %** | 6.4 min | 1.18 ms |
| AlexNet + BatchNorm | 7.51M | 90.6 % | **90.3 %** | 5.8 min | 1.05 ms |
| GoogLeNet (aux heads) | 5.87M | 94.8 % | **93.9 %** | 44.7 min | 6.32 ms |
| GoogLeNet (no aux) | 5.87M | 94.7 % | **94.0 %** | 42.3 min | 6.85 ms |

![Comparison](results/comparison.png)

![Learning curves](results/learning_curves.png)

### What the numbers show

1. **BatchNorm beats LRN by 6 points (84.2 → 90.3 %) at the same size and speed.** The learning curves show why. The LRN network sits at chance level (10 %) for the first two epochs. It also has to use a 5× smaller learning rate (0.02 instead of 0.1), because it diverges at 0.1. BatchNorm normalises each layer's activations, so the network trains stably at a large learning rate from the first epoch. This is the same reason LRN disappeared from CNN designs after 2015.
2. **The auxiliary classifiers no longer help: 93.9 % with them, 94.0 % without.** The 0.1-point difference is within run-to-run noise. In 2014 the auxiliary heads were added to push gradient into the lower layers of a deep network. With BatchNorm, gradients already flow well, so the extra heads only add training cost (about 6 % more time). The GoogLeNet *training loss* looks higher in the curve only because it includes the weighted auxiliary losses.
3. **GoogLeNet is more accurate with fewer parameters, but it is slower.** Against AlexNet-BN it gains 3.7 points with 22 % fewer parameters. It is also 6× slower per image and 7.5× slower to train. Inception modules save parameters through 1×1 bottleneck convolutions, but at 32×32 they keep many high-resolution feature maps, so the compute stays high. Parameter count is not speed: for an edge device, AlexNet-BN (90 %, 1 ms) can be the better choice.
4. **The gap between training and test accuracy grows with model capacity.** AlexNet-LRN has 87.6 % train vs 84.2 % test, AlexNet-BN 98.2 % vs 90.3 %, and GoogLeNet 99.9 % vs 94.0 % (training accuracy is measured on augmented images). The stronger models nearly memorise the training set, so more augmentation or regularisation, such as mixup, CutMix or longer schedules, is where their next gains would come from.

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
