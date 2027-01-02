"""Draw learning curves and the GoogLeNet confusion matrix from results/."""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cnnarch.data import CLASSES

p = argparse.ArgumentParser()
p.add_argument("--results", default="results")
a = p.parse_args()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for hist in sorted(glob.glob(os.path.join(a.results, "*", "history.csv"))):
    name = os.path.basename(os.path.dirname(hist))
    h = pd.read_csv(hist)
    axes[0].plot(h.epoch, h.train_loss, label=name)
    axes[1].plot(h.epoch, h.val_acc * 100, label=name)
axes[0].set(xlabel="epoch", ylabel="train loss", title="Training loss")
axes[1].set(xlabel="epoch", ylabel="val accuracy (%)", title="Validation accuracy")
for ax in axes:
    ax.grid(alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(a.results, "learning_curves.png"), dpi=130)

for name in ("googlenet", "alexnet_lrn"):
    f = os.path.join(a.results, name, "confusion_matrix.csv")
    if not os.path.exists(f):
        continue
    cm = np.loadtxt(f, delimiter=",")
    cm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right"); ax.set_yticks(range(10), CLASSES)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > .5 else "black")
    ax.set(xlabel="predicted", ylabel="true", title=f"{name} – test confusion matrix")
    fig.colorbar(im); fig.tight_layout()
    fig.savefig(os.path.join(a.results, f"confusion_{name}.png"), dpi=130)


cmp_file = os.path.join(a.results, "comparison.csv")
if os.path.exists(cmp_file):
    c = pd.read_csv(cmp_file)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, col, scale, title in zip(axes, ["test_acc", "train_minutes", "latency_ms_bs1"], [100, 1, 1],
                                     ["Test accuracy (%)", "Training time (min, 30 epochs)", "Latency, batch 1 (ms)"]):
        bars = ax.bar(c.model, c[col] * scale, color=["#85B7EB", "#378ADD", "#5DCAA5", "#1D9E75"])
        ax.bar_label(bars, fmt="%.1f", fontsize=9)
        ax.set_title(title); ax.tick_params(axis="x", rotation=20)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(70, 100)
    fig.tight_layout(); fig.savefig(os.path.join(a.results, "comparison.png"), dpi=130)
print("plots written to", a.results)
