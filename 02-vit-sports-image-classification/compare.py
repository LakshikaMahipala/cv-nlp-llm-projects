"""Collect results/*/summary.json into one table and a learning-curve plot."""
import glob, json, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

res = sys.argv[1] if len(sys.argv) > 1 else "results"
rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(res, "*", "summary.json")))]
df = pd.DataFrame(rows)[["model", "trainable_params_m", "epochs", "best_val_top1", "test_top1",
                         "test_top5", "test_macro_f1", "train_minutes"]]
df.to_csv(os.path.join(res, "comparison.csv"), index=False)
print(df.to_markdown(index=False, floatfmt=".4f"))
fig, ax = plt.subplots(figsize=(6, 4))
for r in rows:
    h = pd.read_csv(os.path.join(res, r["model"], "history.csv"))
    ax.plot(h.epoch, h.val_top1 * 100, marker="o", label=r["model"])
ax.set(xlabel="epoch", ylabel="validation top-1 (%)", title="Sports-100 validation accuracy")
ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(res, "val_accuracy.png"), dpi=130)
