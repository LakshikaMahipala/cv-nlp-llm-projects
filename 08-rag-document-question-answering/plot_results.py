"""Plot results/retrieval.csv and results/answers.csv as results/rag_results.png."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
r = pd.read_csv(os.path.join(res, "retrieval.csv"))
a = pd.read_csv(os.path.join(res, "answers.csv"))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
w = 0.26
for i, k in enumerate(["recall@1", "recall@4", "recall@10"]):
    ax1.bar([p + (i - 1) * w for p in range(len(r))], r[k], w, label=k)
ax1.set_xticks(range(len(r)), r.retriever)
ax1.set(ylabel="% of questions", title="Retrieval: answer recall@k", ylim=(0, 100))
for i, k in enumerate(["exact_match", "f1", "contains_answer"]):
    ax2.bar([p + (i - 1) * w for p in range(len(a))], a[k], w, label=k.replace("_", " "))
ax2.set_xticks(range(len(a)), a.system, rotation=15)
ax2.set(ylabel="%", title="Answers (Qwen2.5-1.5B-Instruct)", ylim=(0, 100))
for ax in (ax1, ax2):
    ax.legend(frameon=False); ax.grid(axis="y", alpha=.3); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(res, "rag_results.png"), dpi=130)
print("saved", os.path.join(res, "rag_results.png"))
