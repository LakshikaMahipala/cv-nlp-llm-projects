from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_recall_fscore_support


def best_threshold(probs: np.ndarray, labels: np.ndarray) -> float:
    """Threshold on P(toxic) that maximises toxic-class F1 (chosen on validation only)."""
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(labels, probs >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def report(probs: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (probs >= threshold).astype(int)
    p, r, f, _ = precision_recall_fscore_support(labels, pred, average="binary", zero_division=0)
    return {"threshold": threshold, "accuracy": accuracy_score(labels, pred) * 100,
            "toxic_precision": p * 100, "toxic_recall": r * 100, "toxic_f1": f * 100,
            "macro_f1": f1_score(labels, pred, average="macro") * 100,
            "pr_auc": average_precision_score(labels, probs) * 100,
            "majority_baseline_acc": max(labels.mean(), 1 - labels.mean()) * 100}
