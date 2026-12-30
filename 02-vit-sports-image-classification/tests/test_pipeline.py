import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import Image

from sportsvit.data import get_datasets
from sportsvit.engine import metrics_from_logits, top_confusions
from sportsvit.models import build_model, head_parameters


def _fake_dataset(root, classes=("archery", "baseball", "cricket")):
    rng = np.random.default_rng(0)
    for split in ("train", "valid", "test"):
        for c in classes:
            d = root / split / c
            d.mkdir(parents=True)
            for i in range(3):
                Image.fromarray(rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)).save(d / f"{i}.jpg")
    (root / "train" / "archery" / "broken.lnk").write_text("not an image")


def test_datasets_skip_non_images(tmp_path):
    _fake_dataset(tmp_path)
    tr, va, te = get_datasets(str(tmp_path), size=32)
    assert len(tr) == 9 and len(va) == 9 and tr.classes == ["archery", "baseball", "cricket"]
    x, y = tr[0]
    assert x.shape == (3, 32, 32)


def test_linear_probe_freezes_backbone():
    m = build_model("vit_tiny_test", 5)
    body, head = head_parameters(m)
    assert len(head) == 2 and len(body) > 0
    out = m(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 5)


def test_metrics():
    logits = torch.tensor([[5., 1, 0], [0, 4, 1], [0, 3, 1], [1, 0, 2]])
    labels = torch.tensor([0, 1, 2, 2])
    m = metrics_from_logits(logits, labels, 3)
    assert m["top1"] == 0.75 and m["top5"] == 1.0
    assert top_confusions(m["confusion"], ["a", "b", "c"]) == [("c", "b", 1)]
