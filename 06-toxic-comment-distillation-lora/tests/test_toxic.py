import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from transformers import BertConfig, BertForSequenceClassification

from toxic.losses import kd_loss
from toxic.metrics import best_threshold, report
from toxic.models import EVEN, ODD, add_lora, count_params, make_student


def tiny_teacher():
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=100, hidden_size=32, num_hidden_layers=12, num_attention_heads=2,
                     intermediate_size=64, num_labels=2)
    return BertForSequenceClassification(cfg).eval()


def test_student_takes_the_right_layers():
    t = tiny_teacher()
    s = make_student(t, ODD)
    assert len(s.bert.encoder.layer) == 6
    for si, ti in enumerate(ODD):
        assert torch.equal(s.bert.encoder.layer[si].attention.self.query.weight,
                           t.bert.encoder.layer[ti].attention.self.query.weight)
    assert s.bert.encoder.layer[0] is not t.bert.encoder.layer[0]          # a copy, not shared
    e = make_student(t, EVEN)
    assert torch.equal(e.bert.encoder.layer[0].output.dense.weight, t.bert.encoder.layer[1].output.dense.weight)
    x = torch.randint(0, 100, (2, 7))
    assert s(input_ids=x).logits.shape == (2, 2)


def test_lora_trains_only_adapters_and_classifier():
    m = add_lora(tiny_teacher())
    total, trainable = count_params(m)
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert all(("lora_" in n) or ("classifier" in n) for n in names)
    assert trainable < 0.2 * total


def test_kd_loss_reduces_to_ce_when_alpha_is_one():
    s, t = torch.randn(4, 2), torch.randn(4, 2)
    y = torch.tensor([0, 1, 1, 0])
    assert torch.allclose(kd_loss(s, t, y, alpha=1.0), torch.nn.functional.cross_entropy(s, y))
    assert kd_loss(t, t, y, alpha=0.0).abs().item() < 1e-6        # identical logits -> zero KL


def test_metrics_expose_majority_trap():
    labels = np.array([0] * 90 + [1] * 10)
    r = report(np.zeros(100), labels)                 # "always non-toxic"
    assert r["accuracy"] == 90 and r["toxic_f1"] == 0
    probs = np.concatenate([np.full(90, 0.2), np.full(10, 0.4)])
    assert 0.2 < best_threshold(probs, labels) <= 0.4
