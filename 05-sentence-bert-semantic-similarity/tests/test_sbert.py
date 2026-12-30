import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from sbert.bert import BertConfig, BertForPretraining, BertModel, mask_tokens
from sbert.model import SBERTClassifier, SentenceEncoder, mean_pool

C = BertConfig(vocab_size=50, hidden=32, layers=2, heads=2, intermediate=64, max_len=16)


def test_mean_pool_ignores_padding():
    h = torch.tensor([[[1., 1.], [3., 3.], [100., 100.]]])
    assert torch.allclose(mean_pool(h, torch.tensor([[1, 1, 0]])), torch.tensor([[2., 2.]]))


def test_padding_does_not_change_sentence_embedding():
    torch.manual_seed(0)
    enc = SentenceEncoder(BertModel(C).eval(), 32, is_hf=False)
    ids = torch.tensor([[5, 6, 7]])
    padded = torch.tensor([[5, 6, 7, 0, 0]])
    e1 = enc(ids, torch.ones_like(ids))
    e2 = enc(padded, padded.ne(0).long())
    assert torch.allclose(e1, e2, atol=1e-5)


def test_masking_statistics():
    torch.manual_seed(0)
    ids = torch.randint(5, 50, (64, 128))
    special = torch.zeros_like(ids, dtype=torch.bool); special[:, 0] = True
    inp, labels = mask_tokens(ids, 50, mask_id=4, special_mask=special)
    chosen = labels.ne(-100)
    assert not chosen[:, 0].any()
    frac = chosen.float().mean().item()
    assert 0.13 < frac < 0.17
    assert 0.75 < (inp[chosen] == 4).float().mean().item() < 0.85
    assert torch.equal(labels[chosen], ids[chosen])


def test_pretraining_loss_and_classifier_shapes():
    m = BertForPretraining(C)
    ids = torch.randint(5, 50, (2, 10))
    loss, logits = m(ids, mlm_labels=ids)
    assert logits.shape == (2, 10, 50) and loss.item() > 0
    clf = SBERTClassifier(SentenceEncoder(m.bert, 32, False))
    out = clf(ids, torch.ones_like(ids), ids, torch.ones_like(ids))
    assert out.shape == (2, 3)
