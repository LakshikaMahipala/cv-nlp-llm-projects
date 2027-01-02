import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from ensi.batching import collate, token_batches
from ensi.model import NMTConfig, TransformerNMT
from ensi.text import ZWJ, clean_corpus, normalize, sinhala_ratio
from ensi.tokenizer import BOS, EOS, PAD, train_spm


def test_normalize_keeps_zwj_but_drops_other_invisibles():
    word = "ශිෂ්" + ZWJ + "යයා"          # yansaya needs ZWJ
    assert ZWJ in normalize(word + "\u200b")
    assert "\u200b" not in normalize(word + "\u200b")


def test_filters():
    pairs = [("Hello there", "ආයුබෝවන්"), ("Hello there", "ආයුබෝවන්"),   # duplicate
             ("http://x.com", "ආයුබෝවන්"), ("Hello", "Hello"), ("Good night", "goodnight")]
    kept, st = clean_corpus(pairs)
    assert kept == [("Hello there", "ආයුබෝවන්")] and st["duplicate"] == 1 and st["filtered"] == 3
    assert 0.2 < sinhala_ratio("මම school") < 0.3


def test_spm_roundtrip_with_zwj(tmp_path):
    sents = ["මම ශිෂ්" + ZWJ + "යයෙක්", "this is a test", "ප්" + ZWJ + "රශ්නය"] * 30
    tok = train_spm(sents, str(tmp_path / "spm"), vocab_size=60)
    for s in set(sents):
        assert tok.decode(tok.encode_tgt(s)) == s
    src = tok.encode_src("this is a test", "si")
    assert src[0] == tok.tag_id["<2si>"] and src[-1] == EOS


def test_batches_cover_all_and_respect_budget():
    ex = [([1] * n, [2] * (n + 1)) for n in range(1, 40)]
    batches = token_batches(ex, max_tokens=60, shuffle=True)
    assert sorted(i for b in batches for i in b) == list(range(len(ex)))
    for b in batches:
        src, tin, tout = collate(ex, b)
        assert src.shape[0] * max(src.shape[1], tin.shape[1] + 1) <= 60 or len(b) == 1


def test_decoder_is_causal():
    torch.manual_seed(0)
    m = TransformerNMT(NMTConfig(vocab_size=30, d_model=32, nhead=2, enc_layers=1, dec_layers=1, ff=64)).eval()
    src = torch.tensor([[5, 6, 7, EOS]])
    t1 = torch.tensor([[BOS, 8, 9, 10]])
    t2 = torch.tensor([[BOS, 8, 9, 20]])            # differs only at the last position
    o1, o2 = m(src, t1), m(src, t2)
    assert torch.allclose(o1[:, :3], o2[:, :3], atol=1e-5)


def test_beam_search_learns_copy_task():
    """Train a tiny model to copy its input, then decode it with beam search.

    Exact numerics differ across PyTorch versions and CPUs, so the test asks for
    >= 90 % token accuracy and correct lengths instead of a perfect copy of every
    sequence (a 300-step run sometimes got one token wrong on the CI machines).
    """
    torch.manual_seed(0)
    cfg = NMTConfig(vocab_size=20, d_model=64, nhead=2, enc_layers=2, dec_layers=2, ff=128, dropout=0.0)
    m = TransformerNMT(cfg)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(600):
        x = torch.randint(4, 20, (32, 5))
        src = torch.cat([x, torch.full((32, 1), EOS)], 1)
        tgt = torch.cat([torch.full((32, 1), BOS), x, torch.full((32, 1), EOS)], 1)
        loss = torch.nn.functional.cross_entropy(m(src, tgt[:, :-1]).reshape(-1, 20), tgt[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    x = torch.randint(4, 20, (16, 5))
    src = torch.cat([x, torch.full((16, 1), EOS), torch.full((16, 1), PAD)], 1)   # trailing padding
    hyps = m.beam_search(src, beam=3)
    assert all(len(h) == 5 for h in hyps)                                         # stops at EOS
    correct = sum(a == b for h, ref in zip(hyps, x.tolist()) for a, b in zip(h, ref))
    assert correct / x.numel() >= 0.9, f"token accuracy {correct / x.numel():.2f}"
