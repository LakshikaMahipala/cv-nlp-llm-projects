import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from mae.model import MAE, MAEConfig, ViTClassifier, patchify, random_masking, unpatchify

CFG = MAEConfig(image_size=16, patch_size=4, dim=32, depth=2, heads=2, dec_dim=16, dec_depth=1, dec_heads=2)


def test_patchify_roundtrip():
    x = torch.randn(2, 3, 16, 16)
    p = patchify(x, 4)
    assert p.shape == (2, 16, 48)
    assert torch.equal(unpatchify(p, 4, 3), x)


def test_random_masking_counts_and_restore():
    torch.manual_seed(0)
    x = torch.arange(10.).view(1, 10, 1).repeat(3, 1, 1)
    kept, mask, ids_restore = random_masking(x, 0.7)
    assert kept.shape == (3, 3, 1)
    assert mask.sum(1).tolist() == [7, 7, 7]
    # every kept token must be one whose mask entry is 0
    for b in range(3):
        assert set(kept[b, :, 0].long().tolist()) == set((mask[b] == 0).nonzero().flatten().tolist())


def test_mae_forward_backward():
    m = MAE(CFG)
    loss, pred, mask = m(torch.randn(4, 3, 16, 16))
    assert pred.shape == (4, 16, 48) and mask.shape == (4, 16)
    loss.backward()
    assert m.mask_token.grad is not None and m.encoder.patch_embed.weight.grad is not None


def test_loss_only_on_masked_patches():
    torch.manual_seed(0)
    m = MAE(CFG)
    imgs = torch.randn(2, 3, 16, 16)
    pred = torch.randn(2, 16, 48)
    mask = torch.zeros(2, 16); mask[:, :4] = 1
    base = m.loss(imgs, pred, mask)
    pred2 = pred.clone(); pred2[:, 8:] += 100        # change only visible patches
    assert torch.allclose(base, m.loss(imgs, pred2, mask))


def test_encoder_transfer_to_classifier():
    mae = MAE(CFG)
    clf = ViTClassifier(CFG, 10)
    clf.load_mae_encoder(mae.state_dict())
    assert torch.equal(clf.encoder.patch_embed.weight, mae.encoder.patch_embed.weight)
    assert clf(torch.randn(2, 3, 16, 16)).shape == (2, 10)


def test_reconstruct_keeps_visible_pixels():
    m = MAE(CFG).eval()
    imgs = torch.randn(2, 3, 16, 16)
    torch.manual_seed(1)
    masked, rec = m.reconstruct(imgs)
    vis = masked != 0
    assert torch.allclose(rec[vis], imgs[vis], atol=1e-5)
