import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch
import torch.nn as nn

from cnnarch.models import GoogLeNetOutput, build_model, loss_with_aux, MODELS


@pytest.mark.parametrize("name", sorted(MODELS))
def test_output_shape_eval(name):
    m = build_model(name).eval()
    assert m(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_googlenet_aux_only_in_training():
    m = build_model("googlenet").train()
    out = m(torch.randn(2, 3, 32, 32))
    assert isinstance(out, GoogLeNetOutput) and out.aux1.shape == (2, 10) and out.aux2.shape == (2, 10)
    y = torch.tensor([1, 2])
    crit = nn.CrossEntropyLoss()
    total = loss_with_aux(out, y, crit, 0.3)
    expect = crit(out.logits, y) + 0.3 * (crit(out.aux1, y) + crit(out.aux2, y))
    assert torch.allclose(total, expect)


def test_inception_channel_counts():
    m = build_model("googlenet")
    assert [m.a3.out_channels, m.b3.out_channels, m.a4.out_channels, m.e4.out_channels,
            m.b5.out_channels] == [256, 480, 512, 832, 1024]


def test_alexnet_norm_variants_differ():
    lrn, bn = build_model("alexnet_lrn"), build_model("alexnet_bn")
    assert any(isinstance(x, nn.LocalResponseNorm) for x in lrn.modules())
    assert any(isinstance(x, nn.BatchNorm2d) for x in bn.modules())


def test_one_training_step_reduces_loss():
    torch.manual_seed(0)
    m = build_model("alexnet_bn").train()
    x, y = torch.randn(16, 3, 32, 32), torch.randint(0, 10, (16,))
    opt = torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9)
    crit = nn.CrossEntropyLoss()
    losses = []
    for _ in range(15):
        opt.zero_grad(); loss = crit(m(x), y); loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0]
