"""AlexNet and GoogLeNet adapted to 32x32 CIFAR-10 images.

The ImageNet versions start with a large-stride stem (11x11/4 for AlexNet,
7x7/2 + max-pool for GoogLeNet) that would shrink a 32x32 image to almost
nothing. The CIFAR versions here keep each network's defining idea and
change only the stem and the pooling schedule:

* AlexNet: five conv layers + three FC layers, ReLU, dropout, and optional
  Local Response Normalisation (LRN) after conv1 and conv2, as in the 2012
  paper. ``norm="bn"`` swaps LRN for BatchNorm for the ablation.
* GoogLeNet: the nine Inception modules (3a ... 5b) of Szegedy et al. 2014 with
  the original channel widths, two auxiliary classifiers after 4a and 4d, and
  global average pooling before the classifier.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# AlexNet
# --------------------------------------------------------------------------- #
def _norm(kind: str, channels: int) -> nn.Module:
    if kind == "lrn":
        # Paper values: n=5, alpha=1e-4, beta=0.75, k=2.
        return nn.LocalResponseNorm(size=5, alpha=1e-4, beta=0.75, k=2.0)
    if kind == "bn":
        return nn.BatchNorm2d(channels)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"unknown norm {kind!r}")


class AlexNetCIFAR(nn.Module):
    def __init__(self, num_classes: int = 10, norm: str = "lrn", dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(inplace=True), _norm(norm, 64),
            nn.MaxPool2d(2),                                          # 16x16
            nn.Conv2d(64, 192, 3, padding=1), nn.ReLU(inplace=True), _norm(norm, 192),
            nn.MaxPool2d(2),                                          # 8x8
            nn.Conv2d(192, 384, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                          # 4x4
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(256 * 4 * 4, 1024), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(1024, 1024), nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.features(x), 1))


# --------------------------------------------------------------------------- #
# GoogLeNet
# --------------------------------------------------------------------------- #
class ConvBNReLU(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int, **kw):
        super().__init__(nn.Conv2d(cin, cout, k, bias=False, **kw),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Inception(nn.Module):
    """Four parallel branches concatenated on the channel axis."""

    def __init__(self, cin, c1, c3r, c3, c5r, c5, pool_proj):
        super().__init__()
        self.b1 = ConvBNReLU(cin, c1, 1)
        self.b2 = nn.Sequential(ConvBNReLU(cin, c3r, 1), ConvBNReLU(c3r, c3, 3, padding=1))
        # torchvision also uses 3x3 here instead of 5x5 (fewer parameters, same receptive field
        # when stacked); we keep the paper's 5x5.
        self.b3 = nn.Sequential(ConvBNReLU(cin, c5r, 1), ConvBNReLU(c5r, c5, 5, padding=2))
        self.b4 = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1), ConvBNReLU(cin, pool_proj, 1))
        self.out_channels = c1 + c3 + c5 + pool_proj

    def forward(self, x):
        return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], 1)


class AuxHead(nn.Module):
    """Auxiliary classifier (paper: avg-pool, 1x1 conv 128, FC 1024, dropout 0.7)."""

    def __init__(self, cin: int, num_classes: int):
        super().__init__()
        self.conv = ConvBNReLU(cin, 128, 1)
        self.fc1 = nn.Linear(128 * 2 * 2, 1024)
        self.fc2 = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.conv(F.adaptive_avg_pool2d(x, 2))
        x = F.dropout(F.relu(self.fc1(torch.flatten(x, 1)), inplace=True), 0.7, self.training)
        return self.fc2(x)


class GoogLeNetOutput(NamedTuple):
    logits: torch.Tensor
    aux1: torch.Tensor | None
    aux2: torch.Tensor | None


class GoogLeNetCIFAR(nn.Module):
    def __init__(self, num_classes: int = 10, aux_logits: bool = True, dropout: float = 0.4):
        super().__init__()
        self.aux_logits = aux_logits
        self.stem = ConvBNReLU(3, 192, 3, padding=1)                  # 32x32
        self.a3 = Inception(192, 64, 96, 128, 16, 32, 32)
        self.b3 = Inception(256, 128, 128, 192, 32, 96, 64)
        self.pool3 = nn.MaxPool2d(3, stride=2, padding=1)             # 16x16
        self.a4 = Inception(480, 192, 96, 208, 16, 48, 64)
        self.b4 = Inception(512, 160, 112, 224, 24, 64, 64)
        self.c4 = Inception(512, 128, 128, 256, 24, 64, 64)
        self.d4 = Inception(512, 112, 144, 288, 32, 64, 64)
        self.e4 = Inception(528, 256, 160, 320, 32, 128, 128)
        self.pool4 = nn.MaxPool2d(3, stride=2, padding=1)             # 8x8
        self.a5 = Inception(832, 256, 160, 320, 32, 128, 128)
        self.b5 = Inception(832, 384, 192, 384, 48, 128, 128)
        self.aux1 = AuxHead(512, num_classes) if aux_logits else None
        self.aux2 = AuxHead(528, num_classes) if aux_logits else None
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.pool3(self.b3(self.a3(self.stem(x))))
        x = self.a4(x)
        a1 = self.aux1(x) if (self.aux1 is not None and self.training) else None
        x = self.d4(self.c4(self.b4(x)))
        a2 = self.aux2(x) if (self.aux2 is not None and self.training) else None
        x = self.pool4(self.e4(x))
        x = self.b5(self.a5(x))
        x = self.fc(self.dropout(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)))
        if self.training and self.aux_logits:
            return GoogLeNetOutput(x, a1, a2)
        return x


MODELS = {
    "alexnet_lrn": lambda n: AlexNetCIFAR(n, norm="lrn"),
    "alexnet_bn": lambda n: AlexNetCIFAR(n, norm="bn"),
    "alexnet_none": lambda n: AlexNetCIFAR(n, norm="none"),
    "googlenet": lambda n: GoogLeNetCIFAR(n, aux_logits=True),
    "googlenet_noaux": lambda n: GoogLeNetCIFAR(n, aux_logits=False),
}


def build_model(name: str, num_classes: int = 10) -> nn.Module:
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name](num_classes)


def count_parameters(model: nn.Module, include_aux: bool = False) -> int:
    """Parameters used at inference (auxiliary heads are dropped after training)."""
    return sum(p.numel() for n, p in model.named_parameters()
               if include_aux or not n.startswith(("aux1.", "aux2.")))


def loss_with_aux(out, target, criterion, aux_weight: float = 0.3) -> torch.Tensor:
    """Paper: total = main + 0.3 * (aux1 + aux2) during training."""
    if isinstance(out, GoogLeNetOutput):
        loss = criterion(out.logits, target)
        for aux in (out.aux1, out.aux2):
            if aux is not None:
                loss = loss + aux_weight * criterion(aux, target)
        return loss
    return criterion(out, target)
