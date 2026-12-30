"""Backbones compared in this project.

* ``vit_b16``        – ViT-B/16 (ImageNet-1k, torchvision ``IMAGENET1K_V1``), full fine-tune
* ``vit_b16_linear`` – same backbone frozen, only the new head trained (linear probe)
* ``resnet50``       – ResNet-50 (``IMAGENET1K_V2``), full fine-tune; CNN baseline
* ``vit_tiny_test``  – a 2-layer ViT used only by the unit tests (no download)
"""
from __future__ import annotations

import torch.nn as nn
from torchvision import models
from torchvision.models.vision_transformer import VisionTransformer


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if name in ("vit_b16", "vit_b16_linear"):
        m = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        m.heads = nn.Sequential(nn.Linear(m.hidden_dim, num_classes))
        if name == "vit_b16_linear":
            for n, p in m.named_parameters():
                p.requires_grad = n.startswith("heads.")
        return m
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if name == "vit_tiny_test":
        return VisionTransformer(image_size=32, patch_size=8, num_layers=2, num_heads=2,
                                 hidden_dim=32, mlp_dim=64, num_classes=num_classes)
    raise KeyError(name)


def head_parameters(model: nn.Module):
    """Split parameters into (backbone, head) so the new head can use a larger LR."""
    head, body = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (head if n.startswith(("heads.", "fc.")) else body).append(p)
    return body, head
