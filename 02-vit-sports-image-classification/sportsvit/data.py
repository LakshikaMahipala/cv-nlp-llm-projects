"""Data loading for the Kaggle "100 Sports Image Classification" dataset.

Expected layout (as downloaded from Kaggle, gpiosenka/sports-classification)::

    <root>/train/<class name>/*.jpg
    <root>/valid/<class name>/*.jpg
    <root>/test/<class name>/*.jpg

The dataset ships one non-image file in the training folder; filtering by
extension removes it (the original assignment dropped row 5621 of the CSV by
hand for the same reason).
"""
from __future__ import annotations

import os

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def is_image(path: str) -> bool:
    return path.lower().endswith(IMG_EXT)


def build_transforms(train: bool, size: int = 224) -> transforms.Compose:
    if train:
        ops = [transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
               transforms.RandomHorizontalFlip(),
               transforms.RandAugment(num_ops=2, magnitude=9)]
    else:
        ops = [transforms.Resize(int(size * 256 / 224)), transforms.CenterCrop(size)]
    return transforms.Compose(ops + [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def find_root(root: str) -> str:
    """Accept either the dataset folder or a parent that contains it."""
    for cand in (root, os.path.join(root, "sports-classification")):
        if os.path.isdir(os.path.join(cand, "train")):
            return cand
    raise FileNotFoundError(f"no train/ folder under {root}")


def get_datasets(root: str, size: int = 224):
    root = find_root(root)
    mk = lambda split, train: datasets.ImageFolder(os.path.join(root, split), build_transforms(train, size),
                                                   is_valid_file=is_image)
    tr, va, te = mk("train", True), mk("valid", False), mk("test", False)
    assert tr.classes == va.classes == te.classes, "class folders differ between splits"
    return tr, va, te


def get_loaders(root: str, batch_size: int = 64, workers: int = 4, size: int = 224):
    tr, va, te = get_datasets(root, size)
    kw = dict(batch_size=batch_size, num_workers=workers, pin_memory=torch.cuda.is_available())
    return (DataLoader(tr, shuffle=True, drop_last=True, **kw), DataLoader(va, **kw),
            DataLoader(te, **kw), tr.classes)
