"""CIFAR-10 loaders with the standard augmentation (random crop + flip)."""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")


def transforms_for(train: bool) -> transforms.Compose:
    ops = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] if train else []
    return transforms.Compose(ops + [transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)])


def get_loaders(root: str, batch_size: int = 128, workers: int = 2, val_size: int = 5000,
                seed: int = 0, limit: int | None = None, fake: bool = False):
    """Return train / val / test loaders.

    The 50k training set is split 45k/5k so model selection never touches
    the official 10k test set; the test set is used once, at the end.
    """
    if fake:  # random images; lets the pipeline be tested offline
        mk = lambda n, t: datasets.FakeData(n, (3, 32, 32), 10, transforms_for(t))
        kw = dict(batch_size=batch_size, num_workers=0)
        return (DataLoader(mk(256, True), shuffle=True, drop_last=True, **kw),
                DataLoader(mk(64, False), **kw), DataLoader(mk(64, False), **kw))
    train_full = datasets.CIFAR10(root, train=True, download=True, transform=transforms_for(True))
    val_full = datasets.CIFAR10(root, train=True, download=True, transform=transforms_for(False))
    test = datasets.CIFAR10(root, train=False, download=True, transform=transforms_for(False))
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(train_full), generator=g).tolist()
    tr_idx, va_idx = perm[val_size:], perm[:val_size]
    if limit:
        tr_idx, va_idx = tr_idx[:limit], va_idx[: max(limit // 10, 1)]
        test = Subset(test, range(max(limit // 10, 1)))
    kw = dict(batch_size=batch_size, num_workers=workers, pin_memory=torch.cuda.is_available())
    return (DataLoader(Subset(train_full, tr_idx), shuffle=True, drop_last=True, **kw),
            DataLoader(Subset(val_full, va_idx), shuffle=False, **kw),
            DataLoader(test, shuffle=False, **kw))
