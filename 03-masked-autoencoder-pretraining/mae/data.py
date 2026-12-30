"""CIFAR-10 / MNIST loaders (plus random fake data for offline tests)."""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

STATS = {"cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
         "mnist": ((0.1307,), (0.3081,)),
         "fake": ((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))}
SHAPE = {"cifar10": (3, 32), "mnist": (1, 28), "fake": (3, 32)}


def make_tf(name: str, train: bool, strong: bool = False):
    mean, std = STATS[name]
    size = SHAPE[name][1]
    ops = []
    if train and name != "mnist":
        ops = [transforms.RandomResizedCrop(size, scale=(0.35 if strong else 0.6, 1.0)),
               transforms.RandomHorizontalFlip()]
    elif train:
        ops = [transforms.RandomCrop(size, padding=2)]
    return transforms.Compose(ops + [transforms.ToTensor(), transforms.Normalize(mean, std)])


def get_split(name: str, root: str, train: bool, augment: bool):
    tf = make_tf(name, augment)
    if name == "cifar10":
        return datasets.CIFAR10(root, train=train, download=True, transform=tf)
    if name == "mnist":
        return datasets.MNIST(root, train=train, download=True, transform=tf)
    if name == "fake":
        return datasets.FakeData(128 if train else 32, (3, 32, 32), 10, tf)
    raise KeyError(name)


def label_subset(ds, fraction: float, seed: int = 0, num_classes: int = 10):
    """Class-balanced subset with `fraction` of the labels (for label-efficiency runs)."""
    if fraction >= 1.0:
        return ds
    targets = torch.as_tensor(getattr(ds, "targets", [ds[i][1] for i in range(len(ds))]))
    g = torch.Generator().manual_seed(seed)
    keep = []
    for c in range(num_classes):
        idx = (targets == c).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        keep += idx[: max(1, int(len(idx) * fraction))].tolist()
    return Subset(ds, sorted(keep))


def loader(ds, batch_size: int, train: bool, workers: int = 2):
    return DataLoader(ds, batch_size=batch_size, shuffle=train, drop_last=train and len(ds) > batch_size,
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0)
