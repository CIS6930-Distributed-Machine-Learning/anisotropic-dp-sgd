from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms


@dataclass
class CIFARLoaders:
    train_loader: DataLoader
    test_loader: DataLoader
    public_loader: DataLoader | None
    public_subspace_loader: DataLoader | None
    private_train_size: int
    public_size: int
    num_classes: int

def _compute_channel_stats(
    dataset_cls: type,
    data_root: str | Path,
    download: bool,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute per-channel mean and std from the training set."""
    ds = dataset_cls(root=str(data_root), train=True, transform=transforms.ToTensor(), download=download)
    loader = DataLoader(ds, batch_size=512, num_workers=0, shuffle=False)
    pixel_sum = torch.zeros(3)
    pixel_sq_sum = torch.zeros(3)
    count = 0
    for images, _ in loader:
        b = images.size(0)
        images = images.view(b, 3, -1)
        pixel_sum += images.sum(dim=(0, 2))
        pixel_sq_sum += images.pow(2).sum(dim=(0, 2))
        count += b * images.size(2)
    mean = pixel_sum / count
    std = ((pixel_sq_sum / count) - mean.pow(2)).sqrt()
    return tuple(mean.tolist()), tuple(std.tolist())
 
 
def build_cifar_loaders(
    dataset_name: str,
    *,
    data_root: str | Path,
    batch_size: int,
    public_subspace_batch_size: int | None = None,
    eval_batch_size: int | None = None,
    public_fraction: float = 0.0,
    num_workers: int = 0,
    download: bool = False,
    seed: int = 0,
) -> CIFARLoaders:
    """Create CIFAR train/test loaders and an optional public split."""

    dataset_name = dataset_name.lower()
    if dataset_name not in {"cifar10", "cifar100"}:
        raise ValueError("dataset_name must be either 'cifar10' or 'cifar100'")
    if not (0.0 <= public_fraction < 1.0):
        raise ValueError("public_fraction must be in the interval [0, 1)")

    dataset_cls = datasets.CIFAR10 if dataset_name == "cifar10" else datasets.CIFAR100
    num_classes = 10 if dataset_name == "cifar10" else 100
    eval_batch_size = eval_batch_size or batch_size
    public_subspace_batch_size = public_subspace_batch_size or batch_size
    generator = torch.Generator().manual_seed(seed)

    channel_mean, channel_std = _compute_channel_stats(dataset_cls, data_root, download)


    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(channel_mean, channel_std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(channel_mean, channel_std),
        ]
    )

    train_dataset = dataset_cls(
        root=str(data_root),
        train=True,
        transform=train_transform,
        download=download,
    )
    public_eval_dataset = dataset_cls(
        root=str(data_root),
        train=True,
        transform=eval_transform,
        download=download,
    )
    test_dataset = dataset_cls(
        root=str(data_root),
        train=False,
        transform=eval_transform,
        download=download,
    )

    public_size = int(len(train_dataset) * public_fraction)
    private_train_size = len(train_dataset) - public_size
    if public_size > 0:
        private_dataset, public_dataset = random_split(
            train_dataset,
            [private_train_size, public_size],
            generator=generator,
        )
        public_subspace_dataset = Subset(public_eval_dataset, public_dataset.indices)
    else:
        private_dataset = train_dataset
        public_dataset = None
        public_subspace_dataset = None

    train_loader = DataLoader(
        private_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    public_loader = None
    public_subspace_loader = None
    if public_dataset is not None:
        public_subspace_generator = torch.Generator().manual_seed(seed + 1)
        public_loader = DataLoader(
            public_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )
        public_subspace_loader = DataLoader(
            public_subspace_dataset,
            batch_size=public_subspace_batch_size,
            shuffle=True,
            generator=public_subspace_generator,
            num_workers=num_workers,
        )

    return CIFARLoaders(
        train_loader=train_loader,
        test_loader=test_loader,
        public_loader=public_loader,
        public_subspace_loader=public_subspace_loader,
        private_train_size=private_train_size,
        public_size=public_size,
        num_classes=num_classes,
    )
