from __future__ import annotations

import torch
from torch import nn
from torchvision.models import resnet18, resnet34


class SmallCIFARCNN(nn.Module):
    """A compact CNN for smoke tests and lightweight DP runs."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        activations = self.features(inputs)
        return self.classifier(torch.flatten(activations, 1))


def _group_norm(num_channels: int) -> nn.GroupNorm:
    num_groups = min(32, num_channels)
    while num_channels % num_groups != 0:
        num_groups -= 1
    return nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)


def build_cifar_model(model_name: str, num_classes: int) -> nn.Module:
    """Build a CIFAR-friendly model with normalization compatible with DP training."""

    model_name = model_name.lower()
    if model_name == "small_cnn":
        return SmallCIFARCNN(num_classes=num_classes)

    if model_name not in {"resnet18", "resnet34"}:
        raise ValueError(f"unsupported model '{model_name}'")

    constructor = resnet18 if model_name == "resnet18" else resnet34
    model = constructor(
        weights=None,
        num_classes=num_classes,
        norm_layer=_group_norm,
    )

    # CIFAR images are 32x32, so use a smaller stem than ImageNet's default.
    model.conv1 = nn.Conv2d(
        3,
        64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False,
    )
    model.maxpool = nn.Identity()
    return model
