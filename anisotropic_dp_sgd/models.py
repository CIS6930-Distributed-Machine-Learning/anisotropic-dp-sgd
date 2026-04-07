from __future__ import annotations

from collections import OrderedDict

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


class SmallCIFARCNNGroupNorm(nn.Module):
    """A compact CNN with GroupNorm for more DP-stable optimization."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            OrderedDict(
                [
                    ("conv1", nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False)),
                    ("gn1", _group_norm(32)),
                    ("relu1", nn.ReLU(inplace=True)),
                    ("conv2", nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)),
                    ("gn2", _group_norm(64)),
                    ("relu2", nn.ReLU(inplace=True)),
                    ("pool", nn.MaxPool2d(kernel_size=2)),
                    ("conv3", nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)),
                    ("gn3", _group_norm(128)),
                    ("relu3", nn.ReLU(inplace=True)),
                    ("avgpool", nn.AdaptiveAvgPool2d((1, 1))),
                ]
            )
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


def _replace_batchnorm_with_groupnorm(module: nn.Module) -> None:
    """Recursively replace all BatchNorm layers with GroupNorm in-place."""
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            setattr(module, name, _group_norm(child.num_features))
        else:
            _replace_batchnorm_with_groupnorm(child)


def build_cifar_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = False,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Build a CIFAR-friendly model with normalization compatible with DP training.

    When pretrained=True, loads ImageNet weights for resnet18/resnet34, replaces
    BatchNorm with GroupNorm (required for per-sample gradients), swaps the
    classifier head for num_classes outputs, and adapts the stem for 32x32 inputs.

    When freeze_backbone=True, all parameters except the final fc layer are frozen.
    Only the fc layer (d = in_features * num_classes) then participates in DP
    training, and its gradient has rank <= num_classes by construction — ideal for
    the anisotropic directional-clipping mechanism.
    """

    model_name = model_name.lower()
    if model_name == "small_cnn":
        return SmallCIFARCNN(num_classes=num_classes)
    if model_name == "small_cnn_gn":
        return SmallCIFARCNNGroupNorm(num_classes=num_classes)

    if model_name not in {"resnet18", "resnet34"}:
        raise ValueError(f"unsupported model '{model_name}'")

    constructor = resnet18 if model_name == "resnet18" else resnet34

    if pretrained:
        weights = "IMAGENET1K_V1"
        model = constructor(weights=weights)
        # Swap classifier for target number of classes.
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        # BatchNorm is incompatible with per-sample gradients; replace with GroupNorm.
        # Conv weights are preserved; only the BN scale/bias are re-initialised.
        _replace_batchnorm_with_groupnorm(model)
    else:
        model = constructor(
            weights=None,
            num_classes=num_classes,
            norm_layer=_group_norm,
        )

    # CIFAR images are 32x32, so use a smaller stem than ImageNet's default.
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()

    if freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = False

    return model
