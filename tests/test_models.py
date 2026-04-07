import torch
from torch import nn

from anisotropic_dp_sgd import SmallCIFARCNNGroupNorm, build_cifar_model


def test_build_cifar_model_small_cnn_gn_forward_shape() -> None:
    model = build_cifar_model("small_cnn_gn", num_classes=10)
    inputs = torch.randn(2, 3, 32, 32)

    outputs = model(inputs)

    assert outputs.shape == (2, 10)


def test_small_cnn_gn_uses_groupnorm_without_batchnorm() -> None:
    model = SmallCIFARCNNGroupNorm(num_classes=10)
    modules = list(model.modules())

    assert any(isinstance(module, nn.GroupNorm) for module in modules)
    assert not any(isinstance(module, nn.BatchNorm2d) for module in modules)
