"""Reference implementation of anisotropic noise injection for DP-SGD."""

from .data import build_cifar_loaders
from .linear_regression import (
    TrainingResult,
    linear_regression_per_example_gradients,
    train_private_linear_regression,
)
from .mechanism import (
    AnisotropicGaussianMechanism,
    AnisotropicNoiseConfig,
    clip_per_example_gradients,
    noisy_average_gradient,
)
from .models import SmallCIFARCNN, SmallCIFARCNNGroupNorm, build_cifar_model
from .privacy import PrivacyConfig, PrivacyTracker
from .subspace import PublicSubspace, estimate_public_subspace
from .trainer import (
    DPClassifierConfig,
    DPTrainingArtifacts,
    evaluate_classifier,
    estimate_public_parameter_subspaces,
    pretrain_on_public_data,
    train_private_classifier,
)

__all__ = [
    "AnisotropicGaussianMechanism",
    "AnisotropicNoiseConfig",
    "DPClassifierConfig",
    "DPTrainingArtifacts",
    "PrivacyConfig",
    "PrivacyTracker",
    "PublicSubspace",
    "SmallCIFARCNN",
    "SmallCIFARCNNGroupNorm",
    "TrainingResult",
    "build_cifar_loaders",
    "build_cifar_model",
    "clip_per_example_gradients",
    "estimate_public_parameter_subspaces",
    "estimate_public_subspace",
    "evaluate_classifier",
    "linear_regression_per_example_gradients",
    "noisy_average_gradient",
    "pretrain_on_public_data",
    "train_private_classifier",
    "train_private_linear_regression",
]
