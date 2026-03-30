"""Reference implementation of anisotropic noise injection for DP-SGD."""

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
from .subspace import PublicSubspace, estimate_public_subspace

__all__ = [
    "AnisotropicGaussianMechanism",
    "AnisotropicNoiseConfig",
    "PublicSubspace",
    "TrainingResult",
    "clip_per_example_gradients",
    "estimate_public_subspace",
    "linear_regression_per_example_gradients",
    "noisy_average_gradient",
    "train_private_linear_regression",
]
