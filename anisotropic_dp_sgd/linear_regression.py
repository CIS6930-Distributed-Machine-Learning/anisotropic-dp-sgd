from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mechanism import (
    AnisotropicGaussianMechanism,
    AnisotropicNoiseConfig,
    noisy_average_gradient,
)
from .subspace import PublicSubspace, estimate_public_subspace

Array = np.ndarray


@dataclass
class TrainingResult:
    weights: Array
    losses: list[float]
    subspace: PublicSubspace
    mechanism: AnisotropicGaussianMechanism


def linear_regression_per_example_gradients(
    features: Array,
    targets: Array,
    weights: Array,
) -> Array:
    features = np.asarray(features, dtype=float)
    targets = np.asarray(targets, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if features.ndim != 2:
        raise ValueError("features must be 2D")
    if targets.ndim != 1:
        raise ValueError("targets must be 1D")
    if weights.ndim != 1:
        raise ValueError("weights must be 1D")
    if features.shape[0] != targets.shape[0]:
        raise ValueError("features and targets must have matching first dimension")
    if features.shape[1] != weights.shape[0]:
        raise ValueError("weights dimension must match the feature dimension")

    residuals = features @ weights - targets
    return residuals[:, None] * features


def mean_squared_error(features: Array, targets: Array, weights: Array) -> float:
    residuals = features @ weights - targets
    return float(np.mean(residuals**2))


def estimate_linear_regression_subspace(
    public_features: Array,
    public_targets: Array,
    rank: int,
) -> PublicSubspace:
    warm_start, *_ = np.linalg.lstsq(public_features, public_targets, rcond=None)
    public_gradients = linear_regression_per_example_gradients(
        public_features,
        public_targets,
        warm_start,
    )
    return estimate_public_subspace(public_gradients, rank=rank, center=True)


def train_private_linear_regression(
    train_features: Array,
    train_targets: Array,
    public_features: Array,
    public_targets: Array,
    *,
    rank: int,
    steps: int,
    batch_size: int,
    learning_rate: float,
    clip_norm: float,
    noise_multiplier: float,
    alpha: float,
    seed: int = 0,
) -> TrainingResult:
    train_features = np.asarray(train_features, dtype=float)
    train_targets = np.asarray(train_targets, dtype=float)
    public_features = np.asarray(public_features, dtype=float)
    public_targets = np.asarray(public_targets, dtype=float)

    if train_features.ndim != 2 or public_features.ndim != 2:
        raise ValueError("features must be 2D")
    if train_targets.ndim != 1 or public_targets.ndim != 1:
        raise ValueError("targets must be 1D")
    if train_features.shape[1] != public_features.shape[1]:
        raise ValueError("public and private features must share the same dimension")
    if batch_size <= 0 or batch_size > train_features.shape[0]:
        raise ValueError("batch_size must be in the range [1, num_private_examples]")
    if steps <= 0:
        raise ValueError("steps must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    rng = np.random.default_rng(seed)
    ambient_dim = train_features.shape[1]
    weights = np.zeros(ambient_dim, dtype=float)

    subspace = estimate_linear_regression_subspace(public_features, public_targets, rank=rank)
    mechanism = AnisotropicGaussianMechanism(
        config=AnisotropicNoiseConfig(
            clip_norm=clip_norm,
            noise_multiplier=noise_multiplier,
            alpha=alpha,
        ),
        subspace=subspace,
        rng=rng,
    )

    losses: list[float] = [mean_squared_error(train_features, train_targets, weights)]
    for _ in range(steps):
        batch_indices = rng.choice(train_features.shape[0], size=batch_size, replace=False)
        batch_features = train_features[batch_indices]
        batch_targets = train_targets[batch_indices]
        per_example_gradients = linear_regression_per_example_gradients(
            batch_features,
            batch_targets,
            weights,
        )
        private_gradient = noisy_average_gradient(per_example_gradients, mechanism)
        weights -= learning_rate * private_gradient
        losses.append(mean_squared_error(train_features, train_targets, weights))

    return TrainingResult(
        weights=weights,
        losses=losses,
        subspace=subspace,
        mechanism=mechanism,
    )
