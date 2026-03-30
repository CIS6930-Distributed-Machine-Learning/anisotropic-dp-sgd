from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .subspace import PublicSubspace

Array = np.ndarray


@dataclass(frozen=True)
class AnisotropicNoiseConfig:
    """Hyperparameters for anisotropic noise injection."""

    clip_norm: float
    noise_multiplier: float
    alpha: float = 0.0

    def __post_init__(self) -> None:
        if self.clip_norm <= 0:
            raise ValueError("clip_norm must be positive")
        if self.noise_multiplier <= 0:
            raise ValueError("noise_multiplier must be positive")
        if self.alpha < 0:
            raise ValueError("alpha must be non-negative")


@dataclass
class AnisotropicGaussianMechanism:
    """
    Samples Gaussian noise with covariance:

        sigma^2 * (C / B)^2 * [I + alpha * (I - U U^T)]

    This matches the proposal's stated interpretation:
    signal variance = sigma^2 * (C / B)^2
    orthogonal variance = sigma^2 * (C / B)^2 * (1 + alpha)
    """

    config: AnisotropicNoiseConfig
    subspace: PublicSubspace
    rng: np.random.Generator | None = None

    def __post_init__(self) -> None:
        if self.subspace.ambient_dim <= 0:
            raise ValueError("subspace ambient dimension must be positive")
        if self.rng is None:
            self.rng = np.random.default_rng()

    @property
    def ambient_dim(self) -> int:
        return self.subspace.ambient_dim

    def base_std(self, batch_size: int) -> float:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        return self.config.noise_multiplier * self.config.clip_norm / batch_size

    def covariance_matrix(self, batch_size: int) -> Array:
        base_variance = self.base_std(batch_size) ** 2
        identity = np.eye(self.ambient_dim, dtype=float)
        orthogonal_projection = identity - self.subspace.projection_matrix()
        return base_variance * (identity + self.config.alpha * orthogonal_projection)

    def minimum_directional_variance(self, batch_size: int) -> float:
        eigenvalues = np.linalg.eigvalsh(self.covariance_matrix(batch_size))
        return float(np.min(eigenvalues))

    def baseline_variance(self, batch_size: int) -> float:
        return self.base_std(batch_size) ** 2

    def satisfies_privacy_floor(self, batch_size: int, *, atol: float = 1e-10) -> bool:
        baseline = self.baseline_variance(batch_size)
        return self.minimum_directional_variance(batch_size) >= baseline - atol

    def sample_noise(self, batch_size: int, *, size: int | None = None) -> Array:
        shape = (self.ambient_dim,) if size is None else (size, self.ambient_dim)
        base_std = self.base_std(batch_size)
        base_noise = self.rng.normal(loc=0.0, scale=base_std, size=shape)

        if self.config.alpha == 0:
            return base_noise

        extra_noise = self.rng.normal(
            loc=0.0,
            scale=base_std * np.sqrt(self.config.alpha),
            size=shape,
        )
        return base_noise + self.subspace.project_orthogonal(extra_noise)


def clip_per_example_gradients(per_example_gradients: Array, clip_norm: float) -> Array:
    per_example_gradients = np.asarray(per_example_gradients, dtype=float)
    if per_example_gradients.ndim != 2:
        raise ValueError("per_example_gradients must be a 2D array")
    if clip_norm <= 0:
        raise ValueError("clip_norm must be positive")

    norms = np.linalg.norm(per_example_gradients, axis=1, keepdims=True)
    safe_norms = np.maximum(norms, 1e-12)
    scales = np.minimum(1.0, clip_norm / safe_norms)
    return per_example_gradients * scales


def noisy_average_gradient(
    per_example_gradients: Array,
    mechanism: AnisotropicGaussianMechanism,
) -> Array:
    clipped = clip_per_example_gradients(per_example_gradients, mechanism.config.clip_norm)
    batch_size = clipped.shape[0]
    average_gradient = clipped.mean(axis=0)
    noise = mechanism.sample_noise(batch_size)
    return average_gradient + noise
