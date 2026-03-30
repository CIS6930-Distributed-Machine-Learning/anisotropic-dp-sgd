from __future__ import annotations

import numpy as np

from anisotropic_dp_sgd import train_private_linear_regression


def make_dataset(num_examples: int, feature_dim: int, *, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(num_examples, feature_dim))

    signal = np.zeros(feature_dim)
    signal[:3] = np.array([3.0, -2.0, 1.0])
    noise = 0.3 * rng.normal(size=num_examples)
    targets = features @ signal + noise
    return features, targets


def run_experiment(alpha: float) -> float:
    train_features, train_targets = make_dataset(512, 16, seed=7)
    public_features, public_targets = make_dataset(512, 16, seed=99)

    result = train_private_linear_regression(
        train_features,
        train_targets,
        public_features,
        public_targets,
        rank=3,
        steps=200,
        batch_size=64,
        learning_rate=0.05,
        clip_norm=2.0,
        noise_multiplier=1.0,
        alpha=alpha,
        seed=1234,
    )

    print(f"alpha={alpha:.1f}")
    print(f"final training loss: {result.losses[-1]:.4f}")
    print(
        "minimum directional variance:",
        f"{result.mechanism.minimum_directional_variance(batch_size=64):.6f}",
    )
    print(
        "privacy floor respected:",
        result.mechanism.satisfies_privacy_floor(batch_size=64),
    )
    return result.losses[-1]


if __name__ == "__main__":
    isotropic_loss = run_experiment(alpha=0.0)
    print()
    anisotropic_loss = run_experiment(alpha=4.0)
    print()
    print("anisotropic improvement:", f"{isotropic_loss - anisotropic_loss:.4f}")
