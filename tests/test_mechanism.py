import numpy as np

from anisotropic_dp_sgd import (
    AnisotropicGaussianMechanism,
    AnisotropicNoiseConfig,
    PublicSubspace,
    clip_per_example_gradients,
    noisy_average_gradient,
)


def make_mechanism(alpha: float) -> AnisotropicGaussianMechanism:
    subspace = PublicSubspace(
        basis=np.array(
            [
                [1.0],
                [0.0],
                [0.0],
            ]
        )
    )
    return AnisotropicGaussianMechanism(
        config=AnisotropicNoiseConfig(clip_norm=2.0, noise_multiplier=1.5, alpha=alpha),
        subspace=subspace,
        rng=np.random.default_rng(0),
    )


def test_covariance_matches_expected_signal_and_orthogonal_variances() -> None:
    mechanism = make_mechanism(alpha=3.0)
    covariance = mechanism.covariance_matrix(batch_size=4)
    base_variance = (1.5 * 2.0 / 4) ** 2

    expected = np.diag(
        [
            base_variance,
            base_variance * 4.0,
            base_variance * 4.0,
        ]
    )

    assert np.allclose(covariance, expected)
    assert mechanism.satisfies_privacy_floor(batch_size=4)


def test_empirical_noise_covariance_tracks_theoretical_covariance() -> None:
    mechanism = make_mechanism(alpha=2.0)
    samples = mechanism.sample_noise(batch_size=8, size=20000)
    empirical_covariance = np.cov(samples, rowvar=False)
    theoretical_covariance = mechanism.covariance_matrix(batch_size=8)

    assert np.allclose(empirical_covariance, theoretical_covariance, atol=0.02)


def test_clipping_respects_norm_bound() -> None:
    gradients = np.array(
        [
            [3.0, 4.0],
            [0.2, 0.1],
        ]
    )
    clipped = clip_per_example_gradients(gradients, clip_norm=2.5)
    norms = np.linalg.norm(clipped, axis=1)

    assert np.all(norms <= 2.5 + 1e-8)


def test_noisy_average_gradient_keeps_ambient_dimension() -> None:
    mechanism = make_mechanism(alpha=1.0)
    gradients = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
    )
    result = noisy_average_gradient(gradients, mechanism)

    assert result.shape == (3,)
