import numpy as np

from anisotropic_dp_sgd import estimate_public_subspace


def test_estimated_subspace_is_orthonormal() -> None:
    gradients = np.array(
        [
            [3.0, 0.0, 0.0],
            [2.0, 0.1, 0.0],
            [4.0, -0.1, 0.1],
            [5.0, 0.0, -0.1],
        ]
    )

    subspace = estimate_public_subspace(gradients, rank=1)
    gram = subspace.basis.T @ subspace.basis

    assert subspace.basis.shape == (3, 1)
    assert np.allclose(gram, np.eye(1), atol=1e-8)


def test_projection_and_orthogonal_projection_reconstruct_input() -> None:
    gradients = np.eye(4)
    subspace = estimate_public_subspace(gradients, rank=2, center=False)

    vector = np.array([1.0, -2.0, 0.5, 3.0])
    reconstructed = subspace.project(vector) + subspace.project_orthogonal(vector)

    assert np.allclose(reconstructed, vector)
