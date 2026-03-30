from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class PublicSubspace:
    """Orthonormal basis for the publicly estimated signal subspace."""

    basis: Array

    def __post_init__(self) -> None:
        basis = np.asarray(self.basis, dtype=float)
        if basis.ndim != 2:
            raise ValueError("basis must be a 2D array of shape (ambient_dim, rank)")

        ambient_dim, rank = basis.shape
        if rank > ambient_dim:
            raise ValueError("rank cannot exceed the ambient dimension")

        if rank == 0:
            return

        gram = basis.T @ basis
        if not np.allclose(gram, np.eye(rank), atol=1e-8):
            raise ValueError("basis columns must be orthonormal")

    @property
    def ambient_dim(self) -> int:
        return self.basis.shape[0]

    @property
    def rank(self) -> int:
        return self.basis.shape[1]

    def project(self, vector: Array) -> Array:
        vector = np.asarray(vector, dtype=float)
        if vector.shape[-1] != self.ambient_dim:
            raise ValueError("last dimension of vector must match the subspace ambient dimension")

        if self.rank == 0:
            return np.zeros_like(vector)

        return (vector @ self.basis) @ self.basis.T

    def project_orthogonal(self, vector: Array) -> Array:
        vector = np.asarray(vector, dtype=float)
        return vector - self.project(vector)

    def projection_matrix(self) -> Array:
        if self.rank == 0:
            return np.zeros((self.ambient_dim, self.ambient_dim), dtype=float)
        return self.basis @ self.basis.T


def estimate_public_subspace(gradients: Array, rank: int, *, center: bool = True) -> PublicSubspace:
    """Estimate a public gradient subspace using the top right singular vectors."""

    gradients = np.asarray(gradients, dtype=float)
    if gradients.ndim != 2:
        raise ValueError("gradients must be a 2D array of shape (num_examples, ambient_dim)")
    if rank < 0:
        raise ValueError("rank must be non-negative")
    if rank > min(gradients.shape):
        raise ValueError("rank cannot exceed min(num_examples, ambient_dim)")

    matrix = gradients.copy()
    if center:
        matrix -= matrix.mean(axis=0, keepdims=True)

    ambient_dim = gradients.shape[1]
    if rank == 0:
        return PublicSubspace(np.zeros((ambient_dim, 0), dtype=float))

    _, _, vh = np.linalg.svd(matrix, full_matrices=False)
    basis, _ = np.linalg.qr(vh[:rank].T)
    return PublicSubspace(basis=basis[:, :rank])
