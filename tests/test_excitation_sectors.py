"""Total-excitation sectors stay exact in reductions and in band decomposition."""

import numpy as np
import pytest

from quchip.analysis.sw import exact_eigensystem
from quchip.declarative.excitation import excitation_sectors

pytestmark = pytest.mark.unit


def _conserving_hamiltonian(dims, seed=0):
    sectors = excitation_sectors(dims)
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(sectors.size,) * 2) + 1j * rng.normal(size=(sectors.size,) * 2)
    matrix = matrix + matrix.conj().T
    return np.where(sectors[:, None] == sectors[None, :], matrix, 0.0), sectors


def test_sector_eigensystem_matches_full_diagonalization_with_exact_zeros_between_sectors():
    """Sector-wise diagonalization reproduces the full spectrum with eigenvectors confined to one sector."""
    dims = (3, 3, 2)
    h, sectors = _conserving_hamiltonian(dims)
    values, vectors, _ = exact_eigensystem(h, dims, sectors)
    values, vectors = np.asarray(values), np.asarray(vectors)

    np.testing.assert_allclose(values, np.linalg.eigvalsh(h), atol=1e-12)
    np.testing.assert_allclose((vectors * values) @ vectors.conj().T, h, atol=1e-12)
    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(sectors.size), atol=1e-12)
    vector_sectors = sectors[np.argmax(np.abs(vectors), axis=0)]
    assert np.all(vectors[sectors[:, None] != vector_sectors[None, :]] == 0.0)
