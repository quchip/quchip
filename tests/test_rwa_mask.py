"""Structural RWA mask kernel: band conventions, masking, traceability."""

from __future__ import annotations

import numpy as np

from quchip import RWA, Chip, Coupling, DuffingTransmon

import pytest


pytestmark = pytest.mark.unit


def operator_band_mask(
    first_dimension: int,
    second_dimension: int,
    keeps_band,
) -> np.ndarray:
    """Build a dense reference mask for the engine's band decomposition."""
    flat = np.arange(first_dimension * second_dimension)
    first_index = flat // second_dimension
    second_index = flat % second_dimension
    first_delta = first_index[None, :] - first_index[:, None]
    second_delta = second_index[None, :] - second_index[:, None]
    mask = np.zeros((first_dimension * second_dimension, first_dimension * second_dimension))
    for first_weight in range(-(first_dimension - 1), first_dimension):
        for second_weight in range(-(second_dimension - 1), second_dimension):
            if keeps_band(first_weight, second_weight):
                mask[(first_delta == first_weight) & (second_delta == second_weight)] = 1.0
    return mask


def _number_conserving(da: int, db: int) -> bool:
    return da + db == 0


def _lowering(d: int) -> np.ndarray:
    return np.diag(np.sqrt(np.arange(1, d)), k=1)


def _rwa_hamiltonian(interaction: np.ndarray | None, d: int = 3) -> np.ndarray:
    """Return the Hamiltonian under RWA() of two d-level transmons, with a coupling of matrix ``interaction``."""
    qa = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=d, label="qa")
    qb = DuffingTransmon(freq=6.0, anharmonicity=-0.22, levels=d, label="qb")
    def operator(_a, _b, backend):
        return backend.from_array(interaction, dims=[[d, d], [d, d]])

    couplings = [] if interaction is None else [Coupling(qa, qb, g=1.0, interaction=operator)]
    return np.asarray(Chip([qa, qb], couplings, frame="lab", approximation=RWA()).hamiltonian().matrix(t=0.0))


class TestApplyRwaMask:

    def test_band_sum_matches_mask_multiply_oracle(self):
        """The coupling that a chip keeps under RWA() equals the dense mask multiply on a many-band operator."""
        d = 3
        a = _lowering(d)
        n = np.diag(np.arange(float(d)))
        mixed = np.kron(a + a.T, a + a.T) + np.kron(n, n) + np.kron(a @ a + (a @ a).T, a + a.T)
        masked = _rwa_hamiltonian(mixed) - _rwa_hamiltonian(None)
        oracle = mixed * operator_band_mask(d, d, _number_conserving)
        np.testing.assert_allclose(masked, oracle, atol=1e-12)


class TestTraceability:
    def test_gradient_flows_through_mask(self):
        """The band mask is a concrete constant: gradients flow through kept elements, vanish through dropped ones."""
        import jax
        import jax.numpy as jnp

        mask = operator_band_mask(2, 2, _number_conserving)
        a = _lowering(2)
        full = jnp.asarray(np.kron(a + a.T, a + a.T))

        def kept_element(g):
            return jnp.real((g * full * mask)[1, 2])

        def dropped_element(g):
            return jnp.real((g * full * mask)[0, 3])

        assert np.isclose(jax.grad(kept_element)(0.05), 1.0)
        assert np.isclose(jax.grad(dropped_element)(0.05), 0.0)
