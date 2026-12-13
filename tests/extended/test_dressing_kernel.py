"""Gradients of product references and gauge-fixed dressed eigenvectors."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from quchip.engine.dressing import BareProductReference, compute_overlaps, gauge_phases, label_eigensystem


class TestReferences:
    def test_local_product_reference_gradients_match_explicit_tensor_product(self) -> None:
        def objective(angle, factored):
            rotation = jnp.array([[jnp.cos(angle), -1j * jnp.sin(angle)],
                                  [-1j * jnp.sin(angle), jnp.cos(angle)]])
            vectors = jnp.eye(6, dtype=complex)
            product = jnp.kron(rotation, jnp.eye(3))
            overlaps = (compute_overlaps(BareProductReference((2, 3), local_vectors=(rotation, None)), vectors)
                        if factored else jnp.abs(product.conj().T @ vectors) ** 2)
            return jnp.sum(jnp.arange(36).reshape(6, 6) ** 2 * overlaps)

        actual = jax.jit(jax.value_and_grad(lambda angle: objective(angle, True)))(0.3)
        expected = jax.jit(jax.value_and_grad(lambda angle: objective(angle, False)))(0.3)
        assert abs(expected[1]) > 1.0
        assert jnp.allclose(jnp.asarray(actual), jnp.asarray(expected), atol=1e-10)


class TestGaugePhases:
    def test_gauge_fixed_eigenvector_derivative_matches_central_differences(self) -> None:
        """A gauge-fixed eigenvector of a complex Hamiltonian has the derivative of its central differences."""
        reference = BareProductReference(dims=(2,))
        hop = jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)

        def lower_state(phi):
            H = jnp.diag(jnp.array([0.0, 2.0], dtype=complex)) + jnp.exp(1j * phi) * hop + jnp.exp(-1j * phi) * hop.T
            _, evecs = jnp.linalg.eigh(H)
            labeling = label_eigensystem(evecs, reference)
            return (evecs * gauge_phases(evecs, labeling.indices))[:, labeling.indices[0]]

        phi, step = 0.3, 1e-6
        _, tangent = jax.jvp(lower_state, (phi,), (1.0,))
        central = (lower_state(phi + step) - lower_state(phi - step)) / (2 * step)
        np.testing.assert_allclose(tangent, central, atol=1e-8)
