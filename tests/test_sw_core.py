"""Schrieffer-Wolff kernels reproduce closed-form second-order results."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quchip import Capacitive, Chip, Resonator
from quchip.analysis.sw import bare_hamiltonian, h_effective_second_order, mode_blocks, sylvester_generator


def _two_qubit_exchange(omega_a: float, omega_b: float, g: float) -> jnp.ndarray:
    """H for two two-level systems with an RWA exchange, C-order product basis (na, nb)."""
    h = jnp.diag(jnp.array([0.0, omega_b, omega_a, omega_a + omega_b], dtype=complex))
    h = h.at[1, 2].set(g).at[2, 1].set(g)  # |01><10| + h.c.
    return h


def test_coupled_degenerate_cross_block_fails_under_jit_and_vmap():
    """Tracing cannot turn singular reduction into a plausible finite answer."""
    mask, _ = mode_blocks((2, 2), ["a", "b"], "b")

    def reduced_frequency(freq):
        h = _two_qubit_exchange(freq, 5.0, 0.02)
        s, _ = sylvester_generator(h, mask)
        return h_effective_second_order(h, s, mask)[1, 1].real

    for calculate, argument in (
        (jax.jit(reduced_frequency), 5.0),
        (jax.jit(jax.vmap(reduced_frequency)), jnp.array([4.8, 5.0])),
    ):
        with pytest.raises(Exception, match="degenerate.*coupl"):
            jax.block_until_ready(calculate(argument))


@pytest.mark.parametrize("basis", ["native", "eigen"])
def test_effective_hamiltonian_is_the_dense_projection_in_the_energy_basis(basis):
    """``P (H + ½[S, V]) P`` of a chip whose native solver basis is not its energy basis, and of one whose is."""
    from quchip import Exact
    from quchip.declarative import DeviceModel, Scalar, parameter

    class TiltedMode(DeviceModel):
        freq: Scalar = parameter(default=5.)

        def local_hamiltonian(self, op, p):
            return p.freq * op.n + .3 * op.sigma_x + .2 * op.sigma_y

    q, r = TiltedMode(levels=3, label="q"), Resonator(freq=7., levels=4, label="r")
    chip = Chip([q, r], [Capacitive(q, r, g=.05)], basis=basis, approximation=Exact())
    h, labels, dims = bare_hamiltonian(chip)
    h = np.asarray(h)
    authored = np.asarray(chip.resolve(frame="lab").hamiltonian().matrix())
    np.testing.assert_allclose(np.linalg.eigvalsh(h), np.linalg.eigvalsh(authored), atol=1e-12)
    # The tilted mode's local block is diagonal: its levels are the energy basis.
    q_block = h[::dims[1], ::dims[1]]
    np.testing.assert_allclose(q_block - np.diag(np.diag(q_block)), 0.0, atol=1e-12)

    p_mask, _ = mode_blocks(dims, labels, "r")
    s, _ = sylvester_generator(h, p_mask)
    s, v, p = np.asarray(s), h - np.diag(np.diag(h)), np.flatnonzero(p_mask)
    expected = (h + 0.5 * (s @ v - v @ s))[np.ix_(p, p)]
    np.testing.assert_allclose(np.asarray(h_effective_second_order(h, s, p_mask)), expected, atol=1e-14)
