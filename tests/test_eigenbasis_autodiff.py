"""Forward- and reverse-mode derivatives through the local eigensolver."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from quchip import Chip, Resonator  # noqa: E402
from quchip.declarative.basis import _differentiable_eigenpairs  # noqa: E402


@pytest.mark.e2e
def test_resolved_small_gap_keeps_its_analytic_eigenvector_derivative():
    """A resolved small gap retains its inverse-gap response in forward and reverse mode."""
    gap = 1e-10
    direction = jnp.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]])

    def expectation(coupling):
        matrix = jnp.diag(jnp.array([0., gap, 1.])) + coupling * direction
        _, vectors, _ = _differentiable_eigenpairs(matrix, 1)
        state = vectors[:, 0]
        return jnp.real(state.conj() @ direction @ state)

    # First-order perturbation theory gives d<X01>/dg = -2/gap at g=0.
    expected = -2.0 / gap
    assert float(jax.jacfwd(expectation)(0.0)) == pytest.approx(expected, rel=1e-12)
    assert float(jax.jit(jax.grad(expectation))(0.0)) == pytest.approx(expected, rel=1e-12)


@pytest.mark.validation
def test_exact_coupled_spectrum_retains_the_derivative_at_a_local_tie():
    """Both doublets of g X ⊗ I + (f I + k X) ⊗ n have known energies, even at g = 0."""
    from quchip import Exact
    from quchip.declarative import CouplingModel, DeviceModel, parameter

    class Doublet(DeviceModel):
        g: float = parameter(default=0.)

        def local_hamiltonian(self, op, p):
            return p.g * op.sigma_x

    class Bias(CouplingModel):
        k: float = parameter(default=0.125)

        def interaction(self, a, b, p):
            return p.k * a.sigma_x * b.n

    f, k, angle = .7, .125, np.pi / 2

    def invariants(g):
        a, b = Doublet(g=g, label="a"), Resonator(freq=f, levels=2, label="b")
        chip = Chip([a, b], [Bias(a, b, k=k, label="ab")], basis="eigen", frame="lab", approximation=Exact())
        h = jnp.asarray(chip.hamiltonian().matrix())
        return jnp.stack((jnp.trace(h @ h).real, jnp.trace(jax.scipy.linalg.expm(-1j * angle * h)).real))

    def slopes(g):
        return jax.jvp(invariants, (g,), (jnp.ones_like(g),))[1], jax.jacrev(invariants)(g)

    # The levels are ±g and f ± (g + k). The slopes at t = 1/4 ns are independent of their labels.
    g = np.array([0., 1e-5, .25])
    expected = np.stack((4 * (2 * g + k),
                         -2 * angle * (np.sin(angle * g) + np.cos(angle * f) * np.sin(angle * (g + k)))), axis=1)
    for derivative in jax.jit(jax.vmap(slopes))(g):
        np.testing.assert_allclose(derivative, expected, atol=2e-12, rtol=0)


@pytest.mark.validation
def test_projected_hamiltonian_uses_the_full_gap_scale_for_a_retained_pair():
    """Keep the Y tangent of both tied levels after dropping a separated third level."""
    from quchip.algebra.array import array_kernel
    from quchip.declarative import DeviceModel, parameter
    from quchip.engine.assembly import resolve_system

    class Ladder(DeviceModel):
        g: float = parameter(default=0.)
        gap: float = parameter(default=0.)
        origin: float = parameter(default=0.)

        def local_hamiltonian(self, op, p):
            high = .5 * (op.n @ (op.n - op.I))
            return p.origin * op.I + p.gap * op.n + (1 - 2 * p.gap) * high + p.g * op.sigma_y

    def pair(g, gap, origin):
        device = Ladder(g=g, gap=gap, origin=origin, levels=3, label="q")
        device.projection_levels = 2
        kernel = array_kernel()
        chip = Chip([device], frame="lab", basis="eigen")
        local, = resolve_system(chip, kernel).hamiltonians
        assert local.data.offsets == (-1, 0, 1)
        return kernel.to_array(local)

    def slopes(gap, origin):
        def matrix(g):
            return pair(g, gap, origin)
        value, tangent = jax.jvp(matrix, (0.,), (1.,))
        return value, tangent, jax.grad(lambda g: matrix(g)[1, 0].imag)(0.)

    # The full spectrum is origin + (0, gap, 1). Only gaps above 3 eps give a nonzero connection.
    eps = np.finfo(float).eps
    gaps = np.array([0., eps, 3 * eps, 4 * eps, 0., np.spacing(1e6)])
    origins = np.array([0., 0., 0., 0., 1e6, 1e6])
    values, tangents, reverse = jax.jit(jax.vmap(slopes))(gaps, origins)
    y = np.array([[0., -1j], [1j, 0.]])
    np.testing.assert_array_equal(values[:, 0, 0], origins)
    np.testing.assert_array_equal(values[:, 1, 1], origins + gaps)
    np.testing.assert_array_equal(values[:, 0, 1], 0.)
    np.testing.assert_array_equal(values[:, 1, 0], 0.)
    kept = np.array([1., 1., 1., 0., 1., 0.])
    np.testing.assert_allclose(tangents, kept[:, None, None] * y, atol=1e-14, rtol=0)
    np.testing.assert_allclose(reverse, kept, atol=1e-14, rtol=0)
