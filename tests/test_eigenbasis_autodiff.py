"""Forward- and reverse-mode derivatives through the local eigensolver."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from quchip import Chip, Resonator  # noqa: E402
from quchip.chip.couplings import Capacitive  # noqa: E402
from quchip.devices.transmon.duffing import DuffingTransmon  # noqa: E402
from quchip.declarative.basis import _differentiable_eigenpairs, differentiable_eigenvector  # noqa: E402


def _dispersive_chip() -> Chip:
    pytest.importorskip("dynamiqs")
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    resonator = Resonator(freq=7.0, levels=4, label="r")
    return Chip(
        [qubit, resonator], couplings=[Capacitive(qubit, resonator, g=0.1)], frame="rotating", backend="dynamiqs"
    )


def _resonator_frame(chip: Chip, freq: float) -> float:
    rebound = chip.with_params({"q.freq": freq})
    return rebound.resolve().resolved_frame.frequencies["r"]


@pytest.mark.validation
def test_hessian_is_finite_away_from_degeneracies() -> None:
    """Second derivatives are finite and match a second difference at a nondegenerate operating point."""
    chip = _dispersive_chip()
    curvature = float(jax.jit(jax.hessian(lambda f: _resonator_frame(chip, f)))(5.0))
    step = 1e-3
    reference = (
        _resonator_frame(chip, 5.0 + step) - 2 * _resonator_frame(chip, 5.0) + _resonator_frame(chip, 5.0 - step)
    ) / step**2
    assert np.isfinite(curvature)
    assert curvature == pytest.approx(reference, rel=5e-2)


def test_eigenvector_tangent_is_orthogonal_to_the_eigenvector() -> None:
    """The parallel-transport gauge keeps v_i^dagger dv_i = 0 for every retained eigenvector."""
    rng = np.random.default_rng(0)
    base = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    matrix = jnp.asarray(base + base.conj().T)
    direction = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    direction = jnp.asarray(direction + direction.conj().T)
    (_, vectors, _), (_, dvectors, _) = jax.jvp(lambda m: _differentiable_eigenpairs(m, 3), (matrix,), (direction,))
    connection = jnp.diagonal(jnp.conj(vectors).T @ dvectors)
    np.testing.assert_allclose(np.asarray(connection), 0.0, atol=1e-10)


def test_selected_eigenvector_derivative_is_exact_beside_a_tie() -> None:
    """One column's derivative matches the analytic 2x2 result while two other levels are exactly tied."""

    def ground_weight(coupling):
        # Levels 2 and 3 stay exactly degenerate, where differentiating eigh itself gives NaN.
        matrix = jnp.diag(jnp.array([0.0, 1.0, 2.0, 2.0], dtype=complex)).at[0, 1].set(coupling).at[1, 0].set(coupling)
        values, vectors = jnp.linalg.eigh(matrix)
        vector = differentiable_eigenvector(matrix, values[0], values, vectors, vectors[:, 0])
        return jnp.abs(vector[0]) ** 2

    coupling = 0.1
    # The block [[0, g], [g, 1]] gives |<0|ground>|² = (1 + (1 + 4g²)^(-1/2)) / 2.
    exact = -2 * coupling / (1 + 4 * coupling**2) ** 1.5
    assert float(jax.grad(ground_weight)(coupling)) == pytest.approx(exact, rel=1e-12)


@pytest.mark.parametrize("origin", [-1e8, 1e8])
def test_eigenprojector_derivative_is_independent_of_energy_origin(origin: float) -> None:
    """An identity energy shift cannot suppress a nondegenerate physical response."""
    matrix = jnp.array([[0.0, 0.02], [0.02, 0.04]])
    direction = jnp.array([[0.0, 1.0], [1.0, 0.0]])

    def projector(m):
        _, vectors, _ = _differentiable_eigenpairs(m, 1)
        return vectors @ vectors.conj().T

    step = 1e-6
    finite_difference = (projector(matrix + step * direction) - projector(matrix - step * direction)) / (2 * step)
    shifted = matrix + origin * jnp.eye(2)
    _, tangent = jax.jvp(projector, (shifted,), (direction,))
    np.testing.assert_allclose(tangent, finite_difference, rtol=1e-6, atol=1e-6)


@pytest.mark.validation
def test_canonical_energy_vector_phase_and_derivative_agree():
    """The largest authored component is positive and its local phase derivative is correct."""
    from quchip.declarative.basis import resolve_local_basis

    def vectors(value):
        matrix = jnp.array([[0.0, value - 0.2j], [value + 0.2j, 1.0]])
        return resolve_local_basis(matrix).energy_vectors

    value = 0.3
    actual = vectors(value)
    pivots = actual[jnp.argmax(jnp.abs(actual), axis=0), jnp.arange(2)]
    np.testing.assert_allclose(pivots.imag, 0.0, atol=1e-12)
    assert np.all(np.asarray(pivots.real) > 0)
    step = 1e-5
    finite_difference = (vectors(value + step) - vectors(value - step)) / (2 * step)
    np.testing.assert_allclose(jax.jacfwd(vectors)(value), finite_difference, atol=1e-8)
    def loss(x):
        return jnp.real(vectors(x)[0, 1])
    reference = (loss(value + step) - loss(value - step)) / (2 * step)
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(value), reference, atol=1e-8)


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


@pytest.mark.parametrize("device", ["q", "c"])
def test_gradient_through_one_device_beside_a_constant_eigen_basis(device: str) -> None:
    """A traced device's eigen basis combines with a neighbour's constant eigen basis."""
    pytest.importorskip("dynamiqs")
    from quchip.devices.transmon.charge_basis import ChargeBasisTransmon

    qubit = ChargeBasisTransmon(E_C=0.2, E_J=15.0, num_basis=21, levels=3, basis="eigen", label="q")
    coupler = ChargeBasisTransmon(E_C=0.22, E_J=17.0, num_basis=21, levels=3, basis="eigen", label="c")
    chip = Chip([qubit, coupler], couplings=[Capacitive(qubit, coupler, g=0.05)], backend="dynamiqs")

    def qubit_freq(ej):
        return chip.with_params({f"{device}.E_J": ej}).freq("q")

    ej = float(chip.parameters[f"{device}.E_J"])
    reference = (qubit_freq(ej + 1e-4) - qubit_freq(ej - 1e-4)) / 2e-4
    assert abs(float(reference)) > 1e-4
    assert float(jax.jit(jax.grad(qubit_freq))(ej)) == pytest.approx(float(reference), rel=1e-6)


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
