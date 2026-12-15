"""Hamiltonian and state derivatives, sparse operators and shared observables in dynamiqs."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

from quchip import Chip

pytestmark = pytest.mark.optional_backend


@pytest.fixture
def dynamiqs_backend():
    """A fresh DynamiqsBackend instance, skipping when dynamiqs is unavailable."""
    pytest.importorskip("dynamiqs")
    from quchip.backend.dynamiqs import DynamiqsBackend

    return DynamiqsBackend()


class TestDynamiqsNormTraceability:
    """The kernel norm of an input state is differentiable on a dynamiqs chip."""

    def test_superposition_zero_traced_amplitude_returns_zero_state_not_nan(self, dynamiqs_backend) -> None:
        """A traced amplitude of exactly zero returns the unnormalized zero state under jit, never NaN."""
        from quchip.devices.transmon.duffing import DuffingTransmon

        q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
        chip = Chip(devices=[q], backend=dynamiqs_backend)

        @jax.jit
        def zero_amplitude_state(amp):
            psi = chip.superposition((amp, {"q": 0}))
            return psi.to_array()

        value = zero_amplitude_state(jnp.asarray(0.0))
        assert not bool(jnp.any(jnp.isnan(value))), f"expected the zero state, got {value!r}"
        npt.assert_allclose(np.asarray(value), np.zeros_like(np.asarray(value)), atol=0.0)


@pytest.mark.parametrize(
    ("offsets", "batched"),
    [
        pytest.param((), True, marks=pytest.mark.unit),
        pytest.param((0,), False, marks=pytest.mark.unit),
        pytest.param((-1, 0, 2), False, marks=pytest.mark.e2e),
        pytest.param((5,), True, marks=pytest.mark.unit),
        pytest.param((-5,), False, marks=pytest.mark.unit),
    ],
)
def test_sparse_operator_payloads_preserve_values_and_gradients(dynamiqs_backend, offsets, batched) -> None:
    """Empty, diagonal, banded and padded sparse operators keep dynamiqs' structure, dimensions and payloads."""
    import dynamiqs as dq
    import jax.tree_util as jtu

    from quchip.backend.dynamiqs import _dia_qarray

    dims = (2, 3)
    n = 6
    diags = np.zeros((len(offsets), n), dtype=complex)
    expected = np.zeros((n, n), dtype=complex)
    for row, offset in enumerate(offsets):
        values = np.arange(1, n - abs(offset) + 1) * (row + 1j)
        diags[row, max(offset, 0):n + min(offset, 0)] = values
        expected += np.diag(values, offset)
    if batched:
        diags = np.stack([diags, 2 * diags])
        expected = np.stack([expected, 2 * expected])

    def matrix(scale, dims=dims):
        operator = _dia_qarray(dims, offsets, scale * jnp.asarray(diags))
        assert operator.layout is dq.dia
        assert operator.dims == dims
        return operator.to_jax()

    def constant_matrix(scale, dims=dims):
        with jax.ensure_compile_time_eval():
            operator = _dia_qarray(dims, offsets, diags)
        return scale * operator.to_jax()

    def eager_constant_matrix(dims):
        with jax.ensure_compile_time_eval():
            return _dia_qarray(dims, offsets, diags).to_jax()

    # Concrete operators also occur inside compile-time evaluation during reductions, eagerly and
    # under JIT or grad. Each check takes its own dims, so it is the first to build its operator.
    checks = [
        (lambda d: jax.jit(constant_matrix, static_argnums=1)(0.7, d), 0.7 * expected),
        (lambda d: jax.jit(matrix, static_argnums=1)(0.7, d), 0.7 * expected),
        (lambda d: _dia_qarray(d, offsets, diags).to_jax(), expected),
        (eager_constant_matrix, expected),
        (lambda d: jax.grad(lambda scale: jnp.real(jnp.sum(matrix(scale, d))))(0.7), expected.real.sum()),
        (lambda d: jax.grad(lambda scale: jnp.real(jnp.sum(constant_matrix(scale, d))))(0.7), expected.real.sum()),
    ]
    for shape, (compute, reference) in zip([(1, 6), (6, 1), (3, 2), (1, 2, 3), (3, 1, 2), (2, 3, 1)], checks):
        npt.assert_allclose(np.asarray(compute(shape)), reference, atol=1e-14)
    unbatched = diags[0] if batched else diags
    eager = dq.sparsedia_from_dict(
        {offset: row[max(offset, 0):n + min(offset, 0)] for offset, row in zip(offsets, unbatched)}, dims=dims,
    ) if offsets else dq.zeros(*dims, layout=dq.dia)
    assert jtu.tree_structure(_dia_qarray(dims, offsets, unbatched)) == jtu.tree_structure(eager)


class TestDynamiqsPopulationHessians:
    """Populations of saved kets keep exact second derivatives where a level is empty."""

    @pytest.mark.e2e
    def test_ket_history_populations_have_the_analytic_hessian(self, dynamiqs_backend) -> None:
        """A ket history that starts with empty levels gives the analytic Hessian of a later population."""

        def excited(t):
            kets = jnp.stack([jnp.stack([jnp.cos(s * t), 1j * jnp.sin(s * t), 0.0 * t]) for s in (0.0, 1.0)])
            return dynamiqs_backend.populations_over_time(kets[..., None])[-1, 1]

        # The last ket gives sin²t, whose second derivative is 2 cos 2t.
        npt.assert_allclose(jax.hessian(excited)(0.3), 2.0 * np.cos(0.6), rtol=1e-12)


@pytest.mark.parametrize(("case", "conversions", "shared"), [
    ("copies", 0, True), ("equal values", 2, True), ("unequal values", 2, False), ("traced", 0, False)])
def test_batch_shares_copied_observables_without_a_dense_comparison(monkeypatch, case, conversions, shared) -> None:
    """Observables that share their buffers across the problems of a batch are shared with no dense conversion."""
    pytest.importorskip("dynamiqs")
    from dataclasses import replace

    from quchip import QuantumSequence, Resonator
    from quchip.backend.dynamiqs import DynamiqsBackend
    from quchip.dynamics.problems import SolveBatch

    r = Resonator(freq=5.0, levels=40, label="r")
    chip = Chip([r], backend="dynamiqs", frame="rotating")
    problem = QuantumSequence(chip).build_problem(np.linspace(0.0, 1.0, 3), e_ops={"r": r.number_operator()},
                                                  states="none")
    converted = []
    to_array = DynamiqsBackend.to_array
    monkeypatch.setattr(DynamiqsBackend, "to_array", lambda self, op: converted.append(1) or to_array(self, op))

    def batch_e_ops(scale):
        factor = {"copies": None, "equal values": 1.0, "unequal values": 2.0, "traced": scale}[case]
        second = replace(problem) if factor is None else replace(problem, e_ops=[factor * op for op in problem.e_ops])
        first = replace(problem, e_ops=[scale * op for op in problem.e_ops]) if case == "traced" else problem
        common, by_point = chip.backend._batch_e_ops(SolveBatch(chip=chip, problems=(first, second)))
        assert (common is first.e_ops and by_point is None) if shared else (common is None and len(by_point) == 1)
        return scale

    if case == "traced":
        jax.make_jaxpr(batch_e_ops)(1.0)
    else:
        batch_e_ops(1.0)
    assert len(converted) == conversions


def _dense_doublet(backend):
    """A native doublet with two drive lines and two independent intrinsic signals."""
    from quchip import ChargeDrive, ControlEquipment, Exact, TimeCoefficient, TimeDependentTerm, qnp
    from quchip.declarative import DeviceModel

    class Quadratic(TimeCoefficient):
        def value(self, t):
            return 0.001 * qnp.asarray(t)**2

    class Bias(TimeCoefficient):
        def value(self, t):
            return qnp.float32(0.125)

    class Doublet(DeviceModel):
        def local_hamiltonian(self, op, p):
            return 0.37 * op.sigma_z + 0.2 * op.sigma_x

        def charge_coupling_operator(self):
            return self.lowering_operator() + self.raising_operator()

        def time_terms(self, op, p):
            return (TimeDependentTerm(op.sigma_x, Quadratic()), TimeDependentTerm(op.sigma_z, Bias()))

    q = Doublet(levels=2, label="q")
    equipment = ControlEquipment([ChargeDrive(q, label=f"d{i}") for i in range(2)])
    return Chip([q], control_equipment=equipment, frame="lab", basis="native", approximation=Exact(), backend=backend)


@pytest.mark.parametrize("layout", ["dense", "dia"])
def test_prepared_hamiltonian_and_its_carrier_derivative(dynamiqs_backend, layout) -> None:
    """Both layouts reproduce H(t) in rad/ns and its directional derivative in the two carrier frequencies."""
    import dynamiqs as dq

    from quchip import (RWA, Capacitive, ChargeDrive, ControlEquipment, DuffingTransmon, Gaussian,
                        QuantumSequence, Resonator, eliminate)

    if layout == "dense":
        chip = _dense_doublet(dynamiqs_backend)
        carriers = jnp.asarray([5.03, 5.2])
    else:
        carriers = jnp.asarray([5.0, 5.2])
        qubits = [DuffingTransmon(freq=f, anharmonicity=-0.25, levels=3, label=f"q{i}")
                  for i, f in enumerate((5.0, 5.2))]
        coupler = Resonator(freq=6.4, levels=3, label="k")
        equipment = ControlEquipment([ChargeDrive(q, label=f"d{i}") for i, q in enumerate(qubits)])
        equipment.set_crosstalk_matrix([[1.0, 0.1], [0.05, 1.0]], [[0.0, 0.3], [-0.2, 0.0]])
        couplings = [Capacitive(qubits[0], coupler, g=0.08), Capacitive(coupler, qubits[1], g=0.08)]
        chip = Chip([*qubits, coupler], couplings, control_equipment=equipment, frame=5.1,
                    approximation=RWA(), backend=dynamiqs_backend)
        chip = eliminate(chip, "k", local=True).chip

    def prepared(frequencies):
        sequence = QuantumSequence(chip)
        for i, (amplitude, phase) in enumerate(((0.02, 0.0), (0.01, 0.4))):
            sequence.schedule(f"d{i}", envelope=Gaussian(duration=20.0, amplitude=amplitude),
                              freq=frequencies[i], phase=phase, start_time=0.0)
        result = sequence.resolve()
        return result, chip.backend.prepare_hamiltonian(result).rhs

    result, rhs = prepared(carriers)
    assert rhs(3.0).layout is (dq.dense if layout == "dense" else dq.dia)
    for t in (3.0, 7.0, 12.5):
        reference = result.hamiltonian().matrix(backend=chip.backend, t=t)
        npt.assert_allclose(rhs(t).to_jax(), 2 * np.pi * np.asarray(reference), rtol=0.0, atol=1e-10)

    def hamiltonian(frequencies):
        return prepared(frequencies)[1](7.0).to_jax()

    direction, step = jnp.asarray([1.0, -0.5]), 1e-6
    _, tangent = jax.jvp(hamiltonian, (carriers,), (direction,))
    difference = (hamiltonian(carriers + step * direction) - hamiltonian(carriers - step * direction)) / (2 * step)
    assert float(jnp.max(jnp.abs(difference))) > 1.0
    npt.assert_allclose(tangent, difference, rtol=0.0, atol=1e-6)


def test_dense_signal_precision_is_independent_of_other_coefficients(dynamiqs_backend):
    """A float32 bias leaves the transverse field and its slope at double precision."""
    import dynamiqs as dq

    chip = _dense_doublet(dynamiqs_backend)
    rhs = chip.backend.prepare_hamiltonian(chip.resolve()).rhs
    t = 3.7
    assert rhs(t).layout is dq.dense
    actual = jax.jit(jax.value_and_grad(lambda t: rhs(t).to_jax()[1, 0].real))(t)
    npt.assert_allclose(actual, (2 * np.pi * (0.2 + 0.001 * t**2), 0.004 * np.pi * t), rtol=0.0, atol=2e-14)
