"""Regression coverage for dynamiqs-backend contract fixes: overlap, norm, and permute_state.

Every test requires the optional ``dynamiqs`` extra and is marked
``optional_backend`` accordingly; ``pytest.importorskip`` gives a clean skip
when it is not installed.
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pytest

# Establishes the quchip module import graph before quchip.results/quchip.chip.partition
# are imported directly — importing those first hits a circular-import ordering issue.
from quchip.chip.chip import Chip  # noqa: F401
from quchip.algebra import active_algebra


pytestmark = pytest.mark.optional_backend


@pytest.fixture
def dynamiqs_backend():
    """A fresh DynamiqsBackend instance, skipping when dynamiqs is unavailable."""
    pytest.importorskip("dynamiqs")
    from quchip.backend.dynamiqs import DynamiqsBackend

    return DynamiqsBackend()


class TestDynamiqsNormTraceability:
    """DynamiqsBackend.norm returns a native scalar; states.superposition stays tracer-safe."""

    def test_norm_returns_native_array_not_python_float(self, dynamiqs_backend) -> None:
        """norm() returns a native scalar inside a ``jax.jit`` trace."""
        import jax
        import jax.numpy as jnp

        @jax.jit
        def traced_norm(amp):
            psi = amp * dynamiqs_backend.basis(2, 0) + dynamiqs_backend.basis(2, 1)
            return dynamiqs_backend.norm(psi)

        value = traced_norm(jnp.asarray(0.6))
        npt.assert_allclose(value, np.sqrt(0.6**2 + 1.0), atol=1e-6)

    def test_superposition_traced_amplitude_jit_and_grad_through_norm(self, dynamiqs_backend) -> None:
        """A traced superposition amplitude raises no TracerBoolConversionError under jit/grad."""
        import jax
        import jax.numpy as jnp

        from quchip.devices.transmon.duffing import DuffingTransmon

        q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
        chip = Chip(devices=[q], backend=dynamiqs_backend)

        @jax.jit
        def normalized_norm(amp):
            psi = chip.superposition((amp, {"q": 0}), (1.0, {"q": 1}))
            return jnp.real(active_algebra().norm(psi))

        value = normalized_norm(jnp.asarray(0.6))
        npt.assert_allclose(value, 1.0, atol=1e-6)

        # A normalized state's own norm is identically 1 regardless of the (nonzero)
        # amplitude used to build it, so the correct gradient through it is exactly 0.
        grad_value = jax.grad(normalized_norm)(jnp.asarray(0.6))
        npt.assert_allclose(grad_value, 0.0, atol=1e-6)

    def test_superposition_zero_traced_amplitude_returns_zero_state_not_nan(self, dynamiqs_backend) -> None:
        """A traced amplitude of exactly zero returns the unnormalized zero state under jit, never NaN."""
        import jax
        import jax.numpy as jnp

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


class TestPermuteStateTraceability:
    """Backend.permute_state's default body stays traced end-to-end (used by dynamiqs)."""

    @staticmethod
    def _partitioned_result(dynamiqs_backend, amp, *, as_density_matrix: bool):
        """Two-component PartitionedSimulationResult needing a real (non-identity) permutation.

        Concatenated component order is (q0, q2, q1); ``chip_order`` is
        (q0, q1, q2) — exactly the component-order-vs-chip-order mismatch
        :meth:`~quchip.results.partitioned.PartitionedSimulationResult.final_state`
        resolves via :meth:`Backend.permute_state`.
        """
        import jax.numpy as jnp

        from quchip.backend.containers import SolverResult
        from quchip.transformations.partition import PartitionComponent, PartitionResult
        from quchip.results.partitioned import PartitionedSimulationResult
        from quchip.results.results import SimulationResult

        backend = dynamiqs_backend
        q0_ket = jnp.cos(amp) * backend.basis(2, 0) + jnp.sin(amp) * backend.basis(2, 1)
        q2_ket = backend.basis(2, 1)
        joint_a = backend.tensor_states(q0_ket, q2_ket)
        q1_state = backend.basis(2, 0)
        if as_density_matrix:
            q1_state = backend.state_to_dm(q1_state)

        sr_a = SolverResult(times=jnp.array([0.0]), states=[joint_a], final_state=joint_a, solver="sesolve")
        sr_b = SolverResult(times=jnp.array([0.0]), states=[q1_state], final_state=q1_state, solver="sesolve")
        result_a = SimulationResult(sr_a, backend, dims=[2, 2], device_info=[("q0", True), ("q2", True)])
        result_b = SimulationResult(sr_b, backend, dims=[2], device_info=[("q1", True)])

        partition = PartitionResult(
            components=(
                PartitionComponent(labels=("q0", "q2"), chip=None),
                PartitionComponent(labels=("q1",), chip=None),
            ),
            chip_order=("q0", "q1", "q2"),
        )
        partitioned = PartitionedSimulationResult([result_a, result_b], partition, {})
        return backend.to_array(partitioned.final_state)

    def test_ket_final_state_permutes_correctly_under_jit(self, dynamiqs_backend) -> None:
        """A ket-valued partitioned final_state jits and permutes into chip order."""
        import jax
        import jax.numpy as jnp

        amp0 = 0.3
        jitted = jax.jit(lambda a: self._partitioned_result(dynamiqs_backend, a, as_density_matrix=False))
        value = jitted(jnp.asarray(amp0))

        q0_expected = np.array([np.cos(amp0), np.sin(amp0)])
        q1_expected = np.array([1.0, 0.0])
        q2_expected = np.array([0.0, 1.0])
        expected = np.kron(np.kron(q0_expected, q1_expected), q2_expected).reshape(-1, 1)
        npt.assert_allclose(np.asarray(value), expected, atol=1e-5)

    def test_ket_final_state_gradient_is_finite(self, dynamiqs_backend) -> None:
        """Gradient through the permuted ket final_state is finite (no concretization break)."""
        import jax
        import jax.numpy as jnp

        def summed(a):
            return jnp.real(jnp.sum(self._partitioned_result(dynamiqs_backend, a, as_density_matrix=False)))

        grad = jax.grad(summed)(jnp.asarray(0.3))
        assert np.isfinite(float(grad))

    def test_density_matrix_final_state_permutes_correctly_under_jit(self, dynamiqs_backend) -> None:
        """A mixed ket/DM component set promotes to DMs and permutes correctly under jit."""
        import jax
        import jax.numpy as jnp

        amp0 = 0.3
        jitted = jax.jit(lambda a: self._partitioned_result(dynamiqs_backend, a, as_density_matrix=True))
        value = jitted(jnp.asarray(amp0))

        q0_expected = np.array([np.cos(amp0), np.sin(amp0)])
        q1_expected = np.array([1.0, 0.0])
        q2_expected = np.array([0.0, 1.0])
        psi = np.kron(np.kron(q0_expected, q1_expected), q2_expected)
        expected_dm = np.outer(psi, psi.conj())
        npt.assert_allclose(np.asarray(value), expected_dm, atol=1e-5)


def test_prepared_hamiltonian_is_the_engine_hamiltonian(dynamiqs_backend) -> None:
    """The modulated sum of static, pulse and crosstalk terms evaluates to the engine's H(t)."""
    from quchip import (RWA, Capacitive, ChargeDrive, ControlEquipment, DuffingTransmon, Gaussian, QuantumSequence,
                        Square)

    qubits = [DuffingTransmon(freq=f, anharmonicity=-0.25, levels=3, label=f"q{i}") for i, f in enumerate((5.0, 5.2))]
    equipment = ControlEquipment([ChargeDrive(q, label=f"d{i}") for i, q in enumerate(qubits)])
    equipment.set_crosstalk_matrix([[1.0, 0.1], [0.05, 1.0]], [[0.0, 0.3], [-0.2, 0.0]])
    chip = Chip(qubits, [Capacitive(*qubits, g=0.01)], control_equipment=equipment, frame=5.1,
                approximation=RWA(), backend="dynamiqs")
    sequence = QuantumSequence(chip)
    sequence.schedule("d0", envelope=Gaussian(duration=20.0, amplitude=0.02), freq=5.0, start_time=0.0)
    sequence.schedule("d0", envelope=Gaussian(duration=20.0, amplitude=0.03), freq=5.0, start_time=20.0)
    sequence.schedule("d1", envelope=Square(duration=13.0, amplitude=0.01), freq=5.0, phase=0.4, start_time=7.0)
    result = sequence.resolve()
    rhs = chip.backend.prepare_hamiltonian(result).rhs
    for t in (3.0, 7.0, 12.5, 20.0, 26.5, 33.3):
        npt.assert_allclose(np.asarray(rhs(t).to_jax()),
                            2 * np.pi * np.asarray(result.hamiltonian().matrix(backend=chip.backend, t=t)), atol=1e-10)


@pytest.mark.parametrize(
    "layout", [pytest.param("dia", marks=pytest.mark.e2e), pytest.param("dense", marks=pytest.mark.unit)]
)
def test_backend_operator_factories_match_dynamiqs(dynamiqs_backend, layout) -> None:
    """Ladder, number, identity and tensor products agree with dynamiqs in value, layout, dims and structure."""
    import dynamiqs as dq
    import jax
    import jax.tree_util as jtu
    from dynamiqs.qarrays.layout import get_layout, set_global_layout

    previous = get_layout()
    dq.set_layout(layout)
    try:
        pairs = [(factory(n), reference(n)) for n in (1, 2, 4) for factory, reference in (
            (dynamiqs_backend.destroy, dq.destroy), (dynamiqs_backend.create, dq.create),
            (dynamiqs_backend.number, dq.number), (dynamiqs_backend.identity, dq.eye))]
        factors = (dynamiqs_backend.destroy(3), dynamiqs_backend.identity(2),
                   dynamiqs_backend.create(4) + 0.5 * dynamiqs_backend.number(4))
        pairs.append((dynamiqs_backend.tensor(*factors), dq.tensor(*factors)))
        mixed = (dynamiqs_backend.create(3), dq.asqarray(np.arange(4.0).reshape(2, 2) + 1j))
        pairs.append((dynamiqs_backend.tensor(*mixed), dq.tensor(*mixed)))
        for ours, reference in pairs:
            assert ours.layout is reference.layout
            assert ours.dims == reference.dims
            assert jtu.tree_structure(ours) == jtu.tree_structure(reference)
            npt.assert_allclose(np.asarray(ours.to_jax()), np.asarray(reference.to_jax()), rtol=0.0, atol=1e-15)

        def traced(scale):
            factors = (scale * dynamiqs_backend.create(3), mixed[1], dynamiqs_backend.identity(2))
            ours, reference = dynamiqs_backend.tensor(*factors), dq.tensor(*factors)
            assert ours.layout is reference.layout
            assert ours.dims == reference.dims
            return ours.to_jax(), reference.to_jax()

        ours, reference = jax.jit(traced)(0.7)
        npt.assert_allclose(np.asarray(ours), np.asarray(reference), rtol=0.0, atol=1e-15)
    finally:
        set_global_layout(previous)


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
    import jax
    import jax.numpy as jnp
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


def test_dressed_frequency_gradient_matches_one_excitation_spectrum(dynamiqs_backend) -> None:
    """Dressed frequencies and coupling derivatives agree with the two-mode analytic spectrum."""
    import jax

    from quchip import RWA, Capacitive, DuffingTransmon, Resonator

    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    resonator = Resonator(freq=7.0, levels=3, label="r")
    chip = Chip([qubit, resonator], [Capacitive(qubit, resonator, g=0.05, label="qr")],
                frame="lab", approximation=RWA(), backend=dynamiqs_backend)

    def frequency(g):
        return chip.with_params({"qr.g": g}).freq("q")

    value, gradient = jax.jit(jax.value_and_grad(frequency))(0.05)
    splitting = np.sqrt((resonator.freq - qubit.freq) ** 2 + 4 * 0.05**2)
    npt.assert_allclose(value, (qubit.freq + resonator.freq - splitting) / 2, atol=1e-12)
    npt.assert_allclose(gradient, -2 * 0.05 / splitting, atol=1e-12)


@pytest.mark.unit
def test_linear_combination_matches_operator_arithmetic(dynamiqs_backend) -> None:
    """Sparse-DIA, dense and traced-coefficient combinations equal the same sum formed with qarray arithmetic."""
    import jax
    import dynamiqs as dq

    a = dynamiqs_backend.tensor(dynamiqs_backend.destroy(3), dynamiqs_backend.identity(2))
    n = dynamiqs_backend.tensor(dynamiqs_backend.number(3), dynamiqs_backend.identity(2))
    x = dynamiqs_backend.tensor(dynamiqs_backend.identity(3), dynamiqs_backend.create(2))
    dense = dq.asqarray(np.arange(36.0).reshape(6, 6) + 0.5j, dims=(3, 2))
    cases = [[(1, a), (2.5, n), (-1j, x)], [(1, n), (0.3, dense)], [(np.float64(2.0), a.dag()), (1, a)]]
    for terms in cases:
        expected = sum((c * op for c, op in terms[1:]), start=terms[0][0] * terms[0][1])
        combined = dynamiqs_backend.linear_combination(terms)
        npt.assert_allclose(np.asarray(combined.to_jax()), np.asarray(expected.to_jax()), rtol=0, atol=1e-14)

    assert dynamiqs_backend.linear_combination(cases[0]).layout is dq.dia
    assert dynamiqs_backend.linear_combination(cases[1]).layout is dq.dense

    for other in (n, dense):
        def traced(scale, other=other):
            combined = dynamiqs_backend.linear_combination([(scale, a), (1, other)])
            assert combined.layout is other.layout
            return combined.to_jax()

        expected = (0.7 * a + other).to_jax()
        npt.assert_allclose(np.asarray(jax.jit(traced)(0.7)), np.asarray(expected), atol=1e-14)


def test_matmul_matches_operator_arithmetic(dynamiqs_backend) -> None:
    """Sparse-DIA and dense products equal qarray products, and two sparse-DIA factors stay sparse."""
    import jax
    import jax.tree_util as jtu
    import dynamiqs as dq

    a = dynamiqs_backend.tensor(dynamiqs_backend.destroy(3), dynamiqs_backend.identity(2))
    x = dynamiqs_backend.tensor(dynamiqs_backend.identity(3), dynamiqs_backend.create(2))
    dense = dq.asqarray(np.arange(36.0).reshape(6, 6) + 0.5j, dims=(3, 2))
    for left, right in [(a.dag(), a), (a, x), (a, dense), (dense, dense)]:
        product = dynamiqs_backend.matmul(left, right)
        expected = (left @ right).to_jax()
        npt.assert_allclose(np.asarray(product.to_jax()), np.asarray(expected), rtol=0, atol=1e-12)
    assert dynamiqs_backend.matmul(a.dag(), a).layout is dq.dia

    lowered = dynamiqs_backend.destroy(2)
    for left, right in [(a.dag(), a), (a, x.dag() @ a), (lowered, lowered)]:
        def traced(scale, left=left, right=right):
            ours, reference = dynamiqs_backend.matmul(scale * left, right), (scale * left) @ right
            assert ours.layout is dq.dia
            assert jtu.tree_structure(ours) == jtu.tree_structure(reference)
            return ours.to_jax(), reference.to_jax()

        ours, reference = jax.jit(traced)(0.7)
        npt.assert_allclose(np.asarray(ours), np.asarray(reference), rtol=0, atol=1e-14)


@pytest.mark.validation
def test_batch_over_a_carrier_that_includes_zero_matches_qutip(dynamiqs_backend) -> None:
    """A freq axis through 0.0 changes the simplified signal tree at that point; dynamiqs still stacks it."""
    from quchip import ChargeDrive, DuffingTransmon, Gaussian, QuantumSequence, RWA

    def populations(backend: str) -> np.ndarray:
        q = DuffingTransmon(freq=0.05, anharmonicity=-0.01, levels=3, label="q")
        chip = Chip([q], frame="lab", approximation=RWA(), backend=backend)
        chip.wire(ChargeDrive(q, label="xy"))
        sequence = QuantumSequence(chip)
        pulse = sequence.schedule("xy", envelope=Gaussian(duration=20.0, amplitude=0.02), freq=0.05)
        batch = sequence.simulate_batch(pulse.vary("freq", [0.0, 0.05, 0.0]), tlist=np.linspace(0.0, 20.0, 5),
                                        progress=False)
        return np.array([result.population("q", 1) for result in batch])

    expected = populations("qutip")
    assert expected[1, -1] > 0.1 and expected[0, -1] != pytest.approx(expected[1, -1], abs=1e-3)
    npt.assert_allclose(populations("dynamiqs"), expected, atol=1e-5)  # QuTiP samples envelopes at 40 points/ns


def test_rebind_between_numpy_and_python_floats_matches_a_fresh_build(dynamiqs_backend) -> None:
    """A pulse amplitude rebound across np.float64 and float solves and differentiates like a fresh build."""
    import jax
    import jax.numpy as jnp
    from quchip import ChargeDrive, DuffingTransmon, Gaussian, QuantumSequence

    def build(amplitude):
        q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
        chip = Chip([q], frame="rotating", backend=dynamiqs_backend)
        chip.wire(ChargeDrive(q, label="xy"))
        sequence = QuantumSequence(chip)
        sequence.schedule("xy", envelope=Gaussian(duration=8.0, sigmas=3, amplitude=amplitude), freq=5.0)
        return sequence

    def population(sequence, amplitude=None):
        if amplitude is not None:
            sequence = sequence.with_params({"pulse.0.amplitude": amplitude})
        result = sequence.simulate(tlist=np.linspace(0.0, 8.0, 5), initial_state={"q": 0}, dissipation=False)
        return jnp.real(result.population("q", 1))

    for declared, rebound in [(np.float64(0.04), 0.05), (0.04, np.float64(0.05))]:
        sequence = build(declared)
        population(sequence)
        assert population(sequence, rebound)[-1] > 1e-3
        npt.assert_allclose(population(sequence, rebound), population(build(rebound)), rtol=0, atol=1e-12)

    gradient = jax.grad(lambda amplitude: population(sequence, amplitude)[-1])(0.05)
    step = 1e-4
    central = (population(sequence, 0.05 + step)[-1] - population(sequence, 0.05 - step)[-1]) / (2 * step)
    npt.assert_allclose(gradient, central, rtol=1e-5)


class TestDynamiqsPopulationHessians:
    """Populations of saved kets keep exact second derivatives where a level is empty."""

    @pytest.mark.e2e
    def test_ket_history_populations_have_the_analytic_hessian(self, dynamiqs_backend) -> None:
        """A ket history that starts with empty levels gives the analytic Hessian of a later population."""
        import jax
        import jax.numpy as jnp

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

    import jax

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


@pytest.mark.parametrize("layout", ["dense", "dia"])
def test_prepared_hamiltonian_and_its_carrier_derivative(dynamiqs_backend, layout) -> None:
    """Both layouts reproduce H(t) in rad/ns and its directional derivative in the two carrier frequencies."""
    import dynamiqs as dq
    import jax
    import jax.numpy as jnp

    from quchip import (RWA, Capacitive, ChargeDrive, ControlEquipment, DuffingTransmon, Exact, Gaussian,
                        QuantumSequence, Resonator, eliminate)
    from quchip.declarative import DeviceModel

    if layout == "dense":
        class Doublet(DeviceModel):
            def local_hamiltonian(self, op, p):
                return 0.37 * op.sigma_z + 0.2 * op.sigma_x

            def charge_coupling_operator(self):
                return self.lowering_operator() + self.raising_operator()

        q = Doublet(levels=2, label="q")
        equipment = ControlEquipment([ChargeDrive(q, label=f"d{i}") for i in range(2)])
        chip = Chip([q], control_equipment=equipment, frame="lab", basis="native",
                    approximation=Exact(), backend=dynamiqs_backend)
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
    import jax

    from quchip import Exact, TimeCoefficient, TimeDependentTerm, qnp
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

        def time_terms(self, op, p):
            return (TimeDependentTerm(op.sigma_x, Quadratic()), TimeDependentTerm(op.sigma_z, Bias()))

    chip = Chip([Doublet(levels=2, label="q")], frame="lab", basis="native", approximation=Exact(),
                backend=dynamiqs_backend)
    rhs = chip.backend.prepare_hamiltonian(chip.resolve()).rhs
    t = 3.7
    assert rhs(t).layout is dq.dense
    actual = jax.jit(jax.value_and_grad(lambda t: rhs(t).to_jax()[1, 0].real))(t)
    npt.assert_allclose(actual, (2 * np.pi * (0.2 + 0.001 * t**2), 0.004 * np.pi * t), rtol=0.0, atol=2e-14)
