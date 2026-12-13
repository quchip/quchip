"""Backend preparation tests for the EngineResult IR."""

from __future__ import annotations

from quchip.approximations import RWA, Exact

import numpy as np
import pytest

from quchip.chip.chip import Chip
from quchip.control import ChargeDrive
from quchip.control.envelopes import Square
from quchip.control.equipment import ControlEquipment
from quchip.devices.transmon.duffing import DuffingTransmon
from quchip.declarative.signals import Carrier


@pytest.mark.parametrize("start,duration", [(10.2, 5.3), (150.17, 5.1), (1000.1, 5.3)])
def test_shifted_square_preserves_edges_and_pulse_area(start, duration):
    """Translating a square preserves its closed edges and sampled rotation angle."""
    import jax
    import jax.numpy as jnp
    from quchip.backend.qutip import _envelope_coefficient
    from quchip.declarative.signals import Constant, Shift, Window

    signal = Shift(Window(Constant(1.), 0., duration), start)
    stop = start + duration
    times = np.array([np.nextafter(start, -np.inf), start, stop, np.nextafter(stop, np.inf)])
    np.testing.assert_array_equal(signal.evaluate(times, xp=np), [0., 1., 1., 0.])
    evaluated = jax.jit(lambda t: signal.evaluate(t, xp=jnp))(jnp.asarray(times))
    np.testing.assert_array_equal(evaluated, [0., 1., 1., 0.])
    coefficient = _envelope_coefficient(signal, np.array([0., stop+2.]))
    # Midpoint quadrature is exact for a square and detects a lost edge cell.
    query = start + (np.arange(10000)+.5)*duration/10000
    area = np.mean([coefficient(t) for t in query])*duration
    np.testing.assert_allclose(area, duration, atol=1e-11)


class TestEnvelopeSampleGrid:
    """The output tlist must not determine envelope interpolation fidelity.

    A 2-point ``[t0, t_end]`` tlist is a legitimate "final state only"
    request. Before the minimum-density floor, the slow envelope was
    interpolated from samples on exactly that grid — a windowed pulse was
    sampled only at its (near-)zero endpoints and silently vanished.
    """

    def test_narrow_gaussian_in_long_idle_span_matches_dense_reference(self):
        """A short windowed pulse buried in a long idle span resolves to well under the pre-fix 4e-3 error."""
        # The 8 ns Gaussian falls between the only two requested times of a 308 ns solve.
        from quchip.control.envelopes import Gaussian
        from quchip.dynamics.solve import simulate
        from quchip.control.ops import DriveOp

        def final_ground_population(tlist):
            q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
            drive = ChargeDrive(target=q)
            chip = Chip(devices=[q], control_equipment=ControlEquipment(lines=[drive]))
            drive_op = DriveOp(
                target_label="q",
                envelope=Gaussian(duration=8.0, amplitude=1.0, sigmas=3),
                freq=5.0,
                start_time=150.0,
                drive_label=drive.label,
            )
            result = simulate(chip, [drive_op], tlist)
            return result.population("q", level=0)[-1]

        sparse = final_ground_population(np.array([0.0, 308.0]))
        dense = final_ground_population(np.linspace(0.0, 308.0, 308 * 10 + 1))

        assert abs(sparse - dense) < 2e-3, (
            f"end-to-end discrepancy {abs(sparse - dense):.2e} exceeds the 2e-3 bound "
            "(pre-fix baseline was ~4e-3; measured post-fix is ~7e-4)"
        )


def test_pulse_train_shares_one_qutip_coefficient_per_operator_and_carrier():
    """Pulses and crosstalk through one operator at one carrier share a QobjEvo part with the per-band H(t)."""
    from quchip import Capacitive, Gaussian, QuantumSequence
    from quchip.backend.qutip import _envelope_coefficient
    from quchip.declarative.signals import decompose_carrier_bands

    def lowered(pulses):
        qubits = [DuffingTransmon(freq=f, anharmonicity=-0.25, levels=3, label=f"q{i}")
                  for i, f in enumerate((5.0, 5.2))]
        equipment = ControlEquipment([ChargeDrive(q, label=f"d{i}") for i, q in enumerate(qubits)])
        equipment.set_crosstalk_matrix([[1.0, 0.1], [0.05, 1.0]], [[0.0, 0.3], [-0.2, 0.0]])
        chip = Chip(qubits, [Capacitive(*qubits, g=0.01)], control_equipment=equipment,
                    frame=5.1, approximation=RWA())
        sequence = QuantumSequence(chip)
        for k in range(pulses):
            sequence.schedule("d0", envelope=Gaussian(duration=20.0, amplitude=0.02), freq=5.0,
                              start_time=20.0 * k)
            sequence.schedule("d1", envelope=Square(duration=13.0, amplitude=0.01), freq=5.0, phase=0.4,
                              start_time=20.0 * k + 7.0)
        tlist = np.array([0.0, 20.0 * pulses + 10.0])
        result = sequence.build_problem(tlist=tlist).engine_result
        return chip.backend, result, tlist, chip.backend.prepare_hamiltonian(result, tlist).rhs

    backend, result, tlist, rhs = lowered(4)
    grid = backend._resolve_envelope_sample_tlist(tlist)
    static = backend._sum_terms(result.static_terms, backend._canonical_to_qobj).full()
    bands = [(backend._canonical_to_qobj(term.operator).full(), _envelope_coefficient(band.envelope, grid),
              complex(band.freq))
             for term in result.dynamic_terms for band in decompose_carrier_bands(term.time_dependence.signal)]
    edges = np.array([20.0 * k + d for k in range(4) for d in (0.0, 7.0, 20.0)])
    times = np.concatenate([np.linspace(0.0, 90.0, 301), edges, np.nextafter(edges, -np.inf),
                            np.nextafter(edges, np.inf)])
    for t in times:
        expected = static + sum(op * coefficient(t) * np.exp(1j * freq * t) for op, coefficient, freq in bands)
        np.testing.assert_allclose(rhs(t).full(), expected, rtol=0.0, atol=1e-12)
    assert len(bands) > len(rhs.to_list()) - 1
    assert len(rhs.to_list()) == len(lowered(1)[3].to_list())


def test_drive_adjoint_with_signed_zeros_solves_like_its_unsigned_twin(backend):
    """A drive partner from ``dag()`` (``-0.0`` imaginary parts) gives the same lossy solve as an unsigned copy."""
    import qutip

    a = qutip.tensor(qutip.destroy(6), qutip.qeye(4))
    b = qutip.tensor(qutip.qeye(6), qutip.destroy(4))
    signed = a.dag()
    unsigned = qutip.Qobj(signed.full() + 0.0, dims=signed.dims)
    assert np.signbit(signed.full().imag).any() and not np.signbit(unsigned.full().imag).any()
    drive = qutip.coefficient(lambda t: 0.3 * np.exp(0.9j * t) * np.sin(0.4 * t))
    static = 0.2 * a.dag() * a + 0.04 * (a.dag() * b + b.dag() * a)
    state = qutip.ket2dm(qutip.tensor(qutip.basis(6, 1), qutip.basis(4, 0)))
    tlist = np.linspace(0.0, 6.0, 7)
    options = {"method": "vern9", "rtol": 1e-10, "atol": 1e-12}
    collapse = [0.15 * a, 0.1 * b]
    finals = []
    for partner in (signed, unsigned):
        hamiltonian = qutip.QobjEvo([static, [a, drive], [partner, drive.conj()]])
        expected = qutip.mesolve(hamiltonian, state, tlist, c_ops=collapse, options=options).final_state
        finals.append(backend.mesolve(hamiltonian, state, tlist, c_ops=collapse, options=options).final_state)
        np.testing.assert_allclose(finals[-1].full(), expected.full(), atol=1e-8)
    np.testing.assert_allclose(finals[0].full(), finals[1].full(), atol=1e-8)


@pytest.mark.parametrize("approximation", [RWA(), Exact()])
@pytest.mark.parametrize("g", [1e-13, 1e-11, 0.01])
@pytest.mark.parametrize("solver", ["ket", "density", "matrix", "channel", "trajectory"])
def test_qutip_keeps_both_directions_of_a_weak_exchange(monkeypatch, approximation, g, solver):
    """An exchange beside a stronger one drives both directions at the rate and phase of its own coupling."""
    import qutip
    from qutip.solver.mcsolve import MCSolver
    from qutip.solver.solver_base import Solver

    from quchip import Capacitive, QuantumSequence, Resonator
    from quchip.dynamics.solve import solve_problem

    a = Resonator(freq=5.0, levels=2, label="a", T1=None if solver == "ket" else 100.0)
    b = Resonator(freq=5.3, levels=2, label="b")
    c = Resonator(freq=6.1, levels=2, label="c")
    chip = Chip([a, b, c], [Capacitive(a, b, g=g), Capacitive(b, c, g=0.1)], backend="qutip")
    extra = {}
    if solver == "trajectory":
        extra = {"solver": "mcsolve", "run_args": {"seeds": 7, "ntraj": 1}}
    problem = QuantumSequence(chip).build_problem(
        [0.0, 3.7], frame="rotating", approximation=approximation, initial_state={"a": 1},
        options={"matrix_form": True} if solver == "matrix" else {}, **extra,
    )
    model = problem.engine_result
    space = model.excitation_space
    i, j = (2, 4) if space is None else (space.rows[0, 1, 0], space.rows[1, 0, 0])
    frequencies = model.resolved_frame.frequencies
    hamiltonian = problem.backend.prepare_hamiltonian(model, problem.tlist).rhs
    generators = []
    runner = MCSolver if solver == "trajectory" else Solver
    run = runner.run

    def record(self, *args, **kwargs):
        generators.append(self.rhs() if solver == "trajectory" else self.rhs)
        return run(self, *args, **kwargs)

    monkeypatch.setattr(runner, "run", record)
    if solver == "channel":
        problem.backend.solve_propagator(problem, columns=np.eye(hamiltonian.shape[0]**2, 1))
    else:
        solve_problem(problem)
    (generator,) = generators
    # At the early time both weak rates have a nonzero imaginary part below 1e-14 rad/ns.
    for time in (3.7, 1e-5):
        h = hamiltonian(time)
        expected = 2 * np.pi * g * np.exp(2j * np.pi * (frequencies["b"] - frequencies["a"]) * time)
        for row, column, value in [(i, j, expected), (j, i, expected.conjugate())]:
            np.testing.assert_allclose(h.full()[row, column], value, rtol=1e-12, atol=0)
            ket = qutip.basis(h.shape[0], column).to("dense")
            ket.dims = [h.dims[1], [1] * len(h.dims[1])]
            # Loss and no-jump damping have zero derivative at this off-diagonal entry.
            if solver in ("ket", "trajectory"):
                action = generator.matmul(time, ket)
                entry = action.full()[row, 0]
            else:
                rho = qutip.ket2dm(ket).to("dense")
                if solver == "matrix":
                    action = generator.matmul(time, rho)
                else:
                    action = qutip.vector_to_operator(generator.matmul(time, qutip.operator_to_vector(rho)))
                entry = action.full()[row, column]
            np.testing.assert_allclose(entry, -1j * value, rtol=1e-12, atol=0)


def test_qutip_keeps_distinct_operators_with_nearly_equal_entries():
    """Only the second operator drives the transition, so its own coefficient fixes the exchange rate."""
    import qutip

    from quchip.backend.qutip import _assemble_qobjevo
    from quchip.declarative.signals import Constant

    first = np.diag([1.0, 0.0, 0.0])
    second = first.copy()
    second[1, 2] = second[2, 1] = 5e-13
    pairs = [(qutip.Qobj(first), Constant(1.0)), (qutip.Qobj(second), Constant(2.0))]
    h = _assemble_qobjevo(None, pairs, [0.0, 1.0])
    np.testing.assert_allclose(h(0.5).full(), first + 2 * second, rtol=1e-12, atol=0)


def test_trajectory_workers_receive_a_weak_exchange_after_pickle_and_solver_copies():
    """Each direction keeps its own phase when a trajectory worker rebuilds the Hamiltonian."""
    import pickle

    import qutip

    from quchip.backend.qutip import _assemble_qobjevo, _for_compressing_solver

    down = 5e-13 * qutip.destroy(2)
    pairs = [(down, Carrier(0.3)), (down.dag(), Carrier(-0.3))]
    h = _assemble_qobjevo(None, pairs, [0.0, 1.0])
    restored = pickle.loads(pickle.dumps(_for_compressing_solver(h)))
    copied = qutip.QobjEvo(qutip.QobjEvo(restored))
    for t in (0.0, 1e-5, 0.6, 1.0):
        entry = 5e-13 * np.exp(-0.3j * t)
        np.testing.assert_allclose(copied(t).full(), [[0, entry], [entry.conjugate(), 0]], rtol=1e-12, atol=0)


@pytest.mark.parametrize("layout", ["CSR", "Dense"])
def test_sparse_snapshot_and_copies_keep_both_quadratures(layout):
    """A materialized Hamiltonian keeps a small quadrature, even after copying or changing parameters."""
    import pickle

    import qutip

    from quchip.backend.qutip import _assemble_qobjevo

    down = (5e-13 * qutip.destroy(2)).to(layout)
    terms = [(down, Carrier(.3)), (down.dag(), Carrier(-.3))]
    h = _assemble_qobjevo(None, terms, [0., 1.])
    t = 1e-5
    amplitude = 5e-13 * np.exp(-.3j * t)
    expected = np.array([[0., amplitude], [amplitude.conjugate(), 0.]])
    for prepared in (h, h.copy(), pickle.loads(pickle.dumps(h))):
        snapshot = prepared(t)
        assert type(snapshot.data) is type(down.data)
        np.testing.assert_allclose(snapshot.full(), expected, atol=0, rtol=1e-12)

    # Updating an argument at one time leaves the stored coefficient and the original ket action intact.
    offset = qutip.num(2).to(layout)
    varied = h + qutip.QobjEvo([offset, lambda t, shift: shift], args={"shift": 1.})
    for matrix, shift in ((varied(t, shift=.5), .5), (varied(t, {"shift": .25}, shift=.5), .25), (varied(t), 1.)):
        np.testing.assert_allclose(matrix.full(), expected + shift * offset.full(), atol=0, rtol=1e-12)
    varied.arguments({"shift": .75})
    np.testing.assert_allclose(varied(t).full(), expected + .75 * offset.full(), atol=0, rtol=1e-12)
    np.testing.assert_allclose(h.matmul(t, qutip.basis(2, 1)).full(), expected[:, 1:], atol=0, rtol=1e-12)


def test_sparse_snapshots_have_independent_storage_and_keep_the_dense_tail():
    """A dense static term leaves the weak phase intact, and each sparse result owns its data and indices."""
    import qutip

    from quchip.backend.qutip import _assemble_qobjevo, _for_compressing_solver

    down = (5e-13 * qutip.destroy(3)).to("CSR")
    terms = [(down, Carrier(.3)), (down.dag(), Carrier(-.3))]
    h = _assemble_qobjevo(None, terms, [0., 1.])
    t = 1e-5
    for prepared in (h, _for_compressing_solver(h)):
        first = prepared(t).data_as(copy=False)
        for other in (down.data_as(copy=False), prepared(2 * t).data_as(copy=False)):
            for field in ("data", "indices", "indptr"):
                assert not np.shares_memory(getattr(first, field), getattr(other, field))
    offset = qutip.num(3).to("dense")
    varied = _assemble_qobjevo(offset, terms, [0., 1.])
    amplitude = np.exp(-.3j * t) * down.full()
    expected = offset.full() + amplitude + amplitude.conj().T
    for prepared in (varied, _for_compressing_solver(varied)):
        np.testing.assert_allclose(prepared(t).full(), expected, atol=0, rtol=1e-12)
    # An externally appended callable is a native QuTiP expression.
    appended = varied + qutip.QobjEvo(lambda t: t * offset)
    assert appended(t).full()[1, 1] == pytest.approx(1 + t)


def test_a_shared_envelope_keeps_small_sparse_entries():
    """A weak transition survives the sum of two CSR operators with one common coefficient."""
    import qutip
    from scipy.sparse import csr_matrix

    from quchip.backend.qutip import _assemble_qobjevo
    from quchip.declarative.signals import Constant

    g = 5e-15
    strong = qutip.Qobj(csr_matrix([[1.0, 0.0], [0.0, 0.0]]))
    weak = qutip.Qobj(csr_matrix([[0.0, g], [g, 0.0]]))
    h = _assemble_qobjevo(None, [(strong, Constant(1.0)), (weak, Constant(1.0))], [0.0, 1.0])
    ((operator, coefficient),) = h.to_list()
    assert isinstance(operator.data, qutip.data.CSR)
    np.testing.assert_array_equal(operator.full() * coefficient(0.5), [[1, g], [g, 0]])
    np.testing.assert_array_equal(h.matmul(0.5, qutip.basis(2, 1)).full(), [[g], [0]])
