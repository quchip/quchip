"""A solve builds its model on the array kernel, and the solver backend converts each term of it."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import qutip

from quchip import (
    RWA,
    Capacitive,
    ChargeBasisTransmon,
    ChargeDrive,
    Chip,
    Coupling,
    DuffingTransmon,
    Exact,
    ExcitationCutoff,
    FluxDrive,
    FluxTunableTransmon,
    Gaussian,
    PortNetwork,
    QuantumSequence,
    Resonator,
    Square,
    eliminate,
    solve_many,
)
from quchip.algebra import ArrayAlgebra
from quchip.backend import coerce_backend
from quchip.dynamics.steady_state import build_steadystate_problem
from tests.physics_sentinel.test_refactor_references import assert_matches
from tools import write_refactor_references as references

pytest.importorskip("dynamiqs")
pytestmark = pytest.mark.optional_backend

BACKENDS = ["qutip", "dynamiqs"]
TWO_PI = 2 * np.pi


def ladder(levels: int) -> np.ndarray:
    """Return a truncated lowering operator."""
    return np.diag(np.sqrt(np.arange(1, levels)), 1)


def dense(backend: Any, operator: Any) -> np.ndarray:
    """Return the dense array of an operator that the backend converts from a kernel term."""
    return np.asarray(backend.to_array(backend.from_canonical_operator(operator)), dtype=complex)


def rhs_at(problem: Any, time: float) -> np.ndarray:
    """Return the dense K(t) in rad/ns that the integrator of the problem receives."""
    rhs = problem.backend.prepare_hamiltonian(problem.engine_result, problem.tlist).rhs
    value = rhs if isinstance(rhs, qutip.Qobj) or not callable(rhs) else rhs(time)
    return np.asarray(problem.backend.to_array(value), dtype=complex)


def mixed(backend: str, dims: list[int]) -> Any:
    """Return the maximally mixed state, whose support keeps every product state in the solve."""
    size = math.prod(dims)
    return coerce_backend(backend).from_array(np.eye(size) / size, dims=[dims, dims])


@pytest.mark.e2e
@pytest.mark.filterwarnings("ignore::quchip.AutoChoiceWarning")
@pytest.mark.parametrize("backend", BACKENDS)
def test_callback_coupling_is_called_six_times_with_the_kernel(backend: str) -> None:
    """The frame needs three kernel calls, the initial state one, and the solve assembly two."""
    names: list[str] = []

    def interaction(first, second, algebra):
        names.append(type(algebra).__name__)
        return (algebra.tensor(algebra.dag(first.lowering_operator()), second.lowering_operator())
                + algebra.tensor(first.lowering_operator(), algebra.dag(second.lowering_operator())))

    a, b = Resonator(freq=5.0, levels=2, label="a"), Resonator(freq=6.0, levels=2, label="b")
    chip = Chip([a, b], [Coupling(a, b, g=0.1, interaction=interaction, label="ab")], backend=backend)
    problem = QuantumSequence(chip).build_problem(tlist=np.array([0.0, 1.0]))
    assert type(problem.backend) is type(coerce_backend(backend))
    assert names == ["ArrayAlgebra"] * 6


@pytest.mark.e2e
@pytest.mark.parametrize("kind", ["numpy", "qutip", "dynamiqs", "kernel"])
def test_traced_prefactor_keeps_the_entry_and_derivative_of_a_callback(kind: str) -> None:
    """At one ns on resonance, <01|U|10> = −i sin(2πg) for either direction of exchange."""
    import dynamiqs as dq

    matrix = np.zeros((4, 4), dtype=complex)
    matrix[1, 2] = matrix[2, 1] = 1
    operator = {
        "numpy": matrix,
        "qutip": qutip.Qobj(matrix, dims=[[2, 2], [2, 2]]),
        "dynamiqs": dq.asqarray(matrix, dims=(2, 2)),
        "kernel": ArrayAlgebra().from_array(matrix, dims=[2, 2]),
    }[kind]

    def amplitudes(g):
        a, b = (Resonator(freq=1.0, levels=2, label=label) for label in "ab")
        coupling = Coupling(a, b, g=g, interaction=lambda *_: operator)
        chip = Chip([a, b], [coupling], backend="dynamiqs", basis="native", frame="lab", approximation=Exact())
        result = QuantumSequence(chip).propagator(tlist=[0.0, 1.0], options={"method": dq.method.Expm()})
        return result.matrix[jnp.array([1, 2]), jnp.array([2, 1])]

    evaluate = jax.jit(lambda g: jax.jvp(amplitudes, (g,), (1.0,)))
    for g in (0.0, 0.125):
        value, derivative = evaluate(g)
        expected = -1j * np.sin(TWO_PI * g)
        np.testing.assert_allclose(amplitudes(g), expected, rtol=0, atol=1e-13)
        np.testing.assert_allclose(value, expected, rtol=0, atol=1e-13)
        np.testing.assert_allclose(derivative, -1j * TWO_PI * np.cos(TWO_PI * g), rtol=0, atol=1e-13)


def converted(problem: Any) -> dict[str, Any]:
    """Encode the frame and the Hamiltonian terms of a problem as the solver backend converts them."""
    model, backend = problem.engine_result, problem.backend
    frame = model.resolved_frame
    return {
        "dims": list(model.dims),
        "frame_mode": frame.mode,
        "frame_frequencies": {label: references._scalar(value) for label, value in frame.frequencies.items()},
        "static_terms": [{"origin": term.origin, "coefficient": references._scalar(term.coefficient),
                          "operator": references.matrix(dense(backend, term.operator))}
                         for term in model.static_terms],
        "dynamic_terms": [{"origin": term.origin, "tag": term.tag,
                           "operator": references.matrix(dense(backend, term.operator)),
                           "coefficient": references._samples(term.time_dependence.signal)}
                          for term in model.dynamic_terms],
    }


PULSE_CHIPS = {
    "transmon_resonator": (references.transmon_resonator, "xy"),
    "two_transmons": (references.two_transmons, "xy1"),
    "charge_transmon": (references.charge_transmon, "xy"),
}


@pytest.mark.validation
@pytest.mark.filterwarnings("ignore::quchip.AutoChoiceWarning")
@pytest.mark.filterwarnings("ignore::quchip.AccuracyWarning")
@pytest.mark.parametrize("name", sorted(PULSE_CHIPS))
@pytest.mark.parametrize("backend", BACKENDS)
def test_converted_pulse_model_equals_the_stored_reference(name: str, backend: str) -> None:
    """In the lab and rotating frames, with RWA and Exact, the converted terms equal the stored ones to 1e-10 scale."""
    stored = references.load_references()[f"{name}/pulse_resolve"]
    build, line = PULSE_CHIPS[name]
    for frame_name, frame in references.FRAMES.items():
        for approximation_name, approximation in references.APPROXIMATIONS.items():
            chip = build(backend=backend)
            sequence = QuantumSequence(chip)
            sequence.schedule(line, envelope=Gaussian(duration=30.0, sigmas=3.0, amplitude=0.02))
            problem = sequence.build_problem(tlist=np.array([0.0, 30.0]), frame=frame,
                                             approximation=approximation())
            computed = converted(problem)
            reference = {key: stored[f"{frame_name}/{approximation_name}"][key] for key in computed}
            assert_matches(computed, reference, f"{name}/{frame_name}/{approximation_name}")


@pytest.mark.e2e
@pytest.mark.parametrize("backend", BACKENDS)
def test_cutoff_solver_receives_the_projected_hamiltonian_and_observable(backend: str) -> None:
    """Under ExcitationCutoff(1), K = P K_full P on the 3 kept labels to 1e-12, and a a^dag has 2 on |10>."""
    chip = references.cutoff_pair(backend=backend)
    assert isinstance(chip.approximation, RWA)
    a = chip["a"]
    lowering = a.lowering_operator()
    problem = QuantumSequence(chip).build_problem(tlist=np.array([0.0, 1.0]), frame="lab",
                                                  e_ops={"a": lowering @ lowering.dag()})
    levels = [tuple(int(n) for n in row) for row in problem.engine_result.excitation_space.levels]
    assert sorted(levels) == [(0, 0), (0, 1), (1, 0)]
    keep = [3 * first + second for first, second in levels]
    lower_a, lower_b = np.kron(ladder(3), np.eye(3)), np.kron(np.eye(3), ladder(3))
    number_a, number_b = lower_a.T @ lower_a, lower_b.T @ lower_b
    identity = np.eye(9)
    full = TWO_PI * (5.0 * number_a - 0.125 * number_a @ (number_a - identity)
                     + 5.2 * number_b - 0.125 * number_b @ (number_b - identity)
                     + 0.01 * (lower_a.T @ lower_b + lower_a @ lower_b.T))
    np.testing.assert_allclose(rhs_at(problem, 0.0), full[np.ix_(keep, keep)], rtol=0, atol=1e-12)
    # The full product a a^dag reaches |20>, which the cutoff drops; its projection keeps <10|a a^dag|10> = 2.
    (observable,) = problem.e_ops
    received = np.asarray(problem.backend.to_array(observable), dtype=complex)
    expected = (lower_a @ lower_a.T)[np.ix_(keep, keep)]
    np.testing.assert_allclose(received, expected, rtol=0, atol=1e-12)
    assert received[levels.index((1, 0)), levels.index((1, 0))] == pytest.approx(2.0, abs=1e-12)


@pytest.mark.e2e
@pytest.mark.parametrize("backend", BACKENDS)
def test_reduced_chip_solver_receives_the_terms_of_its_own_resolve(backend: str) -> None:
    """After eliminate() of the bus, the converted static and collapse terms equal reduced.resolve() to 1e-12."""
    q1 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q1")
    q2 = DuffingTransmon(freq=5.3, anharmonicity=-0.22, levels=3, label="q2")
    bus = Resonator(freq=6.5, levels=3, label="bus", T1=100.0)
    couplings = [Capacitive(q1, bus, g=0.06, label="g1"), Capacitive(q2, bus, g=0.05, label="g2")]
    reduced = eliminate(Chip([q1, q2, bus], couplings, backend=backend), "bus").chip
    # The retained bus channel acts on both transmons, so it needs one frame frequency for both.
    for frame in ("lab", 5.0):
        problem = QuantumSequence(reduced).build_problem(tlist=np.array([0.0, 1.0]), frame=frame,
                                                         approximation=RWA(), initial_state=mixed(backend, [3, 3]))
        model, own = problem.engine_result, reduced.resolve(frame=frame, approximation=RWA())
        assert model.dims == own.dims == (3, 3)
        assert len(model.static_terms) == len(own.static_terms) >= 1
        for term, wanted in zip(model.static_terms, own.static_terms):
            assert term.origin == wanted.origin and complex(term.coefficient) == complex(wanted.coefficient)
            np.testing.assert_allclose(dense(problem.backend, term.operator), wanted.operator.to_dense(),
                                       rtol=0, atol=1e-12)
        assert len(model.collapse_terms) == len(own.collapse_terms) == 1
        for term, wanted in zip(model.collapse_terms, own.collapse_terms):
            assert (term.source, term.channel, term.phase) == (wanted.source, wanted.channel, wanted.phase)
            assert float(term.rate) == pytest.approx(float(wanted.rate), abs=1e-12)
            np.testing.assert_allclose(dense(problem.backend, term.operator), wanted.operator.to_dense(),
                                       rtol=0, atol=1e-12)


@pytest.mark.e2e
@pytest.mark.parametrize("backend", BACKENDS)
def test_flux_pulse_shifts_the_number_term_only_while_it_lasts(backend: str) -> None:
    """A -0.2 GHz flux square from 2 to 5 ns gives K(3.5) - K(1) = -0.4 pi N and K(6) - K(1) = 0, to 1e-12."""
    coupler = FluxTunableTransmon(freq=6.0, anharmonicity=-0.25, levels=3, label="c")
    chip = Chip([coupler], frame="lab", backend=backend)
    chip.wire(FluxDrive(coupler, label="z"))
    sequence = QuantumSequence(chip)
    sequence.schedule("z", envelope=Square(duration=3.0, amplitude=-0.2), start_time=2.0)
    problem = sequence.build_problem(tlist=np.linspace(0.0, 7.0, 8), initial_state=mixed(backend, [3]))
    number = np.diag([0.0, 1.0, 2.0])
    before = rhs_at(problem, 1.0)
    np.testing.assert_allclose(rhs_at(problem, 3.5) - before, -0.4 * np.pi * number, rtol=0, atol=1e-12)
    np.testing.assert_allclose(rhs_at(problem, 6.0) - before, np.zeros((3, 3)), rtol=0, atol=1e-12)


@pytest.mark.e2e
@pytest.mark.parametrize("backend", BACKENDS)
def test_cascade_through_a_phase_shifter_reaches_the_solver(backend: str) -> None:
    """With z = exp(0.7i): S = z, sqrt(rate) C = L_b + z L_a, and K_network = (L_b^dag z L_a - h.c.)/(2i), to 1e-12."""
    a, b = Resonator(freq=5.0, levels=3, label="a"), Resonator(freq=5.4, levels=3, label="b")
    network = PortNetwork(label="line")
    port_a = network.port("a_port", target=a, rate=0.04)
    port_b = network.port("b_port", target=b, rate=0.03)
    shifter = network.phase_shift("shifter", phase=0.7)
    network.cascade(port_a, shifter, port_b)
    network.expose("feedline", input=port_a.input, output=port_b.output)
    chip = Chip([a, b], port_network=network, frame=5.2, backend=backend)
    problem = QuantumSequence(chip).build_problem(tlist=np.array([0.0, 1.0]), initial_state=mixed(backend, [3, 3]))
    model = problem.engine_result
    z = np.exp(0.7j)
    jump_a = np.sqrt(0.04) * np.kron(ladder(3), np.eye(3))
    jump_b = np.sqrt(0.03) * np.kron(np.eye(3), ladder(3))
    np.testing.assert_allclose(np.asarray(model.slh.S, dtype=complex), [[z]], rtol=0, atol=1e-12)
    (collapse,) = model.collapse_terms
    phase = 1.0 if collapse.phase is None else np.exp(1j * float(collapse.phase))
    jump = np.sqrt(float(collapse.rate)) * phase * dense(problem.backend, collapse.operator)
    np.testing.assert_allclose(jump, jump_b + z * jump_a, rtol=0, atol=1e-12)
    (term,) = [term for term in model.static_terms if term.origin == "network"]
    exchange = jump_b.conj().T @ (z * jump_a)
    np.testing.assert_allclose(complex(term.coefficient) * dense(problem.backend, term.operator),
                               (exchange - exchange.conj().T) / 2j, rtol=0, atol=1e-12)


def options_for(backend: str) -> dict[str, Any]:
    """Return integrator options with rtol 1e-12 and atol 1e-14."""
    if backend == "dynamiqs":
        import dynamiqs

        return {"method": dynamiqs.method.Dopri8(rtol=1e-12, atol=1e-14)}
    return {"method": "vern9", "rtol": 1e-12, "atol": 1e-14}


@pytest.mark.validation
@pytest.mark.parametrize("backend", BACKENDS)
def test_partitioned_solve_equals_the_joint_solve(backend: str) -> None:
    """From |100> with g = 0.025 between a and c, both solves give rho equal to 1e-8 and P(|001>) = 1/2 at 5 ns."""
    a, b, c = (Resonator(freq=freq, levels=2, label=label) for freq, label in ((5.0, "a"), (6.0, "b"), (5.0, "c")))
    chip = Chip([a, b, c], [Capacitive(a, c, g=0.025, label="ac")], frame="lab", approximation=RWA(),
                backend=backend)
    assert len(chip.partition()) == 2
    sequence = QuantumSequence(chip)
    solves = {}
    for partition in (True, False):
        result = sequence.simulate(tlist=np.array([0.0, 5.0]), initial_state=chip.bare_state(a=1), states="final",
                                   dissipation=False, partition=partition, options=options_for(backend))
        state = np.asarray(chip.backend.to_array(result.final_state), dtype=complex)
        solves[partition] = state @ state.conj().T if state.shape[1] == 1 else state
    np.testing.assert_allclose(solves[True], solves[False], rtol=0, atol=1e-8)
    for rho in solves.values():
        assert rho[1, 1].real == pytest.approx(np.sin(TWO_PI * 0.025 * 5.0) ** 2, abs=1e-8)
        assert rho[1, 1].real == pytest.approx(0.5, abs=1e-8)


@pytest.mark.e2e
@pytest.mark.parametrize("backend", BACKENDS)
def test_cutoff_steady_state_is_the_unique_vacuum_of_the_received_generator(backend: str) -> None:
    """With T1 = 20 and 40 ns, the steady state is |00> to 1e-12, and L(|10><10|) equals the NumPy one to 1e-12."""
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="a", T1=20.0)
    b = DuffingTransmon(freq=5.2, anharmonicity=-0.25, levels=3, label="b", T1=40.0)
    chip = Chip([a, b], [Capacitive(a, b, g=0.01, label="g")], space=ExcitationCutoff(1), backend=backend)
    steady = np.asarray(chip.backend.to_array(chip.steadystate().state), dtype=complex)
    problem = build_steadystate_problem(chip)
    model, solver = problem.engine_result, problem.backend
    levels = [tuple(int(n) for n in row) for row in model.excitation_space.levels]
    assert model.resolved_frame.mode == "lab" and sorted(levels) == [(0, 0), (0, 1), (1, 0)]
    vacuum = np.zeros((3, 3))
    vacuum[levels.index((0, 0)), levels.index((0, 0))] = 1.0
    np.testing.assert_allclose(steady, vacuum, rtol=0, atol=1e-12)
    keep = [3 * first + second for first, second in levels]
    lower_a, lower_b = np.kron(ladder(3), np.eye(3)), np.kron(np.eye(3), ladder(3))
    number_a, number_b = lower_a.T @ lower_a, lower_b.T @ lower_b
    window = np.ix_(keep, keep)
    hamiltonian = TWO_PI * (5.0 * number_a + 5.2 * number_b + 0.01 * (lower_a.T @ lower_b + lower_a @ lower_b.T))
    expected_terms = (hamiltonian[window], [(1 / 20.0, lower_a[window]), (1 / 40.0, lower_b[window])])
    received_terms = (sum(complex(term.coefficient) * dense(solver, term.operator) for term in model.static_terms),
                      [(float(term.rate), dense(solver, term.operator)) for term in model.collapse_terms])

    def generator(terms: tuple[np.ndarray, list[tuple[float, np.ndarray]]], rho: np.ndarray) -> np.ndarray:
        hamiltonian, jumps = terms
        out = -1j * (hamiltonian @ rho - rho @ hamiltonian)
        for rate, jump in jumps:
            decay = jump.conj().T @ jump
            out += rate * (jump @ rho @ jump.conj().T - 0.5 * (decay @ rho + rho @ decay))
        return out

    excited = np.zeros((3, 3), dtype=complex)
    excited[levels.index((1, 0)), levels.index((1, 0))] = 1.0
    np.testing.assert_allclose(generator(received_terms, excited), generator(expected_terms, excited),
                               rtol=0, atol=1e-12)
    # The vacuum is unique: the 9 x 9 generator of the expected terms has a one-dimensional kernel.
    basis = [np.eye(9)[index].reshape(3, 3) for index in range(9)]
    liouvillian = np.stack([generator(expected_terms, unit).reshape(-1) for unit in basis], axis=1)
    assert np.linalg.matrix_rank(liouvillian, tol=1e-10) == 8


@pytest.mark.validation
def test_batch_of_coupling_values_reuses_one_compiled_solve() -> None:
    """|<01|psi>|^2 = sin^2(2 pi g 5 ns) to 1e-9 for g = 0, 0.013, 0.025 in one compiled batch, reused when permuted."""
    import dynamiqs

    a, b = Resonator(freq=5.0, levels=2, label="a"), Resonator(freq=5.0, levels=2, label="b")
    chip = Chip([a, b], [Capacitive(a, b, g=0.01, label="ab")], frame=5.0, approximation=RWA(), backend="dynamiqs")
    sequence = QuantumSequence(chip)
    target = np.asarray(chip.bare_state(a=0, b=1), dtype=complex).reshape(-1)

    def amplitude(result: Any) -> complex:
        return complex(np.vdot(target, np.asarray(chip.backend.to_array(result.final_state)).reshape(-1)))

    def solve(values: tuple[float, ...]) -> Any:
        problems = [sequence.with_params({"ab.g": value}).build_problem(
            tlist=np.array([0.0, 5.0]), initial_state=chip.bare_state(a=1, b=0), states="final", dissipation=False,
            options={"method": dynamiqs.method.Expm()}) for value in values]
        return problems[0].backend, solve_many(problems, progress=False)

    cache = chip.backend._get_jit_solve_cache()
    cache.clear()
    backend, results = solve((0.0, 0.013, 0.025))
    assert backend is chip.backend
    # The three points share one operator skeleton, so they run as one compiled batch.
    sizes = (len(cache), [function._cache_size() for function in cache.values()])
    assert sizes == (1, [1]) and next(iter(cache))[0] == "batch"
    for value, result in zip((0.0, 0.013, 0.025), results):
        assert abs(amplitude(result)) ** 2 == pytest.approx(np.sin(TWO_PI * value * 5.0) ** 2, abs=1e-9)
    assert amplitude(results[2]) == pytest.approx(-1j / np.sqrt(2), abs=1e-9)
    _, permuted = solve((0.025, 0.0, 0.013))
    assert (len(cache), [function._cache_size() for function in cache.values()]) == sizes
    for value, result in zip((0.025, 0.0, 0.013), permuted):
        assert abs(amplitude(result)) ** 2 == pytest.approx(np.sin(TWO_PI * value * 5.0) ** 2, abs=1e-9)


@pytest.mark.e2e
def test_qutip_receives_csr_qobjs_from_a_concrete_jax_coupling() -> None:
    """With g = jnp.asarray(0.01), every converted operator is a CSR Qobj and K equals the float-0.01 K exactly."""
    def problem_for(g: Any) -> Any:
        q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q", T1=50.0)
        r = Resonator(freq=6.0, levels=3, label="r")
        chip = Chip([q, r], [Capacitive(q, r, g=g, label="qr")], frame="lab", backend="qutip")
        return QuantumSequence(chip).build_problem(tlist=np.array([0.0, 1.0]), initial_state=mixed("qutip", [3, 3]))

    concrete, plain = problem_for(jnp.asarray(0.01)), problem_for(0.01)
    model = concrete.engine_result
    operators = [concrete.backend.from_canonical_operator(term.operator)
                 for term in (*model.static_terms, *model.dynamic_terms, *model.collapse_terms)]
    assert len(model.collapse_terms) == 1
    assert all(isinstance(operator, qutip.Qobj) and type(operator.data).__name__ == "CSR" for operator in operators)
    assert np.array_equal(rhs_at(concrete, 0.0), rhs_at(plain, 0.0))


@pytest.mark.e2e
@pytest.mark.filterwarnings("ignore::quchip.AutoChoiceWarning")
@pytest.mark.parametrize("backend", BACKENDS)
def test_eigenbasis_devices_reach_the_solver_as_one_diagonal_of_their_energies(backend: str) -> None:
    """The lab-frame static term of charge-basis transmons stores only its diagonal, the sum of the device energies."""
    def energies(E_C: float, E_J: float, n_g: float) -> np.ndarray:
        charge = np.arange(11) - 5
        matrix = np.diag(4 * E_C * (charge - n_g) ** 2) - 0.5 * E_J * (np.eye(11, k=1) + np.eye(11, k=-1))
        return np.linalg.eigvalsh(matrix)[:3]

    a = ChargeBasisTransmon(E_C=0.25, E_J=12.5, n_g=0.25, levels=3, num_basis=11, basis="eigen", label="a")
    b = ChargeBasisTransmon(E_C=0.22, E_J=13.3, n_g=0.0, levels=3, num_basis=11, basis="eigen", label="b")
    r = Resonator(freq=7.0, levels=3, label="r")
    chip = Chip([a, b, r], frame="lab", backend=backend)
    chip.wire(ChargeDrive(a, label="xy"))
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=Gaussian(duration=10.0, sigmas=3.0, amplitude=0.02))
    problem = sequence.build_problem(tlist=np.array([0.0, 1.0]))
    (term,) = problem.engine_result.static_terms
    received = problem.backend.from_canonical_operator(term.operator)
    if backend == "qutip":
        stored = received.data.as_scipy().tocoo()
        assert stored.nnz == 27 and np.array_equal(stored.row, stored.col)
    else:
        assert type(received.data).__name__ == "SparseDIADataArray" and tuple(received.data.offsets) == (0,)
    expected = np.add.outer(np.add.outer(energies(0.25, 12.5, 0.25), energies(0.22, 13.3, 0.0)), 7.0 * np.arange(3))
    matrix = dense(problem.backend, term.operator) / (term.coefficient * TWO_PI)
    assert np.array_equal(matrix, np.diag(np.diag(matrix)))
    assert np.max(np.abs(np.diag(matrix) - expected.reshape(-1))) < 1e-12


@pytest.mark.validation
@pytest.mark.parametrize(("levels", "arms"), [(2, 1), (6, 4)])
def test_sparse_transitions_keep_their_diagonals_at_the_solver(
    monkeypatch: pytest.MonkeyPatch, levels: int, arms: int,
) -> None:
    """The solver sees both directions of each transition even when the padded diagonals exceed the dense size."""
    import dynamiqs as dq
    import jax

    from quchip import Exact
    from quchip.backend.dynamiqs import DynamiqsBackend
    from quchip.declarative import DeviceModel, parameter

    class Star(DeviceModel):
        rate: float = parameter(default=0.125)

        def local_hamiltonian(self, op: Any, p: Any) -> Any:
            # a^(d-1) (a†)^(d-1) / (d-1)! projects onto |0>.
            vacuum = op.a
            for _ in range(levels - 2):
                vacuum = vacuum @ op.a
            for _ in range(levels - 1):
                vacuum = vacuum @ op.adag
            up = down = vacuum * (1 / math.factorial(levels - 1))
            transitions = []
            for k in range(1, arms + 1):
                up = (op.adag @ up) * (1 / math.sqrt(k))
                down = (down @ op.a) * (1 / math.sqrt(k))
                transitions.append(up + down)
            return p.rate * sum(transitions[1:], start=transitions[0])

    sesolve = dq.sesolve
    layouts = []

    def record(hamiltonian: Any, *args: Any, **kwargs: Any) -> Any:
        layouts.append(tuple(getattr(hamiltonian.data, "offsets", ())))
        return sesolve(hamiltonian, *args, **kwargs)

    monkeypatch.setattr(dq, "sesolve", record)
    ket = np.arange(1.0, levels + 1.0) ** 2
    ket /= np.linalg.norm(ket)

    def amplitude(rate: Any) -> Any:
        # This ket occupies every energy sector. A fresh solver traces each input layout.
        backend = DynamiqsBackend()
        chip = Chip([Star(rate=rate, levels=levels, label="q")], backend=backend, frame="lab")
        initial = backend.from_array(ket[:, None])
        result = QuantumSequence(chip).simulate(
            [0.0, 1.0], initial_state=initial, approximation=Exact(), options={"method": dq.method.Expm()}
        )
        return jnp.imag(backend.to_array(result.final_state)[1, 0])

    # Only |0> and the normalized sum of its neighbors mix, at rate sqrt(arms) times the edge rate.
    offsets = tuple(k for k in range(-arms, arms + 1) if k)
    angle = TWO_PI * 0.0625 * math.sqrt(arms)
    expected = -ket[0] * math.sin(angle) / math.sqrt(arms)
    slope = -TWO_PI * ket[0] * math.cos(angle)
    assert float(amplitude(0.0625)) == pytest.approx(expected, rel=0, abs=1e-12)
    assert layouts and set(layouts) == {offsets}
    layouts.clear()
    value, derivative = jax.jit(jax.value_and_grad(amplitude))(0.0625)
    assert layouts and set(layouts) == {offsets}
    np.testing.assert_allclose([value, derivative], [expected, slope], rtol=0, atol=1e-12)
