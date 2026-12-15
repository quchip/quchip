"""Compare the converted models of both solvers with the kernel terms."""

from __future__ import annotations

import gc

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import qutip

from quchip import (
    RWA,
    Capacitive,
    ChargeDrive,
    Chip,
    Coupling,
    DuffingTransmon,
    Exact,
    QuantumSequence,
    Resonator,
    eliminate,
    eliminate_spectators,
)
from quchip.algebra import ArrayOperator
from quchip.backend import coerce_backend, reset_default_backend, set_default_backend
from quchip.control.envelopes import Gaussian
from quchip.dynamics.steady_state import build_steadystate_problem
from tools import write_refactor_references as references

pytest.importorskip("dynamiqs")
pytestmark = pytest.mark.optional_backend

TIMES = (0.0, 3.7, 9.0)
RHS_STORAGE = {"qutip": "CSR", "dynamiqs": "SparseDIADataArray"}


def _pair(**options: object) -> tuple[Chip, QuantumSequence]:
    """A lossy transmon and a lossy resonator in one shared frame, with one Gaussian pulse."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q", T1=1000.0, thermal_occupation=0.05)
    r = Resonator(freq=7.0, levels=4, label="r", T1=100.0)
    chip = Chip([q, r], [Capacitive(q, r, g=0.08, label="qr")], frame=4.9, **options)
    chip.wire(ChargeDrive(q, label="xy"))
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=Gaussian(duration=10.0, sigmas=3.0, amplitude=0.02), freq=4.99)
    return chip, sequence


def _number(value) -> np.ndarray:
    return np.asarray(0.0 if value is None else value)


def _terms(resolved) -> dict[str, list]:
    """Return every number of a resolved model: operators, coefficients, envelopes, rates, phases and frame."""
    return {
        "static": [(np.asarray(t.operator.to_dense()), np.asarray(t.coefficient)) for t in resolved.static_terms],
        "dynamic": [(np.asarray(t.operator.to_dense()),
                     np.asarray([t.time_dependence.signal.evaluate(time, xp=np) for time in TIMES]))
                    for t in resolved.dynamic_terms],
        "channels": [(np.asarray(c.coupling.to_dense()), _number(c.collapse.rate), _number(c.collapse.phase),
                      _number(c.collapse.frame_frequency)) for c in resolved.slh.channels],
        "scattering": [(np.asarray(resolved.slh.S, dtype=complex),)],
        "frame": [tuple(np.asarray(value) for value in resolved.resolved_frame.frequencies.values())],
    }


def _largest_difference(first, second) -> float:
    one, two = _terms(first), _terms(second)
    assert {key: len(value) for key, value in one.items()} == {key: len(value) for key, value in two.items()}
    differences = (np.abs(a - b) for key in one for x, y in zip(one[key], two[key]) for a, b in zip(x, y))
    return max((float(np.max(difference)) for difference in differences if difference.size), default=0.0)


def _layouts(resolved) -> set[str]:
    operators = [term.operator for term in resolved.static_terms + resolved.dynamic_terms + resolved.collapse_terms]
    return {operator.layout for operator in operators}


@pytest.mark.unit
def test_chip_backend_follows_the_call_the_chip_the_selected_default_and_qutip() -> None:
    """An explicit solver overrides the chip and process defaults for one call."""
    qutip, dynamiqs = coerce_backend("qutip"), coerce_backend("dynamiqs")
    plain, _ = _pair()
    on_dynamiqs, _ = _pair(backend="dynamiqs")
    assert plain.backend is qutip
    assert on_dynamiqs.backend is dynamiqs
    try:
        set_default_backend("dynamiqs")
        assert plain.backend is dynamiqs
        assert _pair(backend="qutip")[0].backend is qutip
    finally:
        reset_default_backend()
    _, sequence = _pair(backend="dynamiqs")
    result = sequence.simulate([0.0, 0.1], backend="qutip")
    assert result._backend is qutip and sequence._chip.backend is dynamiqs


def _check_conversion(model, solver) -> None:
    """Read the actual solver matrices for all terms and port couplings, preserving small entries."""
    operators = [t.operator for t in (*model.static_terms, *model.dynamic_terms, *model.collapse_terms)]
    operators.extend(channel.coupling for channel in model.slh.channels)
    for operator in operators:
        native = solver.from_canonical_operator(operator)
        assert tuple(native.shape) == operator.shape
        np.testing.assert_array_equal(solver.to_array(native), operator.to_dense())


@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_driven_hamiltonian_export_uses_the_resolved_frame_and_signal(backend: str) -> None:
    """The exported H/h contains both pulse quadratures in the selected frame at the requested time."""
    chip, sequence = _pair(backend=backend)
    model = sequence.resolve()
    expression = sequence.hamiltonian()
    for t in TIMES:
        total = sum(term.coefficient * term.operator.to_dense() for term in model.static_terms)
        for term in model.dynamic_terms:
            total = total + term.time_dependence.signal.evaluate(t, xp=np) * term.operator.to_dense()
        native = expression.to_backend(backend, t=t)
        assert type(native.data).__name__ == RHS_STORAGE[backend]
        # Each term crosses the 2π boundary once. Compare on the scale of each entry.
        np.testing.assert_allclose(chip.backend.to_array(native), total / (2 * np.pi), rtol=1e-13, atol=0.)


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_kernel_model_converts_to_the_solver_layout(backend: str) -> None:
    """The pulse and idle models both convert term by term to CSR or DIA."""
    chip, sequence = _pair(backend=backend)
    for model in (chip.resolve(), sequence.resolve()):
        assert _layouts(model) == {"csr"}
        _check_conversion(model, chip.backend)
        for term in (*model.static_terms, *model.dynamic_terms, *model.collapse_terms):
            native = chip.backend.from_canonical_operator(term.operator)
            assert type(native.data).__name__ == RHS_STORAGE[backend]
            assert isinstance(term.operator.values, np.ndarray)


@pytest.mark.e2e
@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_solver_receives_the_kernel_model_in_its_own_layout(backend: str) -> None:
    """After chip.resolve(), a pulse and a steady-state problem hold the kernel's model, and the solver its layout."""
    tlist = np.linspace(0.0, 10.0, 11)
    fresh_chip, fresh_sequence = _pair(backend=backend)
    reference = fresh_sequence.build_problem(tlist=tlist)
    fresh_stationary = build_steadystate_problem(fresh_chip)
    chip, sequence = _pair(backend=backend)
    own = chip.resolve()
    problem = sequence.build_problem(tlist=tlist)
    stationary = build_steadystate_problem(chip)
    assert _layouts(own) == {"csr"}
    assert type(problem.backend) is type(coerce_backend(backend)) and stationary.backend is problem.backend
    for model in (problem.engine_result, stationary.engine_result, reference.engine_result):
        assert _layouts(model) == {"csr"}
        converted = [problem.backend.from_canonical_operator(term.operator) for term in model.static_terms]
        assert {type(operator.data).__name__ for operator in converted} == {RHS_STORAGE[backend]}
    assert _largest_difference(problem.engine_result, reference.engine_result) == 0.0
    assert _largest_difference(stationary.engine_result, fresh_stationary.engine_result) == 0.0
    assert _largest_difference(stationary.engine_result, own) < 1e-13
    prepared = problem.backend.prepare_hamiltonian(problem.engine_result, problem.tlist).rhs
    expected = reference.backend.prepare_hamiltonian(reference.engine_result, reference.tlist).rhs
    for time in TIMES:
        value, wanted = prepared(time), expected(time)
        assert type(getattr(value, "data", value)).__name__ == RHS_STORAGE[backend]
        np.testing.assert_array_equal(problem.backend.to_array(value), reference.backend.to_array(wanted))
    assert _layouts(chip.resolve()) == {"csr"}


@pytest.mark.e2e
@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_prepared_problem_keeps_its_solver_after_a_change_of_default(backend: str) -> None:
    """For T1 = 50 ns an initially excited resonator has population exp(−1/50) at 1 ns."""
    from quchip.dynamics.solve import solve_problem

    a = Resonator(freq=5.0, levels=2, label="a", T1=50.0)
    chip = Chip([a], approximation=Exact(), frame="lab")
    try:
        set_default_backend(backend)
        problem = QuantumSequence(chip).build_problem(tlist=[0.0, 1.0], initial_state=chip.bare_state(a=1))
        before = solve_problem(problem)
        set_default_backend("qutip" if backend == "dynamiqs" else "dynamiqs")
        after = solve_problem(problem)
    finally:
        reset_default_backend()
    assert before._backend is after._backend is coerce_backend(backend)
    assert before.final_population("a", 1) == pytest.approx(np.exp(-1 / 50), abs=1e-7)
    np.testing.assert_array_equal(
        before._backend.to_array(before.final_state), after._backend.to_array(after.final_state))


@pytest.mark.e2e
@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_solve_accepts_the_kernel_objects_that_a_chip_hands_out(backend: str) -> None:
    """simulate() with a handed-out ket and handed-out observables equals the solve with the solver's own objects."""
    chip, sequence = _pair(backend=backend)
    q, solver, tlist = chip["q"], coerce_backend(backend), np.linspace(0.0, 10.0, 5)
    kets = {"state": chip.state({"q": 1}), "bare_state": chip.bare_state(q=1), "dress": chip.dress().eigenstates[2]}
    observables = [q.lowering_operator(), q.basis_state(1) @ q.basis_state(1).dag()]
    assert all(isinstance(value, ArrayOperator) for value in (*kets.values(), *observables))
    native = [solver.from_array(np.asarray(operator), dims=[[3], [3]]) for operator in observables]
    populations = {}
    for name, ket in kets.items():
        ours = sequence.simulate(tlist=tlist, initial_state=ket, e_ops={"q": observables})
        own = solver.from_array(np.asarray(ket), dims=[[3, 4], [1, 1]])
        reference = sequence.simulate(tlist=tlist, initial_state=own, e_ops={"q": native})
        assert type(ours.final_state) is type(reference.final_state) and not isinstance(ours.final_state, ArrayOperator)
        for index in range(2):
            np.testing.assert_allclose(np.asarray(ours.expect("q", index=index)),
                                       np.asarray(reference.expect("q", index=index)), atol=1e-10, err_msg=name)
        np.testing.assert_allclose(np.asarray(ours.overlap(ket)), np.asarray(reference.overlap(own)), atol=1e-10)
        populations[name] = np.asarray(ours.expect("q", index=1))[0]
    assert populations["bare_state"] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.e2e
def test_solve_on_qutip_hands_kernel_operators_to_a_callback_coupling() -> None:
    """A callback that multiplies two operators with * raises in simulate() on QuTiP, with the message that names @."""
    a = Resonator(freq=5.0, levels=2, label="a", T1=50.0)
    b = Resonator(freq=6.0, levels=2, label="b", T1=50.0)
    a.reference_freq, b.reference_freq = 5.0, 6.0

    def interaction(first, second, algebra):
        # The product of two Qobj is their matrix product. An ArrayOperator raises for it.
        return algebra.tensor(algebra.dag(first.lowering_operator()) * first.lowering_operator(), algebra.identity(2))

    chip = Chip([a, b], [Coupling(a, b, g=0.1, interaction=interaction, label="ab")], approximation=Exact())
    with pytest.raises(TypeError, match=r"The product a \* b of two operators is not defined.*Write a @ b"):
        QuantumSequence(chip).simulate(tlist=np.array([0.0, 1.0]), initial_state=qutip.basis([2, 2], [1, 0]),
                                       frame="lab", e_ops={"a": "n"})


@pytest.mark.e2e
@pytest.mark.parametrize("options", [{}, {"backend": "qutip"}, {"backend": "dynamiqs"}],
                         ids=["none", "qutip", "dynamiqs"])
def test_matrix_with_no_backend_argument_is_differentiable_on_every_chip(options: dict) -> None:
    """d/df_q of <10|H|10> is 1 through hamiltonian().matrix() and unresolved_hamiltonian().matrix()."""
    def element(freq, call):
        q = DuffingTransmon(freq=freq, anharmonicity=-0.25, levels=3, label="q")
        r = Resonator(freq=7.0, levels=4, label="r")
        chip = Chip([q, r], [Capacitive(q, r, g=0.08, label="qr")], approximation=Exact(), frame="lab", **options)
        return jnp.real(call(chip).matrix()[4, 4])

    for call in (Chip.hamiltonian, Chip.unresolved_hamiltonian):
        assert float(jax.grad(element)(5.0, call)) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.e2e
def test_matrix_with_no_backend_argument_is_a_numpy_array_under_every_default() -> None:
    """.matrix() returns a NumPy array, also after set_default_backend("dynamiqs") and inside jax.jit."""
    chip, _ = _pair()
    numbers = chip.hamiltonian().matrix()
    assert isinstance(numbers, np.ndarray)
    try:
        set_default_backend("dynamiqs")
        selected = chip.hamiltonian().matrix()
        inside = jax.jit(lambda x: (kept.append(chip.hamiltonian().matrix()), x)[1])
        kept: list = []
        inside(1.0)
    finally:
        reset_default_backend()
    assert isinstance(selected, np.ndarray) and isinstance(kept[0], np.ndarray)
    np.testing.assert_array_equal(np.asarray(selected), numbers)
    np.testing.assert_array_equal(np.asarray(kept[0]), numbers)
    assert isinstance(chip.hamiltonian().matrix(), np.ndarray)


@pytest.mark.e2e
def test_results_hold_kernel_objects_under_every_default() -> None:
    """A reduction map and a DressedResult return kernel objects before and after dynamiqs becomes the default."""
    chip, _ = _pair()
    mapping, state = eliminate(chip, "r").mapping, chip.state({"q": 1})
    used_map, used_state = eliminate(chip, "r").mapping, chip.state({"q": 1})
    assert type(used_map.project_state(used_state)).__name__ == "ArrayOperator"
    dressed, resolved_dressed = chip.dress(), chip.resolve().dress()
    # A chain of eliminations with one step, and one with no step, whose map is the identity.
    one = Chip([Resonator(freq=5.0, levels=2, label="a")], approximation=Exact())
    chain, no_step, one_state = eliminate_spectators(chip, ["q"]), eliminate_spectators(one, ["a"]), one.bare_state(a=1)
    assert chain.eliminated_labels == ("r",) and no_step.steps == ()
    try:
        set_default_backend("dynamiqs")
        kinds = [type(value).__name__ for value in (
            mapping.project_state(state), used_map.project_state(used_state),
            dressed.eigenstates[0], resolved_dressed.eigenstates[0],
            chain.mapping.project_state(state), no_step.mapping.lift_state(one_state))]
        selected = chip.dress()
        selected_map = eliminate(chip, "r").mapping
        selected_no_step = eliminate_spectators(one, ["a"])
    finally:
        reset_default_backend()
    assert kinds == ["ArrayOperator"] * 6
    assert type(selected.eigenstates[0]).__name__ == "ArrayOperator"
    assert type(selected_map.project_state(state)).__name__ == "ArrayOperator"
    assert type(selected_no_step.mapping.lift_state(one_state)).__name__ == "ArrayOperator"


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_dress_of_a_kernel_model_returns_kernel_kets(backend: str) -> None:
    """Dressing a resolved sequence or a prepared problem returns the same kernel kets."""
    ket = "ArrayOperator"
    chip, sequence = _pair(backend=backend)
    on_kernel = sequence.resolve()
    native = sequence.build_problem(tlist=TIMES).engine_result
    _check_conversion(native, chip.backend)
    for time in (2.0, 5.0):
        ours, theirs = on_kernel.dress(at_time=time), native.dress(at_time=time)
        assert all(isinstance(state, ArrayOperator) for state in (*ours.eigenstates, *theirs.eigenstates))
        assert ours.state_map == theirs.state_map
        np.testing.assert_allclose(np.asarray(ours.eigenvalues), np.asarray(theirs.eigenvalues), atol=1e-11)
        wanted = np.linalg.eigvalsh(np.asarray(on_kernel.hamiltonian().matrix(t=time)))
        np.testing.assert_allclose(np.sort(np.asarray(ours.eigenvalues)), wanted, atol=1e-11)
    assert type(chip.resolve().dress().eigenstates[0]).__name__ == ket
    del chip, sequence
    gc.collect()
    assert type(on_kernel.dress(at_time=2.0).eigenstates[0]).__name__ == ket


REFERENCE_CHIPS = {
    "transmon_resonator": (references.transmon_resonator, references.FRAMES),
    "two_transmons": (references.two_transmons, references.FRAMES),
    "charge_transmon": (references.charge_transmon, references.FRAMES),
    "ported_resonator": (references.ported_resonator, references.FRAMES),
    "phase_shifted_port": (lambda **options: references.ported_resonator(phase_shifted=True, **options),
                           references.FRAMES),
    "bus_pair": (references.bus_pair, references.FRAMES),
    "cutoff_pair": (references.cutoff_pair, references.FRAMES),
    "feedline": (references.feedline, {"lab": "lab", "common": 7.1}),
    "symmetric_pair": (lambda **options: references.identical_pair(coupled=True, **options), references.FRAMES),
    "resonator_ring": (references.resonator_ring, references.FRAMES),
    "cascade_pair": (references.cascade_pair, {"lab": "lab", "common": 5.2}),
}


@pytest.mark.validation
@pytest.mark.parametrize("name", sorted(REFERENCE_CHIPS))
@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_reference_chip_matches_the_converted_sequence_model(name: str, backend: str) -> None:
    """In each frame, with RWA and Exact, the solver receives the matrices of chip.resolve() to 1e-12."""
    build, frames = REFERENCE_CHIPS[name]
    for frame in frames.values():
        for approximation in (RWA, Exact):
            chip = build(backend=backend)
            on_kernel = chip.resolve(frame=frame, approximation=approximation())
            native = QuantumSequence(build(backend=backend)).resolve(frame=frame, approximation=approximation())
            _check_conversion(native, chip.backend)
            assert on_kernel is not native and _layouts(on_kernel) <= {"csr", "dense"}
            assert on_kernel.dims == native.dims
            assert [term.reason for term in on_kernel.dropped_terms] == [term.reason for term in native.dropped_terms]
            dropped = [abs(complex(a.amplitude) - complex(b.amplitude))
                       for a, b in zip(on_kernel.dropped_terms, native.dropped_terms) if a.amplitude is not None]
            assert max(dropped, default=0.0) < 1e-12
            assert _largest_difference(on_kernel, native) < 1e-12
