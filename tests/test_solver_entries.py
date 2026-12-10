"""Every solve entry opens the scope of its solver, with its target and its backend by position or by keyword."""

from __future__ import annotations

import dataclasses
import inspect
from contextlib import contextmanager
from typing import Any, Callable

import numpy as np
import pytest

import quchip.algebra.context as context_module
import quchip.dynamics.sequence as sequence_module
import quchip.dynamics.solve as engine_module
import quchip.dynamics.problem as problem_module
import quchip.dynamics.steady_state as steady_module
from quchip import VNA, ChargeDrive, Chip, Exact, PortNetwork, QuantumSequence, Resonator
from quchip.algebra import algebra_context
from quchip.algebra.array import array_kernel
from quchip.algebra.context import solver_entries
from quchip.control.envelopes import Gaussian
from tools import write_refactor_references as references

TLIST = np.array([0.0, 4.0, 10.0])


def _sequence() -> QuantumSequence:
    """A driven two-level resonator with loss, on a chip with no backend."""
    a = Resonator(freq=5.0, levels=2, label="a", T1=50.0)
    chip = Chip([a], approximation=Exact(), frame=5.0)
    chip.wire(ChargeDrive(a, label="xy"))
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=Gaussian(duration=10.0, sigmas=3.0, amplitude=0.02), freq=5.0)
    return sequence


def _recorded(monkeypatch: pytest.MonkeyPatch, module: Any, name: str, run: Callable[[], Any]) -> dict[str, Any]:
    """Return the arguments, by parameter name, of the first call of an internal entry during *run*."""
    entry, calls = getattr(module, name), []

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(inspect.signature(entry).bind(*args, **kwargs).arguments)
        return entry(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(module, name, spy)
        run()
    return dict(calls[0])


# Each case returns the entry, its arguments by parameter name, and the name of the parameter that holds the
# backend of the call, if it has one. The target is the first argument.
def _engine_simulate(_: Any) -> tuple:
    sequence = _sequence()
    return engine_module.simulate, {"chip": sequence._chip, "drive_ops": sequence._materialize_drive_ops(),
                                    "tlist": TLIST}, None


def _solve_problem(_: Any) -> tuple:
    return engine_module.solve_problem, {"problem": _sequence().build_problem(tlist=TLIST)}, None


def _solve_batch(_: Any) -> tuple:
    return engine_module.solve_batch, {"batch": _sequence().build_batch(tlist=TLIST), "progress": False}, None


def _build_steadystate_problem(_: Any) -> tuple:
    return steady_module.build_steadystate_problem, {"chip": _sequence()._chip}, None


def _steadystate(_: Any) -> tuple:
    return steady_module.steadystate, {"chip": _sequence()._chip}, None


def _solve_steadystate_problem(_: Any) -> tuple:
    problem = steady_module.build_steadystate_problem(_sequence()._chip)
    return steady_module.solve_steadystate_problem, {"problem": problem}, None


def _vna(method: str, thermal_occupation: float = 0.0, **arguments: Any) -> Callable[[Any], tuple]:
    def case(_: Any) -> tuple:
        r = Resonator(freq=6.0, levels=4, label="r", T1=2000.0, thermal_occupation=thermal_occupation)
        network = PortNetwork(label="line")
        network.expose("feedline", at=network.port("coupler", target=r, rate=0.02))
        vna = VNA(Chip([r], port_network=network))
        values = {name: (vna.ports[0] if value == "port" else value) for name, value in arguments.items()}
        return getattr(VNA, method), {"self": vna, **values}, None

    return case


def _prepare_context(_: Any) -> tuple:
    sequence = _sequence()
    return problem_module.prepare_solve_problem_context, {
        "chip": sequence._chip, "tlist": TLIST, "drive_ops": sequence._materialize_drive_ops()}, None


def _batch_from_results(monkeypatch: pytest.MonkeyPatch) -> tuple:
    sequence = _sequence()
    arguments = _recorded(monkeypatch, sequence_module, "build_solve_batch_from_results",
                          lambda: sequence.build_batch(tlist=TLIST))
    return problem_module.build_solve_batch_from_results, arguments, None


def _build_solve_problem(_: Any) -> tuple:
    sequence = _sequence()
    return problem_module.build_solve_problem, {
        "chip": sequence._chip, "drive_ops": sequence._materialize_drive_ops(), "tlist": TLIST}, None


def _from_context(monkeypatch: pytest.MonkeyPatch) -> tuple:
    sequence = _sequence()
    arguments = _recorded(monkeypatch, problem_module, "_problem_from_context",
                          lambda: sequence.simulate(tlist=TLIST, partition=False))
    return problem_module._problem_from_context, arguments, None


def _backend_problems(_: Any) -> tuple:
    problem = _sequence().build_problem(tlist=TLIST)
    return problem_module._solve_backend_problems, {
        "problems": [problem], "backend": problem.backend, "progress": False}, "backend"


def _of_sequence(method: str, backend: bool = True, **arguments: Any) -> Callable[[Any], tuple]:
    def case(_: Any) -> tuple:
        named = {"self": _sequence(), **arguments}
        if backend:
            named["backend"] = "qutip"
        return getattr(QuantumSequence, method), named, "backend" if backend else None

    return case


CASES: dict[str, Callable[[Any], tuple]] = {
    "quchip.dynamics.solve.simulate": _engine_simulate,
    "quchip.dynamics.solve.solve_problem": _solve_problem,
    "quchip.dynamics.solve.solve_batch": _solve_batch,
    "quchip.dynamics.steady_state.build_steadystate_problem": _build_steadystate_problem,
    "quchip.dynamics.steady_state.steadystate": _steadystate,
    "quchip.dynamics.steady_state.solve_steadystate_problem": _solve_steadystate_problem,
    "quchip.dynamics.vna.VNA.sweep": _vna("sweep", frequencies=[6.001]),
    "quchip.dynamics.vna.VNA.resonances": _vna("resonances"),
    "quchip.dynamics.vna.VNA.finite_power": _vna("finite_power", frequencies=[6.001], amplitudes=[0.01]),
    "quchip.dynamics.vna.VNA.measure": _vna("measure", frequencies=[6.001], amplitudes=[0.01]),
    "quchip.dynamics.vna.VNA.output_spectrum": _vna("output_spectrum", output="port", frequencies=[6.0, 6.01]),
    "quchip.dynamics.vna.VNA.g1": _vna("g1", thermal_occupation=0.2, output="port", delays=[0.0, 5.0]),
    "quchip.dynamics.vna.VNA.g2": _vna("g2", thermal_occupation=0.2, output="port", delays=[0.0, 5.0]),
    "quchip.dynamics.problem.prepare_solve_problem_context": _prepare_context,
    "quchip.dynamics.problem.build_solve_batch_from_results": _batch_from_results,
    "quchip.dynamics.problem.build_solve_problem": _build_solve_problem,
    "quchip.dynamics.problem._problem_from_context": _from_context,
    "quchip.dynamics.problem._solve_backend_problems": _backend_problems,
    "quchip.control.sequence.QuantumSequence.build_batch": _of_sequence("build_batch", backend=False, tlist=TLIST),
    "quchip.control.sequence.QuantumSequence.simulate": _of_sequence("simulate", tlist=TLIST),
    "quchip.control.sequence.QuantumSequence.simulate_batch": _of_sequence(
        "simulate_batch", tlist=TLIST, progress=False),
    "quchip.control.sequence.QuantumSequence.propagator": _of_sequence("propagator", tlist=[0.0, 10.0]),
    "quchip.control.sequence.QuantumSequence.subspace_propagator": _of_sequence(
        "subspace_propagator", devices=["a"], tlist=[0.0, 10.0], progress=False),
    "quchip.control.sequence.QuantumSequence.subspace_channel": _of_sequence(
        "subspace_channel", devices=["a"], tlist=[0.0, 10.0], progress=False),
}


def _arrays(value: Any, depth: int = 0, seen: set[int] | None = None) -> list[np.ndarray]:
    """Return every array, operator and state that a result holds, as flat complex arrays."""
    seen = set() if seen is None else seen
    plain = (Chip, QuantumSequence, str, bytes, bool, int, float, complex, type(None))
    if id(value) in seen or depth > 6 or isinstance(value, plain):
        return []
    seen.add(id(value))
    if isinstance(value, type) or inspect.ismodule(value) or inspect.isroutine(value):
        return []
    if isinstance(value, np.ndarray) or any(hasattr(value, name) for name in ("full", "to_dense", "to_numpy")):
        array = np.asarray(references.to_array(value))
        return [array.astype(complex).ravel()] if array.dtype.kind in "fciu" and array.ndim else []
    if isinstance(value, dict):
        items = list(value.values())
    elif isinstance(value, (list, tuple)):
        items = list(value)
    elif dataclasses.is_dataclass(value):
        items = [getattr(value, field.name, None) for field in dataclasses.fields(value)]
    else:
        items = list(getattr(value, "__dict__", {}).values())
    return [array for item in items for array in _arrays(item, depth + 1, seen)]


@pytest.mark.unit
def test_every_decorated_solve_entry_has_a_case() -> None:
    """The cases below are the solve entries that on_solver decorated."""
    assert sorted(CASES) == sorted(solver_entries())


@pytest.mark.e2e
@pytest.mark.parametrize("name", sorted(CASES))
def test_solve_entry_takes_its_target_and_backend_by_position_and_by_keyword(
        name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Inside a kernel scope, an entry opens the same solver scope and returns the same arrays for both calls."""
    function, named, backend_name = CASES[name](monkeypatch)
    parameters = inspect.signature(function).parameters
    by_position = [key for key in named if parameters[key].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]
    assert by_position == list(parameters)[:len(by_position)] and by_position[0] == next(iter(named))
    opened: list[tuple[int, Any]] = []
    scope = context_module.solver_scope

    @contextmanager
    def recording(target: Any, backend: Any = None) -> Any:
        opened.append((id(target), backend))
        with scope(target, backend):
            yield

    monkeypatch.setattr(context_module, "solver_scope", recording)
    results, first_scopes = [], []
    for positional in (False, True):
        opened.clear()
        args = [named[key] for key in by_position] if positional else []
        keywords = {key: value for key, value in named.items() if not (positional and key in by_position)}
        with algebra_context(array_kernel()):
            results.append(np.concatenate(_arrays(function(*args, **keywords)) or [np.zeros(0, dtype=complex)]))
        first_scopes.append(opened[0])

    assert first_scopes[0] == first_scopes[1]
    assert first_scopes[0][1] == (named[backend_name] if backend_name and backend_name != by_position[-1] else None)
    assert results[0].size and results[0].shape == results[1].shape
    np.testing.assert_array_equal(results[0], results[1])


@pytest.mark.e2e
def test_simulate_of_the_engine_takes_its_chip_by_keyword() -> None:
    """A 2-level resonator in |1> with T1 = 50 ns has P_1(1 ns) = exp(-1/50) = 0.98019867."""
    a = Resonator(freq=5.0, levels=2, label="a", T1=50.0)
    chip = Chip([a], approximation=Exact(), frame="lab")
    result = engine_module.simulate(chip=chip, drive_ops=[], tlist=np.array([0.0, 1.0]),
                                    initial_state=chip.bare_state(a=1), states="final")
    assert float(np.real(references.to_array(result.final_state)[1, 1])) == pytest.approx(0.98019867, abs=1e-7)


@pytest.mark.e2e
@pytest.mark.optional_backend
@pytest.mark.parametrize("own, other", [("qutip", "dynamiqs"), ("dynamiqs", "qutip")])
def test_prepared_problem_keeps_its_backend_inside_another_scope(own: str, other: str) -> None:
    """A prepared problem solved in the solver scope of the other backend, or in a kernel scope, runs on its own."""
    pytest.importorskip("dynamiqs")
    a = Resonator(freq=5.0, levels=2, label="a", T1=50.0)
    chip = Chip([a], approximation=Exact(), frame="lab", backend=own)
    problem = QuantumSequence(chip).build_problem(
        tlist=np.array([0.0, 1.0]), initial_state=chip.bare_state(a=1), states="final")
    outside = engine_module.solve_problem(problem).final_state
    with context_module.solver_scope(None, other):
        in_solver_scope = engine_module.solve_problem(problem).final_state
    with algebra_context(array_kernel()):
        in_kernel_scope = engine_module.solve_problem(problem).final_state

    assert float(np.real(references.to_array(outside)[1, 1])) == pytest.approx(0.98019867, abs=1e-7)
    for state in (in_solver_scope, in_kernel_scope):
        assert type(state) is type(outside)
        np.testing.assert_array_equal(references.to_array(state), references.to_array(outside))
