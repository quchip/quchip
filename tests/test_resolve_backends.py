"""The chip's own resolve on the kernel beside the model that a solve builds on QuTiP and on dynamiqs."""

from __future__ import annotations

import gc

import numpy as np
import pytest

from quchip import RWA, Capacitive, ChargeDrive, Chip, DuffingTransmon, Exact, QuantumSequence, Resonator
from quchip.algebra import ArrayAlgebra, active_algebra, algebra_context
from quchip.algebra.array import array_kernel
from quchip.backend import coerce_backend, reset_default_backend, set_default_backend
from quchip.control.envelopes import Gaussian
from quchip.engine import build_steadystate_problem
from tools import write_refactor_references as references

pytest.importorskip("dynamiqs")
pytestmark = pytest.mark.optional_backend

TIMES = (0.0, 3.7, 9.0)
NATIVE_LAYOUT = {"qutip": "csr", "dynamiqs": "dia"}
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
    """chip.backend is the scoped override, then the chip's backend, then the selected default, then QuTiP."""
    qutip, dynamiqs, kernel = coerce_backend("qutip"), coerce_backend("dynamiqs"), array_kernel()
    plain, _ = _pair()
    on_dynamiqs, _ = _pair(backend="dynamiqs")
    assert plain.backend is qutip and active_algebra() is qutip
    assert on_dynamiqs.backend is dynamiqs
    try:
        set_default_backend("dynamiqs")
        assert plain.backend is dynamiqs and active_algebra() is dynamiqs
        assert _pair(backend="qutip")[0].backend is qutip
    finally:
        reset_default_backend()
    with algebra_context(kernel):
        assert on_dynamiqs.backend is kernel and active_algebra() is kernel
    with algebra_context(qutip):
        assert on_dynamiqs.backend is qutip


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_kernel_model_equals_the_model_that_the_backend_builds(backend: str) -> None:
    """chip.resolve() and sequence.resolve() equal, term by term, the model built in the scope of a backend."""
    chip, sequence = _pair(backend=backend)
    for resolve in (chip.resolve, sequence.resolve):
        on_kernel = resolve()
        with algebra_context(coerce_backend(backend)):
            native = resolve()
        assert _layouts(on_kernel) == {"csr"} and _layouts(native) == {NATIVE_LAYOUT[backend]}
        assert all(isinstance(term.operator.values, np.ndarray) for term in on_kernel.static_terms)
        assert _largest_difference(on_kernel, native) < 1e-13


@pytest.mark.e2e
@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_solve_builds_its_model_in_the_layout_of_its_backend(backend: str) -> None:
    """After chip.resolve(), a pulse and a steady-state problem still hold the native layout and the same numbers."""
    tlist = np.linspace(0.0, 10.0, 11)
    fresh_chip, fresh_sequence = _pair(backend=backend)
    reference = fresh_sequence.build_problem(tlist=tlist)
    chip, sequence = _pair(backend=backend)
    own = chip.resolve()
    problem = sequence.build_problem(tlist=tlist)
    stationary = build_steadystate_problem(chip)
    assert _layouts(own) == {"csr"} and chip.resolve() is own
    assert type(problem.backend) is type(coerce_backend(backend)) and stationary.backend is problem.backend
    for model in (problem.engine_result, stationary.engine_result, reference.engine_result):
        assert _layouts(model) == {NATIVE_LAYOUT[backend]}
    assert _largest_difference(problem.engine_result, reference.engine_result) == 0.0
    assert _largest_difference(stationary.engine_result, own) < 1e-13
    prepared = problem.backend.prepare_hamiltonian(problem.engine_result, problem.tlist).rhs
    expected = reference.backend.prepare_hamiltonian(reference.engine_result, reference.tlist).rhs
    for time in TIMES:
        value, wanted = prepared(time), expected(time)
        assert type(getattr(value, "data", value)).__name__ == RHS_STORAGE[backend]
        np.testing.assert_array_equal(problem.backend.to_array(value), reference.backend.to_array(wanted))
    assert _layouts(chip.resolve()) == {"csr"}


@pytest.mark.unit
@pytest.mark.parametrize("backend, ket", [("qutip", "Qobj"), ("dynamiqs", "MaterializedQArray")])
def test_dress_of_a_kernel_model_returns_the_kets_of_the_chip_backend(backend: str, ket: str) -> None:
    """dress(at_time=t) of a kernel model equals the one of the backend model, with kets of the chip's backend."""
    chip, sequence = _pair(backend=backend)
    on_kernel = sequence.resolve()
    with algebra_context(coerce_backend(backend)):
        native = sequence.resolve()
    assert isinstance(on_kernel._dressing_context.backend, ArrayAlgebra)
    for time in (2.0, 5.0):
        ours, theirs = on_kernel.dress(at_time=time), native.dress(at_time=time)
        assert type(ours.eigenstates[0]).__name__ == ket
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
def test_kernel_model_of_each_reference_chip_equals_the_backend_model(name: str, backend: str) -> None:
    """In each frame, with RWA and with Exact, chip.resolve() equals the model built on the backend to 1e-12."""
    build, frames = REFERENCE_CHIPS[name]
    for frame in frames.values():
        for approximation in (RWA, Exact):
            chip = build(backend=backend)
            on_kernel = chip.resolve(frame=frame, approximation=approximation())
            with algebra_context(coerce_backend(backend)):
                native = chip.resolve(frame=frame, approximation=approximation())
            # The compiled port network hands over dense operators on every algebra.
            assert on_kernel is not native and _layouts(on_kernel) <= {"csr", "dense"}
            assert on_kernel.dims == native.dims
            assert [term.reason for term in on_kernel.dropped_terms] == [term.reason for term in native.dropped_terms]
            dropped = [abs(complex(a.amplitude) - complex(b.amplitude))
                       for a, b in zip(on_kernel.dropped_terms, native.dropped_terms) if a.amplitude is not None]
            assert max(dropped, default=0.0) < 1e-12
            assert _largest_difference(on_kernel, native) < 1e-12
