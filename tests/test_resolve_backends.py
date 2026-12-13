"""Compare the converted models of both solvers with the kernel terms."""

from __future__ import annotations

import numpy as np
import pytest

from quchip import RWA, Capacitive, ChargeDrive, Chip, DuffingTransmon, Exact, QuantumSequence, Resonator
from quchip.control.envelopes import Gaussian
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
