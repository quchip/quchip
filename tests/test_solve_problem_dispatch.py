"""A built solve retains its inputs and backend through mutation and batch execution."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.testing as npt
import pytest

from quchip.backend import reset_default_backend, set_default_backend
from quchip.chip.chip import Chip
from quchip.control.sequence import QuantumSequence
from quchip.control.drive import ChargeDrive
from quchip.control.envelopes import Square
from quchip.control.equipment import ControlEquipment
from quchip.devices.transmon.duffing import DuffingTransmon
from quchip.dynamics.solve import build_problem, solve_problem


class TestBuildSolveProblem:
    """Verify build_problem assembles correct SolveProblem."""

    def test_built_request_keeps_dimensions_and_observable_context_after_source_edits(self):
        """An old solve uses captured dimensions and labels after the authoring device changes."""
        q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=3, label="q")
        chip = Chip([q], frame="rotating")
        problem = build_problem(chip, [], np.linspace(0.0, 2.0, 5), initial_state={q: 1}, e_ops={q: q.sigma_z})
        q.levels = 4
        q.freq = 5.2
        result = solve_problem(problem)

        assert tuple(result.dims) == (3,)
        assert result.reduced_state(2.0, "q").shape == (3, 3)
        npt.assert_allclose(result.expect("q"), -1.0, atol=1e-12)

    def test_built_request_copies_time_and_native_state_buffers(self):
        """Mutating caller-owned time and ket buffers cannot change a built solve."""
        q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=3, label="q")
        chip = Chip([q], frame="rotating")
        times = np.linspace(0.0, 2.0, 5)
        state = chip.bare_state({q: 1})
        problem = build_problem(chip, [], times, initial_state=state)
        times[:] = np.linspace(0.0, 4.0, 5)
        state.data = chip.bare_state({q: 0}).data

        result = solve_problem(problem)
        npt.assert_array_equal(result.times, np.linspace(0.0, 2.0, 5))
        npt.assert_allclose(result.population("q", 1), 1.0, atol=1e-12)

    @pytest.mark.parametrize("source", ["envelope", "transform"])
    def test_built_request_captures_mutable_signal_payloads(self, source):
        """Source edits change future builds but cannot retune an existing request."""
        from quchip.control.signal import SignalTransform

        class BufferGain(SignalTransform):
            def __init__(self, factor):
                self.factor = factor

            def apply(self, signals):
                return {key: signal.scaled(self.factor) for key, signal in signals.items()}

        q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=2, label="q")
        chip = Chip([q], frame="rotating", backend="qutip")
        factor = np.array(1.0)
        chip.wire(ChargeDrive(q), signal_chain=[BufferGain(factor)])
        envelope = Square(duration=10.0, amplitude=0.01)
        seq = QuantumSequence(chip)
        seq.charge(q, envelope=envelope, freq=chip.freq(q))
        times = np.linspace(0.0, 10.0, 21)
        problem = seq.build_problem(times)
        before = solve_problem(problem).population("q", 1)
        assert before[-1] > 0.09
        if source == "envelope":
            envelope.amplitude = 0.0
        else:
            factor[...] = 0.0
        after = solve_problem(problem).population("q", 1)
        fresh = solve_problem(seq.build_problem(times)).population("q", 1)
        npt.assert_allclose(after, before, atol=1e-12)
        npt.assert_allclose(fresh, 0.0, atol=1e-12)

    def test_built_request_keeps_its_backend_after_the_default_changes(self):
        """Backend dispatch belongs to the built request rather than a later global default."""
        from dataclasses import replace

        from quchip.backend.qutip import QuTiPBackend
        from quchip.dynamics.solve import solve_many
        class LaterBackend(QuTiPBackend):
            def solve_problem(self, problem):
                raise AssertionError("old request dispatched through the new default")

            def is_native_state(self, state):
                raise AssertionError("old request rematerialized through the new default")

        reset_default_backend()
        q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=3, label="q")
        chip = Chip([q])
        problem = build_problem(chip, [], np.linspace(0.0, 2.0, 5))
        try:
            set_default_backend(LaterBackend())
            result = solve_problem(problem)
            npt.assert_allclose(result.population("q", 0), 1.0, atol=1e-12)
            variant = replace(problem, solver="sesolve")
            assert variant.backend is problem.backend
            for result in solve_many([problem, variant], progress=False):
                npt.assert_allclose(result.population("q", 0), 1.0, atol=1e-12)
        finally:
            reset_default_backend()


@pytest.mark.parametrize("as_list", [True, False], ids=["list", "batch"])
def test_simulate_batch_matches_manual_batch(as_list):
    """A sweep over initial states agrees with a list of problems and a structured batch."""
    duration, count = (50., 201) if as_list else (20., 81)
    q = DuffingTransmon(freq=5., anharmonicity=-.25, levels=3, label="q")
    drive = ChargeDrive(target=q)
    chip = Chip([q], frame="rotating", control_equipment=ControlEquipment(lines=[drive]))
    sequence = QuantumSequence(chip)
    sequence.schedule(drive, envelope=Square(duration=duration, amplitude=.02), freq=5.)
    times = np.linspace(0., duration, count)
    specs = [{"q": 0}, {"q": 1}]
    axis = sequence.vary("initial_state", specs, name="state")
    if as_list:
        problems = [sequence.build_problem(tlist=times, initial_state=chip.state(**spec)) for spec in specs]
    else:
        problems = sequence.build_batch(axis, tlist=times)
    manual = chip.solve_many(problems, progress=False)
    results = sequence.simulate_batch(axis, tlist=times, progress=False)
    assert results.axes == (("state", specs),)
    assert results.shape == (2,)
    for level, (reference, actual) in enumerate(zip(manual, results, strict=True)):
        assert actual.population("q", 1)[0] == pytest.approx(level)
        npt.assert_allclose(reference.population("q", 1), actual.population("q", 1), atol=1e-6)


class TestSolverSelection:
    """The solver follows the state as well as the collapse terms."""

    @staticmethod
    def _mixed_ancilla_chip() -> tuple[Chip, Any]:
        from quchip import Resonator
        from quchip.chip.couplings import CrossKerr

        qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=2, label="q")
        ancilla = Resonator(freq=6.0, levels=2, label="a")
        chip = Chip([qubit, ancilla], couplings=[CrossKerr(qubit, ancilla, chi=0.01)], frame="rotating")
        ground = chip.backend.as_density_matrix(chip.bare_state({qubit: 1, ancilla: 0}))
        excited = chip.backend.as_density_matrix(chip.bare_state({qubit: 1, ancilla: 1}))
        return chip, 0.5 * ground + 0.5 * excited

    def test_explicit_sesolve_rejects_a_density_matrix(self):
        """A request for pure-state evolution must reject a mixed ancilla state."""
        chip, rho = self._mixed_ancilla_chip()
        with pytest.raises(RuntimeError) as excinfo:
            QuantumSequence(chip).simulate(
                np.linspace(0.0, 4.0, 5), initial_state=rho, solver="sesolve", partition=False
            )
        assert isinstance(excinfo.value.__cause__, ValueError)
        assert "sesolve evolves kets only" in str(excinfo.value.__cause__)
