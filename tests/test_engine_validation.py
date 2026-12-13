"""Validation and advisory-metadata contracts introduced in the engine review pass."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from quchip.engine.ir import EngineResult, ResolvedSLH


pytestmark = pytest.mark.unit


def _empty_engine_result(**kwargs) -> EngineResult:
    """Build an empty resolved model for metadata-only validation tests."""
    return EngineResult(
        slh=ResolvedSLH.from_terms(static_terms=(), dynamic_terms=(), collapse_terms=()),
        **kwargs,
    )


class TestTlistValidation:
    """prepare_solve_problem_context rejects a malformed concrete tlist."""

    def test_unsorted_tlist_raises(self):
        """A non-strictly-increasing tlist raises ValueError."""
        from quchip.chip.chip import Chip
        from quchip.devices.transmon.duffing import DuffingTransmon
        from quchip.dynamics.problem import prepare_solve_problem_context

        q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
        chip = Chip([q])
        with pytest.raises(ValueError, match="strictly increasing"):
            prepare_solve_problem_context(chip, np.array([0.0, 5.0, 3.0, 20.0]))


class TestResolveDrivesValidation:
    """_resolve_drives cross-checks a drive's own wiring against its DriveOp."""

    def test_unwired_line_names_the_drive_target_and_wire_call(self):
        """A DriveOp on a line the chip never wired names the line, its target, and chip.wire()."""
        from quchip.chip.chip import Chip
        from quchip.control.drive import ChargeDrive
        from quchip.control.envelopes import Square
        from quchip.devices.transmon.duffing import DuffingTransmon
        from quchip.control.ops import DriveOp
        from quchip.engine.assembly import _resolve_drives

        q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
        q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.25, levels=3, label="q1")
        chip = Chip([q0, q1])
        op = DriveOp(
            target_label="q0",
            envelope=Square(duration=20.0, amplitude=0.01),
            freq=5.0,
            start_time=0.0,
            drive_label="xy",
        )
        with pytest.raises(ValueError, match=r"Drive 'xy' targets 'q0'.*Call chip\.wire\(xy\) before solving"):
            _resolve_drives(chip, [op])

        d1 = ChargeDrive(q1, label="d1")
        chip.wire(d1)
        assert q1["d1"] is d1
        with pytest.raises(ValueError, match=r"Drive 'xy' targets 'q0'.*\['d1'\].*chip\.wire\(d1, xy\)"):
            _resolve_drives(chip, [op])

        from quchip.control.signal import Gain

        chip.wire(d1, signal_chain=[Gain(d1, 0.5)])
        with pytest.raises(ValueError, match=r"the signal chain.*chip\.wire\(d1, xy, signal_chain=\[\.\.\.\]\)"):
            _resolve_drives(chip, [op])


class TestSolveBatchPointRetention:
    """SolveBatch keeps each point's complete problem snapshot."""

    def test_batch_rejects_structural_dimension_changes(self):
        """A shared structure requires equal dimensions while each point retains its own time grid."""
        from quchip.dynamics.problems import SolveBatch, SolveProblem

        first = SolveProblem(
            chip=None,
            engine_result=_empty_engine_result(dims=(2,)),
            initial_state=None,
            tlist=(0.0, 1.0),
        )
        second = replace(first, engine_result=replace(first.engine_result, dims=(3,)))
        with pytest.raises(ValueError, match="Structural settings"):
            SolveBatch(chip=None, problems=(first, second))
        different_grid = replace(first, tlist=(0.0, 0.5, 1.0))
        batch = SolveBatch(chip=None, problems=(first, different_grid))
        assert len(batch) == 2
        with pytest.raises(ValueError, match="different time grids"):
            _ = batch.tlist
        np.testing.assert_array_equal(batch.element(1).tlist, [0.0, 0.5, 1.0])

    def test_element_restores_its_own_frequency_not_another_elements(self):
        """Two elements with different dropped-term frequencies each restore their own, not the reference's."""
        from quchip.engine.ir import DroppedTerm
        from quchip.dynamics.problems import SolveBatch, SolveProblem

        record_a = DroppedTerm(
            source="d0", operator="drive band w=+0 on q0", reason="test", band_weights=(0,),
            frequency=5.0, frame_frequency=10.0,
        )
        record_b = DroppedTerm(
            source="d0", operator="drive band w=+0 on q0", reason="test", band_weights=(0,),
            frequency=6.0, frame_frequency=11.0,
        )
        problem_a = SolveProblem(
            chip=None,
            engine_result=_empty_engine_result(dropped_terms=(record_a,)),
            initial_state=None,
            tlist=(0.0, 1.0),
        )
        problem_b = replace(
            problem_a,
            engine_result=replace(problem_a.engine_result, dropped_terms=(record_b,)),
        )
        batch = SolveBatch(chip=None, problems=(problem_a, problem_b))
        assert batch.element(0).engine_result.dropped_terms[0].frequency == pytest.approx(5.0)
        assert batch.element(1).engine_result.dropped_terms[0].frequency == pytest.approx(6.0)
        assert batch.element(0).engine_result.dropped_terms[0].frame_frequency == pytest.approx(10.0)
        assert batch.element(1).engine_result.dropped_terms[0].frame_frequency == pytest.approx(11.0)
