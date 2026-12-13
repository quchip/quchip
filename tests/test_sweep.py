"""Tests for the declarative parameter sweep framework."""

from __future__ import annotations

import numpy as np
import pytest

from quchip.chip.chip import Chip
from quchip.chip.couplings import Capacitive
from quchip.control.sequence import QuantumSequence
from quchip.devices.resonator import Resonator
from quchip.devices.transmon.duffing import DuffingTransmon
from quchip.results.results import SimulationBatchResult
from quchip.sweep import SpectrumSweep, Sweep


class TestZippedSweep:

    def test_grid_is_in_c_order_with_zipped_members_paired(self):
        """Sweep.expand() runs the last axis fastest and steps the members of a zipped axis together."""
        axes = [Sweep([1, 2], name="a"), Sweep.zip(Sweep([3, 4], name="b"), Sweep([5, 6], name="c"))]
        assert Sweep.expand(axes) == [
            {"a": 1, "b": 3, "c": 5}, {"a": 1, "b": 4, "c": 6}, {"a": 2, "b": 3, "c": 5}, {"a": 2, "b": 4, "c": 6},
        ]
        assert Sweep.expand([]) == [{}]

    def test_repeated_name_raises(self):
        """A name that a plain axis and a member of a zipped axis share raises ValueError."""
        axes = [Sweep([1, 2], name="a"), Sweep.zip(Sweep([3, 4], name="b"), Sweep([5, 6], name="a"))]
        with pytest.raises(ValueError, match=r"unique across all axes; duplicated: \['a'\]"):
            Sweep.expand(axes)


class TestSequenceAxes:
    def _sequence(self):
        q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=2, label="q")
        return QuantumSequence(Chip([q], frame="rotating"))

    def test_batch_grid_is_in_c_order_with_zipped_members_paired(self):
        """build_batch() records the names, the values and the C-order points of plain and zipped axes."""
        sequence = self._sequence()
        delay = sequence.delay("q", 4.0)
        zipped = sequence.zip(sequence.vary("q.freq", [5.0, 5.1]), sequence.vary("q.anharmonicity", [-0.2, -0.3]))
        batch = sequence.build_batch(delay.vary("duration", [4.0, 6.0, 8.0]), zipped, tlist=[0.0, 1.0])
        assert batch.shape == (3, 2)
        assert [name for name, _ in batch.axes] == ["duration", "q.freq/q.anharmonicity"]
        np.testing.assert_array_equal(batch.axes[0][1], [4.0, 6.0, 8.0])
        assert tuple(batch.axes[1][1]) == (
            {"q.freq": 5.0, "q.anharmonicity": -0.2}, {"q.freq": 5.1, "q.anharmonicity": -0.3},
        )
        assert batch.params[2, 1] == {"duration": 8.0, "q.freq": 5.1, "q.anharmonicity": -0.3}
        assert [float(point.chip.freq("q")) for point in batch] == [5.0, 5.1] * 3


class TestSimulationBatchResultAxes:
    def test_sweep_coordinates_capture_the_built_model_values(self):
        """Source edits and returned metadata cannot relabel solved points."""
        from quchip.dynamics.solve import solve_batch
        q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=2, label="q")
        sequence = QuantumSequence(Chip([q], frame="rotating"))
        frequencies = np.array([5.0, 6.0])
        batch = sequence.build_batch(sequence.vary("q.freq", frequencies), tlist=[0.0, 1.0])
        frequencies[:] = 9.0
        result = solve_batch(batch, progress=False)
        np.testing.assert_array_equal(batch.axes[0][1], [5.0, 6.0])
        np.testing.assert_array_equal(result.axes[0][1], [point.chip.freq("q") for point in batch])
        for index in (1.9, "1"):
            with pytest.raises(TypeError):
                batch[index]

        axes = (("a/b", ({"a": [1.0], "b": 2.0}, {"a": [3.0], "b": 4.0})),)
        annotated = result.with_sweep_metadata(shape=(2,), axes=axes)
        axes[0][1][0]["a"][0] = 7.0
        annotated.axes[0][1][0]["a"][0] = 8.0
        assert annotated.axes[0][1][0]["a"] == [1.0]

    def test_population_and_expect_are_reshaped_to_sweep_axes(self):
        """population() and expect() reshape per-element traces to the batch's sweep-axis shape."""
        class _Backend:
            array_module = np

        class _Result:
            _backend = _Backend()
            times = np.asarray([0.0, 1.0, 2.0])

            def __init__(self, offset: float) -> None:
                self.offset = offset

            def population(self, device, level=0):
                return np.asarray([self.offset, self.offset + 1.0, self.offset + 2.0])

            def expect(self, key, index=None):
                return np.asarray([self.offset + 10.0, self.offset + 20.0, self.offset + 30.0])

        results = [_Result(float(idx)) for idx in range(6)]
        batch = SimulationBatchResult(
            results,
            shape=(2, 3),
            axes=(("amp", [0.1, 0.2]), ("freq", [4.9, 5.0, 5.1])),
        )

        pops = batch.population("q", level=1)
        expected = np.asarray(
            [
                [[0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [2.0, 3.0, 4.0]],
                [[3.0, 4.0, 5.0], [4.0, 5.0, 6.0], [5.0, 6.0, 7.0]],
            ]
        )

        assert batch.shape == (2, 3)
        assert batch.axes == (("amp", [0.1, 0.2]), ("freq", [4.9, 5.0, 5.1]))
        np.testing.assert_allclose(pops, expected)
        np.testing.assert_allclose(batch.population("q", level=1, reduce="last"), expected[..., -1])
        np.testing.assert_allclose(batch.expect("n", reduce="mean"), expected[..., 0] + 20.0)
        assert batch[{"amp": np.int64(1), "freq": 2}] is results[5]
        for index in (1.9, "1"):
            with pytest.raises(TypeError):
                batch[{"amp": index, "freq": 2}]

    def test_zipped_axis_can_be_indexed_by_constituent_names(self):
        """A zipped axis can be indexed by either constituent name, and inconsistent indices raise."""
        class _Backend:
            array_module = np

        class _Result:
            _backend = _Backend()

        results = [_Result() for _ in range(2)]
        batch = SimulationBatchResult(
            results,
            shape=(2,),
            axes=(("amp/freq", ({"amp": 0.01, "freq": 4.9}, {"amp": 0.02, "freq": 5.1})),),
        )

        assert batch[{"amp": 1}] is results[1]
        assert batch[{"freq": 1}] is results[1]
        assert batch[{"amp": 1, "freq": 1}] is results[1]
        with pytest.raises(ValueError, match="same index"):
            batch[{"amp": 0, "freq": 1}]


class TestSpectrumSweep:
    def test_chip_sweep_marks_low_overlap_labels_as_nan(self):
        """SpectrumSweep marks a bare-label trajectory NaN once its dressed overlap drops too low."""
        r_a = Resonator(freq=6.0, levels=4, label="r_a")
        r_b = Resonator(freq=6.0, levels=4, label="r_b")
        coupling = Capacitive(r_a, r_b, g=0.0, label="rr")
        chip = Chip([r_a, r_b], [coupling])

        g_axis = Sweep([0.0, 0.05], name="rr.g")

        result = SpectrumSweep(chip, [g_axis], evals_count=8).run(progress=False)

        trajectory = result.energy_by_bare_label(r_a=0, r_b=3)
        indices = result.dressed_index(r_a=0, r_b=3)

        assert np.isfinite(trajectory[0])
        assert np.isnan(trajectory[1])
        assert np.isfinite(indices[0])
        assert np.isnan(indices[1])
