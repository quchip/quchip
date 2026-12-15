"""Truncation checks measure sampled physical boundaries, independently of storage."""

import warnings

import numpy as np
import pytest

from quchip.algebra.array import array_kernel

from quchip import Chip, QuantumSequence, check_truncation, with_truncation
from quchip.dynamics.solve import solve_problem
from quchip.declarative import DeviceModel, parameter


class DrivenLadder(DeviceModel):
    rate: float = parameter(default=0.25)

    def local_hamiltonian(self, op, p):
        return p.rate * (op.a + op.adag)


@pytest.mark.validation
@pytest.mark.parametrize("storage", ["all", "final", "none"])
def test_boundary_excursion_is_checked_before_return_to_ground(storage):
    backend = "qutip"
    q = DrivenLadder(levels=2, label="q")
    q.reference_freq = 0.0
    chip = Chip([q], backend=backend, frame="lab")
    times = np.linspace(0.0, 2.0, 5)
    with warnings.catch_warnings(record=True) as caught:
        result = solve_problem(with_truncation(QuantumSequence(chip).build_problem(
            times, initial_state=array_kernel().basis(2, 0), states=storage,
            e_ops={"q": q.number_operator()},
        )))
    assert not any("boundary" in str(w.message) for w in caught)
    with pytest.warns(UserWarning, match="q.*sampled"):
        check_truncation(result)
    observed = check_truncation(result, threshold=2.0)
    assert observed["q"] == pytest.approx(1.0, abs=2e-6)
    np.testing.assert_allclose(result.expect("q"), np.sin(0.5 * np.pi * times) ** 2, atol=2e-6)
    assert result.observable_traces.keys() == {"q"}


@pytest.mark.parametrize("space", ["charge", "phase"])
@pytest.mark.parametrize("edge", [0, 4])
def test_native_coordinate_cutoffs_cover_both_edges(space, edge):
    from quchip import ChargeSpace, PhaseGridSpace

    class CoordinateModel(DeviceModel):
        def local_space(self):
            return ChargeSpace(5) if space == "charge" else PhaseGridSpace(5, 3.0)

        def local_hamiltonian(self, op, p):
            return op.n if space == "charge" else op.phi

    chip = Chip([CoordinateModel(levels=5, label="q")], frame="lab")
    with pytest.warns(UserWarning, match=f"{space}.*edges"):
        result = solve_problem(
            with_truncation(
                QuantumSequence(chip).build_problem(
                    [0.0, 0.1], initial_state=array_kernel().basis(5, edge), states="none"
                )
            )
        )
        check_truncation(result)
    assert check_truncation(result, threshold=2.0)["q"] == pytest.approx(1.0)


def test_request_captures_boundary_before_source_changes():
    from quchip.dynamics.solve import solve_problem
    q = DrivenLadder(label="q")
    chip = Chip([q], frame="lab")
    sequence = QuantumSequence(chip)
    problem = sequence.build_problem([0.0, 1.0, 2.0], initial_state=array_kernel().basis(2, 0), states="none")
    q.truncation_boundary = lambda: None
    with pytest.warns(UserWarning, match="maximum sampled"):
        result = solve_problem(with_truncation(problem))
        check_truncation(result)
    assert check_truncation(result, threshold=2.0)["q"] == pytest.approx(1.0)
    fresh = sequence.build_problem([0.0, 1.0], states="none")
    assert check_truncation(solve_problem(fresh)) == {}


def test_unknown_custom_cutoff_explains_unavailable_diagnostic():
    """A space without a physical boundary reports that its cutoff diagnostic is unavailable."""
    from quchip import CustomSpace

    class UnknownCutoff(DeviceModel):
        def local_space(self):
            return CustomSpace(2, {"n": np.diag([0.0, 1.0])})

        def local_hamiltonian(self, op, p):
            return op.n

    chip = Chip([UnknownCutoff(label="q")], frame="lab")
    with pytest.warns(UserWarning, match="diagnostic unavailable.*CustomSpace"):
        result = solve_problem(with_truncation(QuantumSequence(chip).build_problem([0.0, 1.0], states="none")))
        check_truncation(result)
    with pytest.warns(UserWarning, match="diagnostic unavailable"):
        assert check_truncation(result) == {}


def test_boundary_indices_capture_source_sequence_and_reject_double_counting():
    from quchip import TruncationBoundary

    indices = [1]
    boundary = TruncationBoundary(indices, "custom cutoff", "Compare larger cutoffs.")
    indices[0] = 0
    assert boundary.indices == (1,)
    with pytest.raises(ValueError, match="distinct"):
        TruncationBoundary((1, 1), "custom cutoff", "Compare larger cutoffs.")
