"""A solve with an approximation override must use compatible dressed states."""

import numpy as np
import pytest

from quchip import Capacitive, Chip, Exact, QuantumSequence, Qubit, RWA


@pytest.mark.parametrize("approximation, override", [(RWA(), Exact()), (Exact(), RWA())])
def test_solve_override_does_not_reuse_incompatible_dressing(approximation, override):
    """A solve override selects its own ground state without replacing the chip's cached spectrum."""
    q, r = Qubit(freq=5.0, label="q"), Qubit(freq=6.8, label="r")
    chip = Chip([q, r], [Capacitive(q, r, g=0.2)], approximation=approximation, frame="lab")
    frequency = chip.freq(q)
    problem = QuantumSequence(chip).build_problem(tlist=np.array([0.0, 1.0]), approximation=override)
    dressed = problem.engine_result.dress()
    ground = dressed.eigenstates[dressed.state_map[(0, 0)]]
    backend = chip.backend
    overlap = np.vdot(np.asarray(backend.to_array(ground)), np.asarray(backend.to_array(problem.initial_state)))
    assert abs(overlap) == pytest.approx(1, abs=1e-12)
    assert chip.freq(q) == frequency
