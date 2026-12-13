"""Point-specific observables must not require temporary state histories."""

from dataclasses import replace

import numpy as np
import pytest

from quchip import Chip, DuffingTransmon, QuantumSequence
from quchip.dynamics.solve import solve_batch
from quchip.dynamics.problems import SolveBatch


def _batch(states, noisy=True, scales=(1.0, 2.0)):
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=2, T1=10.0 if noisy else None, label="q")
    chip = Chip([q], backend="dynamiqs", frame="rotating")
    problem = QuantumSequence(chip).build_problem(np.linspace(0.0, 3.0, 41),
        initial_state={"q": 1}, e_ops={"q": q.number_operator()}, states=states)
    problems = tuple(replace(problem, e_ops=[scale * op for op in problem.e_ops]) for scale in scales)
    return SolveBatch(chip=chip, problems=problems)


@pytest.mark.parametrize("noisy, states", [(False, "all"), (True, "final"), (True, "none")])
def test_point_observables_obey_native_storage_choice(states, noisy):
    result = solve_batch(_batch(states, noisy), progress=False)
    for scale, point in zip((1.0, 2.0), result):
        expected = scale * np.exp(-np.asarray(point.times) / 10) if noisy else scale
        np.testing.assert_allclose(point.expect("q"), expected, atol=3e-6)
        assert bool(point.stats["options"]["save_states"]) == (states == "all")
        if states != "all":
            with pytest.raises(RuntimeError, match="Full state history"):
                _ = point.states
        if states != "none":
            assert point.final_state is not None
