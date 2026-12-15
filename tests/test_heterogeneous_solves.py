"""Independent captured calculations can share a request collection."""

import numpy as np
import pytest

from quchip import Chip, DuffingTransmon, QuantumSequence, solve_many


def _problem(backend, levels, t1, *, states="all", times=(0.0, 1.0, 3.0)):
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=levels, T1=t1, label="q")
    chip = Chip([q], backend=backend, frame="rotating")
    return QuantumSequence(chip).build_problem(times, initial_state={"q": 1},
                                               e_ops={"q": q.number_operator()}, states=states)


@pytest.mark.validation
def test_independent_models_preserve_dimensions_physics_and_order():
    problems = [_problem("qutip", levels, t1) for levels, t1 in [(4, 20.0), (2, 10.0), (3, 30.0)]]
    result = solve_many(problems, progress=False)
    for point, levels, t1 in zip(result, (4, 2, 3), (20.0, 10.0, 30.0)):
        assert point.dims == [levels]
        np.testing.assert_allclose(point.expect("q"), np.exp(-np.asarray(point.times) / t1), atol=2e-6)
    assert result.expect("q").shape == (3, 3)
