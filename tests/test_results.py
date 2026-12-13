"""Tests for SimulationResult states-accessor guards."""

from __future__ import annotations

import numpy as np

from quchip.backend import SolverResult
from quchip.results.results import SimulationResult


def test_list_history_does_not_cache_a_tracer():
    import jax
    import dynamiqs as dq
    from quchip.backend.dynamiqs import DynamiqsBackend
    from quchip.utils.jax_utils import contains_tracer

    backend = DynamiqsBackend()
    result = SimulationResult(
        SolverResult(times=np.array([0.0, 1.0]), states=[dq.basis(3, 0), dq.basis(3, 1)]),
        backend, [3], device_info=[("q", True)],
    )
    np.testing.assert_allclose(jax.jit(lambda: result.populations[(1,)])(), [0.0, 1.0])
    assert not contains_tracer(result._stacked_cache)
    assert isinstance(result.populations[(1,)], jax.Array)
    np.testing.assert_allclose(result.population("q", 1), [0.0, 1.0])
