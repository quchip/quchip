"""A traced duration bypasses the concrete solver step heuristic."""

from __future__ import annotations

import pytest


@pytest.mark.optional_backend
def test_dynamiqs_default_max_steps_skips_traced_tlist_span():
    """The solver-step heuristic must not concretize a JIT-traced pulse duration."""
    pytest.importorskip("dynamiqs")
    import jax
    import jax.numpy as jnp

    from quchip.algebra.dims import default_solver_steps

    @jax.jit
    def traced_duration_pass_through(duration):
        tlist = jnp.linspace(0.0, duration, 11)
        assert default_solver_steps({"spectral_bound_ghz": 20.0}, tlist) is None
        return duration

    assert float(traced_duration_pass_through(jnp.array(12.0))) == 12.0
