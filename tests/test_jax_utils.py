"""Tests for JAX utilities — tracer detection in pytrees."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt

from quchip.utils.jax_utils import contains_tracer, squared_magnitude

import pytest


@pytest.mark.unit
def test_outside_trace_computes_a_concrete_value_on_the_callers_default_device():
    """Inside jax.jit, outside_trace returns a concrete value that it computes on the caller's default device."""
    import jax
    import jax.numpy as jnp

    from quchip.utils.jax_utils import outside_trace

    cpu = jax.devices("cpu")[0]
    devices = []

    def work():
        devices.append(jax.config.jax_default_device)
        return jnp.arange(3.0).sum()

    def scaled(x):
        with jax.default_device(cpu):
            value = outside_trace(work)
        assert not contains_tracer(value)
        return x * value

    assert jax.jit(scaled)(2.0) == 6.0
    assert devices == [cpu]


@pytest.mark.e2e
def test_squared_magnitude_keeps_exact_hessians_at_zero_amplitudes():
    """|z|² keeps the exact second derivative where a complex amplitude is zero."""
    def excited(t):
        amplitudes = jnp.stack([jnp.cos(t), 1j * jnp.sin(t), 0.0 * t])
        return jnp.sum(squared_magnitude(amplitudes)[1:])

    # sin²t has the second derivative 2 cos 2t. At t = 0 every excited amplitude is zero.
    npt.assert_allclose(jax.hessian(excited)(0.0), 2.0, rtol=1e-12)
    npt.assert_allclose(jax.hessian(excited)(0.3), 2.0 * np.cos(0.6), rtol=1e-12)
