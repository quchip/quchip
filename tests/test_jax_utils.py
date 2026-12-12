"""Tests for JAX utilities — tracer detection in pytrees."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt

from quchip.utils.jax_utils import contains_tracer, squared_magnitude

import pytest


@pytest.mark.unit
def test_returns_false_for_pure_python_scalars():
    """A tuple of plain Python scalars has no tracer leaf."""
    assert contains_tracer((1.0, 2.0, 3)) is False


@pytest.mark.unit
def test_returns_false_for_numpy_arrays():
    """A tuple of concrete NumPy arrays has no tracer leaf."""
    assert contains_tracer((np.array([1.0, 2.0]), np.array(3.0))) is False


@pytest.mark.unit
def test_returns_false_for_nested_dict_of_concrete_values():
    """A nested dict/list pytree of concrete values has no tracer leaf."""
    tree = {"a": 1.0, "b": [np.array([2.0]), {"c": 3.0}]}
    assert contains_tracer(tree) is False


@pytest.mark.unit
def test_returns_false_for_none():
    """``None`` has no tracer leaf."""
    assert contains_tracer(None) is False


@pytest.mark.unit
def test_returns_true_when_jit_traces():
    """A value traced inside ``jax.jit`` is detected as a tracer."""
    import jax

    result = {"flag": False}

    def probe(x):
        result["flag"] = contains_tracer(x)
        return x

    jax.jit(probe)(1.0).block_until_ready()
    assert result["flag"] is True


@pytest.mark.unit
def test_returns_false_outside_jit_with_concrete_jnp_array():
    """A concrete ``jax.numpy`` array outside any transform has no tracer leaf."""
    import jax.numpy as jnp
    assert contains_tracer(jnp.array([1.0, 2.0])) is False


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


@pytest.mark.unit
def test_squared_magnitude_keeps_concrete_values_in_numpy():
    """Concrete NumPy amplitudes give a NumPy array equal to abs(z)**2."""
    amplitudes = np.array([3.0 + 4.0j, 0.0, -1.0j])
    result = squared_magnitude(amplitudes)
    assert isinstance(result, np.ndarray)
    npt.assert_array_equal(result, [25.0, 0.0, 1.0])
