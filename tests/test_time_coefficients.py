"""Contracts for public intrinsic time coefficients."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quchip import CosineCoefficient, Scalar, TimeCoefficient, parameter, qnp
from quchip.engine.ir import _as_time_coefficient
from quchip.declarative.signals import evaluate_signal_program


pytestmark = pytest.mark.unit


class QuadraticCoefficient(TimeCoefficient):
    scale: Scalar = parameter()

    def value(self, t: object) -> object:
        return self.scale * qnp.asarray(t) ** 2


def test_cosine_coefficient_is_jax_differentiable() -> None:
    """At one eighth of a period the amplitude slope is cos(π/4)."""
    def sample(amplitude: float) -> jax.Array:
        coefficient = CosineCoefficient(amplitude=amplitude, frequency=0.25)
        return coefficient.value(jnp.asarray(0.5))

    np.testing.assert_allclose(jax.grad(sample)(0.2), np.sqrt(0.5), atol=1e-7)


def test_custom_coefficient_lowers_without_engine_extension() -> None:
    """The lowered waveform equals the authored quadratic at zero and a finite time."""
    coefficient = QuadraticCoefficient(scale=0.5)
    signal = _as_time_coefficient(coefficient, owner="fixture").signal

    np.testing.assert_allclose(np.asarray(coefficient.value([0.0, 2.0])), [0.0, 2.0])
    np.testing.assert_allclose(evaluate_signal_program(signal, np.asarray([0.0, 2.0]), xp=np), [0.0, 2.0])
