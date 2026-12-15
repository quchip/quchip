"""PhysicsExpr.matrix() for fixed and traced inputs, with and without an explicit array type."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quchip import ChargeDrive, Chip, Exact, QuantumSequence, Resonator
from quchip.backend import reset_default_backend, set_default_backend
from quchip.control.envelopes import Gaussian
from quchip.declarative import PhysicsExpr

pytest.importorskip("dynamiqs")
pytestmark = pytest.mark.optional_backend

T0 = 2.0
TIMES = np.array([1.0, 2.0, 6.5])


def _driven() -> PhysicsExpr:
    a = Resonator(freq=5.0, levels=2, label="a")
    chip = Chip([a], approximation=Exact(), frame="lab")
    chip.wire(ChargeDrive(a, label="xy"))
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=Gaussian(duration=10.0, sigmas=3.0, amplitude=0.02), freq=5.0)
    return sequence.hamiltonian()


@pytest.mark.e2e
@pytest.mark.parametrize("selection", [None, "qutip", "dynamiqs"], ids=["none", "qutip", "dynamiqs"])
def test_matrix_at_a_traced_time_follows_the_plain_matrix(selection: str | None) -> None:
    """With a traced t, jit and vmap give the plain matrices, and grad gives the slope of the drive term."""
    expression = _driven()
    plain = np.stack([np.asarray(expression.matrix(t=float(t))) for t in TIMES])

    def matrix(t: Any) -> Any:
        return expression.matrix(t=t)

    step = 1e-5
    slope = (np.asarray(expression.matrix(t=T0 + step)) - np.asarray(expression.matrix(t=T0 - step)))[0, 1] / (2 * step)
    try:
        if selection is not None:
            set_default_backend(selection)
        compiled = np.asarray(jax.jit(matrix)(T0))
        mapped = np.asarray(jax.vmap(matrix)(jnp.asarray(TIMES)))
        derivative = float(jax.grad(lambda t: jnp.imag(matrix(t)[0, 1]))(T0))
    finally:
        reset_default_backend()

    assert np.abs(plain[1][0, 1]) > 1e-4 and abs(slope.imag) > 1e-4
    np.testing.assert_allclose(compiled, plain[1], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(mapped, plain, rtol=1e-12, atol=1e-15)
    assert derivative == pytest.approx(slope.imag, rel=1e-6)
