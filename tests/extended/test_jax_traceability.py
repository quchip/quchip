"""JAX traceability coverage for public array math."""

from __future__ import annotations

from quchip.approximations import RWA

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quchip.chip.chip import Chip
from quchip.control import ChargeDrive, ControlEquipment
from quchip.control.envelopes import Gaussian
from quchip.control.sequence import QuantumSequence
from quchip.devices.transmon.duffing import DuffingTransmon


@pytest.mark.validation
@pytest.mark.optional_backend
def test_gaussian_ramsey_delay_gradient_matches_finite_difference() -> None:
    """A swept Ramsey delay remains differentiable through pulse scheduling."""
    pytest.importorskip("dynamiqs")

    q = DuffingTransmon(freq=5.005, anharmonicity=-0.30, levels=2, label="q")
    drive = ChargeDrive(target=q)
    chip = Chip(
        [q],
        frame={q: 5.0},
        approximation=RWA(),
        backend="dynamiqs",
        control_equipment=ControlEquipment(lines=[drive]),
    )
    sequence = QuantumSequence(chip)
    sequence.schedule(drive, envelope=Gaussian(duration=10.0, amplitude=0.04, sigmas=4), freq=5.0)
    wait = sequence.delay(q, 40.0)
    sequence.schedule(drive, envelope=Gaussian(duration=10.0, amplitude=0.04, sigmas=4), freq=5.0)
    initial_state = chip.state(q=0)
    tlist = jnp.linspace(0.0, 80.0, 3)

    def final_population(delay: jax.Array) -> jax.Array:
        result = sequence.simulate_batch(
            wait.vary("duration", jnp.asarray([delay]), name="delay"),
            tlist=tlist,
            initial_state=initial_state,
            progress=False,
            )
        return jnp.reshape(result.population("q", level=1, reduce="last"), (-1,))[0]

    delay = jnp.asarray(40.0)
    autodiff = jax.jit(jax.grad(final_population))(delay)
    step = 1e-2
    population = jax.jit(final_population)
    finite_difference = (population(delay + step) - population(delay - step)) / (2.0 * step)

    assert abs(float(autodiff)) > 1e-5
    np.testing.assert_allclose(autodiff, finite_difference, rtol=1e-3, atol=1e-6)
