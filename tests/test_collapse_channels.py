"""Physics checks for the shared authored dissipation surface."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import quchip
from quchip import Chip, DuffingTransmon
from tests.extension_guide import CollectiveDecayCoupling, LossyChargeDrive


def _transmon(label: str) -> DuffingTransmon:
    return DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3, label=label)


def test_component_hooks_reject_raw_collapse_tuples():
    class RawTupleDrive(LossyChargeDrive):
        def dissipation(self, target, op, p):
            return ((op.a, p.line_loss_rate),)

    device = _transmon("q")
    drive = RawTupleDrive(device, line_loss_rate=0.004, label="raw")
    chip = Chip([device])
    chip.wire(drive)

    with pytest.raises(TypeError, match="CollapseChannel"):
        chip.resolve()


def test_dissipation_rates_remain_differentiable_through_engine_resolution():
    def total_rate(line_rate, collective_rate):
        a = _transmon("a")
        b = _transmon("b")
        drive = LossyChargeDrive(a, line_loss_rate=line_rate, label="xy")
        coupling = CollectiveDecayCoupling(
            a,
            b,
            exchange_strength=0.02,
            decay_rate=collective_rate,
            label="shared_line",
        )
        chip = Chip([a, b], couplings=[coupling])
        chip.wire(drive)
        result = chip.resolve()
        return sum(jnp.asarray(term.rate) for term in result.collapse_terms)

    gradients = jax.grad(total_rate, argnums=(0, 1))(0.004, 0.003)

    np.testing.assert_allclose(gradients, (1.0, 1.0), atol=1e-12)


def test_lossy_charge_drive_relaxes_one_excitation_at_its_authored_rate():
    device = _transmon("q")
    rate = 0.004
    drive = LossyChargeDrive(device, line_loss_rate=rate, label="xy")
    chip = Chip([device])
    chip.wire(drive)
    times = np.linspace(0.0, 100.0, 6)

    result = quchip.simulate(chip, [], times, initial_state=chip.bare_state({device: 1}),
                             e_ops={device: device.number_operator()})
    np.testing.assert_allclose(result.expect(device), np.exp(-rate * times), rtol=2e-5, atol=2e-7)


def test_collective_decay_bright_state_decays_at_twice_the_channel_rate():
    a = _transmon("a")
    b = _transmon("b")
    rate = 0.003
    coupling = CollectiveDecayCoupling(a, b, exchange_strength=0.02, decay_rate=rate, label="shared_line")
    chip = Chip([a, b], couplings=[coupling], frame="lab")
    (jump,) = chip.coupling("shared_line").collapse_channels()
    assert jump.name == "collective_decay"
    np.testing.assert_allclose(jump.rate.matrix(), rate)
    bright = (chip.bare_state({a: 1}) + chip.bare_state({b: 1})) / np.sqrt(2.0)
    times = np.linspace(0., 80., 5)
    result = quchip.simulate(chip, [], times, initial_state=bright,
                             e_ops={a: a.number_operator(), b: b.number_operator()})
    np.testing.assert_allclose(result.expect(a) + result.expect(b), np.exp(-2 * rate * times), rtol=2e-5, atol=2e-7)
