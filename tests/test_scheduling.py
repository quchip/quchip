"""Selective barriers and off-grid pulses in a quantum sequence."""

from __future__ import annotations

import pytest

from quchip.chip.chip import Chip
from quchip.control.equipment import ControlEquipment
from quchip.control.drive import ChargeDrive
from quchip.control.envelopes import Square
from quchip.control.sequence import QuantumSequence
from quchip.devices.transmon.duffing import DuffingTransmon


@pytest.fixture
def single_qubit_chip() -> Chip:
    """Single-transmon chip with a ChargeDrive for basic scheduling tests."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    drive = ChargeDrive(target=q0, label="charge_0")
    chip = Chip(devices=[q0])
    chip.connect(ControlEquipment(lines=[drive]))
    return chip


@pytest.fixture
def three_qubit_chip() -> Chip:
    """Three-transmon chip with ChargeDrives for selective barrier tests."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.5, anharmonicity=-0.22, levels=3, label="q1")
    q2 = DuffingTransmon(freq=6.0, anharmonicity=-0.20, levels=3, label="q2")
    d0 = ChargeDrive(target=q0, label="charge_q0")
    d1 = ChargeDrive(target=q1, label="charge_q1")
    d2 = ChargeDrive(target=q2, label="charge_q2")
    chip = Chip(devices=[q0, q1, q2])
    chip.connect(ControlEquipment(lines=[d0, d1, d2]))
    return chip


class TestErrorPaths:
    """Validation and error handling in scheduling."""

    def test_barrier_unknown_device_raises(self, single_qubit_chip: Chip) -> None:
        """barrier() on an unknown device label raises ValueError."""
        seq = QuantumSequence(single_qubit_chip)
        with pytest.raises(ValueError, match="not found on chip"):
            seq.barrier("q_missing")


class TestTracerSafeMax:
    """total_duration and barrier() reduce cursors without a Python max() under jax.jit."""

    def test_selective_barrier_traced_under_jit(self, three_qubit_chip: Chip) -> None:
        """A selective barrier(device) syncs a traced cursor against concrete ones under jax.jit."""
        import jax
        import jax.numpy as jnp

        @jax.jit
        def synced_cursors(duration):
            seq = QuantumSequence(three_qubit_chip)
            seq.charge("q0", envelope=Square(duration=duration, amplitude=0.5), freq=5.0)
            seq.charge("q1", envelope=Square(duration=10.0, amplitude=0.5), freq=5.5)
            seq.charge("q2", envelope=Square(duration=3.0, amplitude=0.5), freq=6.0)
            seq.barrier("q0", "q1")
            cursors = seq.channel_cursors
            return cursors[("q0", "charge_q0")], cursors[("q1", "charge_q1")], cursors[("q2", "charge_q2")]

        c0, c1, c2 = synced_cursors(jnp.asarray(20.0))
        assert float(c0) == 20.0
        assert float(c1) == 20.0
        assert float(c2) == 3.0  # q2 was excluded from the barrier group
