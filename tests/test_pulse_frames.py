"""Pulse frames: which device's virtual-Z phase a scheduled carrier follows."""

from __future__ import annotations

import numpy as np
import pytest

from quchip import (
    ChargeDrive,
    Chip,
    DuffingTransmon,
    FluxDrive,
    ParametricDrive,
    PhaseDrive,
    PortNetwork,
    QuantumSequence,
    Resonator,
    RWA,
    Square,
    TunableCapacitive,
    TwoPhotonDrive,
)
from quchip.control.field import CoherentInput


@pytest.mark.unit
def test_vz_shifts_each_carrier_in_its_frame_and_no_other_pulse():
    """vz(q1) shifts every carrier in q1's frame on any line, but no unframed or baseband pulse. Bad frames raise."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.24, levels=3, label="q1")
    coupling = TunableCapacitive(q0, q1, g_0=0.01, label="tc")
    network = PortNetwork(label="line")
    network.port("feed", target=q1, rate=0.001)
    chip = Chip([q0, q1], couplings=[coupling], port_network=network)
    chip.wire(ChargeDrive(q0, label="xy0"), PhaseDrive(q0, label="ph0"), FluxDrive(q1, label="z1"),
              ParametricDrive(coupling, label="pump"))
    seq = QuantumSequence(chip)
    seq.vz("q1", 0.5)
    pulse = Square(duration=10.0, amplitude=0.01)
    seq.charge("q0", envelope=pulse, freq=5.2, frame=q1)
    seq.phase("q0", envelope=pulse, freq=5.2, frame="q1")
    seq.flux("q1", envelope=pulse)
    for line in ("pump", CoherentInput("feed")):
        seq.schedule(line, envelope=pulse, freq=0.2)
        seq.schedule(line, envelope=pulse, freq=0.2, frame="q1")
    shifted, unshifted = ("q1", 0.5), (None, 0.0)
    expected = [shifted, shifted, unshifted] + [unshifted, shifted] * 2
    assert [(op.frame, op.phase_offset) for op in seq.scheduled_ops] == expected
    with pytest.raises(ValueError, match="A frame requires a carrier"):
        seq.schedule("z1", envelope=pulse, frame="q1")
    with pytest.raises(ValueError, match="Frame 'xy0' is not a device"):
        seq.schedule("xy0", envelope=pulse, freq=5.2, frame="xy0")


def _two_photon_sequence(levels: int, *extra: Resonator) -> QuantumSequence:
    cavity = Resonator(freq=5.0, levels=levels, label="cav")
    chip = Chip([cavity, *extra], frame="rotating", approximation=RWA(), backend="qutip")
    chip.wire(TwoPhotonDrive(cavity, label="pump"), ChargeDrive(cavity, label="xy"))
    return QuantumSequence(chip)


def test_vz_between_two_photon_pumps_reverses_the_squeeze():
    """Under RWA, pump, vz(π/2), pump equals pump, pump(phase=π): the second pump undoes the first."""
    pulse = Square(duration=40.0, amplitude=0.002)

    def final_state(angle, phase):
        seq = _two_photon_sequence(levels=8)
        seq.schedule("pump", envelope=pulse, freq=10.0)
        seq.vz("cav", angle)
        seq.schedule("pump", envelope=pulse, freq=10.0, phase=phase)
        result = seq.simulate(tlist=[0.0, 80.0], states="final", options={"atol": 1e-10, "rtol": 1e-8})
        return result.final_state.full().ravel()

    virtual = final_state(np.pi / 2, 0.0)
    np.testing.assert_allclose(virtual, final_state(0.0, np.pi), rtol=0, atol=1e-8)
    assert abs(virtual[0]) ** 2 == pytest.approx(1.0, abs=1e-8)
