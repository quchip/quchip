"""Target-dispatched ``eliminate()`` preserves the bridge's control capability."""

from __future__ import annotations

import numpy as np
import pytest

from quchip import (
    Capacitive,
    ChargeDrive,
    Chip,
    ControlEquipment,
    DuffingTransmon,
    ParametricDrive,
    Resonator,
    TunableCapacitive,
)
from quchip.transformations import eliminate


def _bridge_chip(direct_g=None):
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.24, levels=3, label="q1")
    bus = Resonator(freq=6.3, levels=4, label="bus")
    couplings = [Capacitive(q0, bus, g=0.08, label="leg0"), Capacitive(q1, bus, g=0.08, label="leg1")]
    if direct_g is not None:
        couplings.append(Capacitive(q0, q1, g=direct_g, label="direct"))
    return Chip([q0, q1, bus], couplings=couplings)


@pytest.mark.validation
def test_bridge_chain_retains_each_mediated_contribution():
    """Successive fixed buses contribute distinct mediated edges without counting the first twice."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.24, levels=3, label="q1")
    b1 = Resonator(freq=6.3, levels=4, label="b1")
    b2 = Resonator(freq=6.8, levels=4, label="b2")
    couplings = [
        Capacitive(q0, b1, g=0.08, label="leg0b1"),
        Capacitive(q1, b1, g=0.08, label="leg1b1"),
        Capacitive(q0, b2, g=0.06, label="leg0b2"),
        Capacitive(q1, b2, g=0.06, label="leg1b2"),
    ]
    chip = Chip([q0, q1, b1, b2], couplings=couplings)

    step1 = eliminate(chip, "b1")
    step2 = eliminate(step1.chip, "b2")

    assert {edge.label for edge in step2.chip.couplings} == {"elim_b1", "elim_b2"}
    assert all(type(edge) is Capacitive for edge in step2.chip.couplings)
    assert step2.effective_params["exchange"]["coupling"] == "elim_b2"

    # J1: bare-frequency bridge exchange from eliminating b1 first.
    j1 = 0.08 * 0.08 / 2 * (1 / (5.0 - 6.3) + 1 / (5.2 - 6.3))
    # Eliminating b1 also Lamb-shifts q0/q1 (freq_after = freq + g**2/delta) —
    # documented sequential-composition behavior — so J2 uses those shifted
    # frequencies, not the bare ones.
    q0_after_b1 = 5.0 + 0.08**2 / (5.0 - 6.3)
    q1_after_b1 = 5.2 + 0.08**2 / (5.2 - 6.3)
    j2 = 0.06 * 0.06 / 2 * (1 / (q0_after_b1 - 6.8) + 1 / (q1_after_b1 - 6.8))
    assert np.isclose(sum(float(edge.g) for edge in step2.chip.couplings), j1 + j2)


def _readout_chip():
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    coupling = Capacitive(q, r, g=0.05, label="cap0")
    probe = ChargeDrive(r, label="probe")
    chip = Chip([q, r], couplings=[coupling], control_equipment=ControlEquipment([probe]))
    return chip, q, r, coupling


def test_coupling_target_raises_on_pump_targeting_eliminated_coupling():
    """A ParametricDrive pumping the eliminated coupling with no retarget rule raises ValueError."""
    # ParametricDrive only accepts a modulable coupling (parametric_interaction hook),
    # so the doomed pump here targets a TunableCapacitive edge, not a plain Capacitive.
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    tc = TunableCapacitive(q, r, g_0=0.05, label="tc0")
    pump = ParametricDrive(tc, label="pump")
    wired = Chip([q, r], couplings=[tc], control_equipment=ControlEquipment([pump]))
    message = r"pumps the eliminated coupling 'tc0'.*chip\.unwire\('pump'\).*or keep the coupling"
    with pytest.raises(ValueError, match=message):
        eliminate(wired, "tc0")


def test_dispatch_takes_objects_and_rejects_unknown_targets_and_local_couplings():
    """eliminate() takes a device or a coupling object, and rejects an unknown label and local=True on a coupling."""
    chip, _, r, coupling = _readout_chip()
    with pytest.raises(KeyError, match="'nothing' names no device, coupling or effective terms on chip"):
        eliminate(chip, "nothing")
    with pytest.raises(NotImplementedError, match="local=True does not support coupling targets"):
        eliminate(chip, "cap0", local=True)
    assert eliminate(chip, coupling).chip.couplings == ()
    bridge = _bridge_chip()
    assert [device.label for device in eliminate(bridge, bridge["bus"], local=True).chip.devices] == ["q0", "q1"]
