"""Convenience API tests for chip accumulator and diagnostics."""

from __future__ import annotations

import warnings

import pytest

from quchip import AccuracyWarning
from quchip.chip.chip import Chip
from quchip.chip.couplings import Capacitive
from quchip.control.equipment import ControlEquipment
from quchip.control.signal import Crosstalk, Delay, Gain
from quchip.control.drive import ChargeDrive, ParametricDrive
from quchip.devices.resonator import Resonator
from quchip.devices.transmon.duffing import DuffingTransmon


pytestmark = pytest.mark.unit


def _two_device_chip() -> Chip:
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    coupling = Capacitive(q, r, g=0.02)
    return Chip([q, r], [coupling], label="my_chip")


def test_chip_status_prints_dashboard_and_returns_none(capsys: pytest.CaptureFixture[str]) -> None:
    """chip.status() prints a dashboard covering label, devices, couplings, frame, and control equipment."""
    chip = _two_device_chip()

    ret = chip.status()
    out = capsys.readouterr().out

    assert ret is None
    assert "my_chip" in out
    assert "q" in out
    assert "r" in out
    assert "Capacitive" in out
    assert "frame" in out.lower()
    assert "dressed" in out.lower()
    assert "control equipment" in out.lower()


def test_rejected_wire_leaves_the_earlier_equipment() -> None:
    """A wire() that a static coupling rejects keeps the earlier lines and connects no new drive."""
    f = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3, label="f")
    r = Resonator(freq=6.0, levels=3, label="r")
    chip = Chip([f, r], [Capacitive("f", "r", g=0.05, label="static_edge")])
    earlier = chip.wire(ChargeDrive(f, label="d0"))

    for _ in range(2):
        with pytest.raises(TypeError, match="Capacitive is not modulable"):
            chip.wire(ChargeDrive("f", label="d1"), ParametricDrive("static_edge"))

    assert chip.control_equipment is earlier
    assert [line.label for line in chip.control_equipment.lines] == ["d0"]
    assert [d.label for d in f.connected_drives] == ["d0"]
    assert r.connected_drives == []

    chip.wire(ChargeDrive("f", label="d1"))
    assert [line.label for line in chip.control_equipment.lines] == ["d1"]


@pytest.mark.parametrize("unknown", ["source", "victim", "gain"])
def test_incomplete_line_diagnostic_precedes_any_change_to_the_equipment(unknown):
    chip = _two_device_chip()
    old = chip.wire(ChargeDrive("q", label="x"))
    replacement = ChargeDrive("r", label="y")
    transform = {"source": Crosstalk("typo", "y", .3), "victim": Crosstalk("y", "typo", .3),
                 "gain": Gain("typo", 2.)}[unknown]
    proposed = ControlEquipment([replacement], signal_chain=[transform])
    message = r"Signal chain references drive 'typo' not in equipment\. Available: \['y'\]"
    with pytest.raises(ValueError, match=message):
        chip.wire(replacement, signal_chain=[transform])
    assert chip.control_equipment is old
    with warnings.catch_warnings():
        warnings.simplefilter("error", AccuracyWarning)
        with pytest.raises(AccuracyWarning, match="typo.*complete path"):
            chip.connect(proposed)
    assert chip.control_equipment is old
    assert [line.label for line in chip["q"].connected_drives] == ["x"]
    assert not chip["r"].connected_drives
    with pytest.warns(AccuracyWarning, match="typo.*complete path"):
        chip.connect(proposed)
    assert chip.control_equipment is proposed


def test_chip_unwire_removes_line_and_chain_references() -> None:
    """Unwiring a line removes it and every signal-chain entry referencing it, leaving unrelated entries."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    q2 = DuffingTransmon(freq=5.3, anharmonicity=-0.24, levels=3, label="q2")
    d1 = ChargeDrive(q, label="d1")
    d2 = ChargeDrive(q2, label="d2")
    chip = Chip([q, q2])
    chip.wire(d1, d2, signal_chain=[Delay("d1", delta_t=1.0), Crosstalk("d1", "d2", beta=0.02), Gain("d2", 2.0)])

    removed = chip.unwire("d1")

    assert removed is d1
    ce = chip.control_equipment
    assert [line.label for line in ce.lines] == ["d2"]
    # Every transform referencing d1 is gone; the untouched Gain on d2 stays.
    assert [type(t).__name__ for t in ce.signal_chain] == ["Gain"]


def test_chip_unwire_accepts_object_and_detaches_last_line() -> None:
    """Unwiring the last remaining line by object clears control_equipment to None."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    d1 = ChargeDrive(q, label="d1")
    chip = Chip([q])
    chip.wire(d1)

    removed = chip.unwire(d1)

    assert removed is d1
    assert chip.control_equipment is None


def test_chip_unwire_unknown_label_raises() -> None:
    """Unwiring a label that is not wired raises ValueError."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    chip = Chip([q])
    chip.wire(ChargeDrive(q, label="d1"))
    with pytest.raises(ValueError, match="No control line labeled 'nope'"):
        chip.unwire("nope")


def test_chip_disconnect_detaches_and_returns_equipment_for_reconnect() -> None:
    """disconnect() detaches the control equipment and returns it intact for a later connect()."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    d1 = ChargeDrive(q, label="d1")
    chip = Chip([q])
    wired = chip.wire(d1)

    detached = chip.disconnect()

    assert [line.label for line in detached.lines] == [line.label for line in wired.lines]
    assert chip.control_equipment is None

    with pytest.raises(ValueError, match="nothing is wired"):
        chip.disconnect()

    chip.connect(detached)
    assert chip.control_equipment is detached
