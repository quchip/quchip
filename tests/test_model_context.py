"""Explicit model context and stable device identities."""

import pytest

from quchip import Capacitive, ChargeDrive, Chip, DuffingTransmon, QuantumSequence, Resonator, Square


pytestmark = pytest.mark.unit


def test_default_pulse_carrier_uses_the_sequence_chip_and_is_captured() -> None:
    """A shared device gets chip-specific default carriers that later edits do not retune."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=3, label="q")
    r = Resonator(freq=6.0, levels=3, label="r")
    first = Chip([q])
    second = Chip([q, r], [Capacitive(q, r, g=0.08, label="qr")])
    drive = ChargeDrive(q, label="xy")
    first.wire(drive)
    second.wire(drive)
    seq_first, seq_second = QuantumSequence(first), QuantumSequence(second)
    for seq in (seq_first, seq_second):
        with pytest.warns(UserWarning, match="A pulse without freq"):
            seq.charge(q, envelope=Square(duration=10.0, amplitude=0.02))
    f_first, f_second = first.freq(q), second.freq(q)
    assert seq_first.parameters["pulse.0.freq"] == pytest.approx(f_first)
    assert seq_second.parameters["pulse.0.freq"] == pytest.approx(f_second)
    assert abs(float(f_first - f_second)) > 1e-3

    q.freq = 5.1
    assert seq_second.parameters["pulse.0.freq"] == pytest.approx(f_second)


def test_coupling_label_binding_validates_all_endpoints_before_binding() -> None:
    """A failed chip construction leaves an unresolved coupling unchanged."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, label="q")
    coupling = Capacitive("q", "missing", g=0.02)
    with pytest.raises(ValueError, match="missing"):
        Chip([q], [coupling])
    assert coupling.device_a == "q"
    assert coupling.device_b == "missing"


def test_shared_device_scheduling_uses_only_the_current_chips_wiring() -> None:
    """Shared devices do not merge the schedules or line choices of their chips."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, label="q")
    first, second = Chip([q]), Chip([q])
    first.wire(ChargeDrive(q, label="first"))
    second.wire(ChargeDrive(q, label="second"))
    for chip, label in ((first, "first"), (second, "second")):
        seq = QuantumSequence(chip)
        seq.charge(q, envelope=Square(duration=10.0), freq=5.0)
        seq.schedule(q, envelope=Square(duration=5.0), freq=5.0)
        assert [op.drive_label for op in seq.scheduled_ops] == [label, label]
        assert seq.channel_cursors == {("q", label): 15.0}
