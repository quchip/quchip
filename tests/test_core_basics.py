"""Building, reading and saving a chip, which the core-only lane runs without the optional libraries."""

from __future__ import annotations

import json

import pytest

from quchip import Capacitive, ChargeDrive, Chip, ControlEquipment, DuffingTransmon, PortNetwork, Resonator

pytestmark = pytest.mark.unit


def _chip() -> Chip:
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3, T1=30_000.0, label="q")
    readout = Resonator(freq=6.8, levels=3, label="r")
    feedline = PortNetwork(label="feedline")
    coupler = feedline.port("coupler", target=readout, external_quality_factor=6800)
    feedline.expose("port", at=coupler)
    return Chip(
        [qubit, readout],
        [Capacitive(qubit, readout, g=0.06, label="qr")],
        control_equipment=ControlEquipment([ChargeDrive(qubit, label="xy")]),
        port_network=feedline,
    )


def test_chip_builds_from_devices_couplings_ports_and_drives():
    """A chip holds its devices, couplings, port network and drives by label."""
    chip = _chip()
    assert [device.label for device in chip.devices] == ["q", "r"]
    assert [device.levels for device in chip.devices] == [3, 3]
    assert chip.coupling("qr").g == 0.06
    assert [drive.label for drive in chip.control_equipment.lines] == ["xy"]
    assert [port.label for port in chip.ports] == ["coupler"]


def test_parameters_and_with_params_give_a_new_chip():
    """with_params returns a chip with the new values and leaves the parameters of the original unchanged."""
    chip = _chip()
    assert chip.parameters["q.freq"] == 5.0
    assert chip.parameters["qr.g"] == 0.06
    changed = chip.with_params({"q.freq": 5.1, "qr.g": 0.05})
    assert changed.parameters["q.freq"] == 5.1
    assert changed.parameters["qr.g"] == 0.05
    assert chip.parameters["q.freq"] == 5.0
    assert set(changed.parameters) == set(chip.parameters)


def test_to_dict_round_trip_keeps_the_parameters():
    """A chip saved with to_dict and loaded with from_dict through JSON has the same parameters."""
    chip = _chip().with_params({"q.anharmonicity": -0.25})
    restored = Chip.from_dict(json.loads(json.dumps(chip.to_dict())))
    assert dict(restored.parameters) == dict(chip.parameters)
    assert [device.label for device in restored.devices] == ["q", "r"]
