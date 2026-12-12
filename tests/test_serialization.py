"""Serialization tests for devices, controls, and chip topology."""

from __future__ import annotations

from quchip.approximations import Exact

import json
from typing import Any

import numpy as np
import pytest

from quchip import (
    Capacitive,
    ChargeDrive,
    Chip,
    ControlEquipment,
    Crosstalk,
    Delay,
    DuffingTransmon,
    FluxDrive,
    Gain,
    Gaussian,
    QuantumSequence,
    Resonator,
    SimulationResult,
    Square,
)
from quchip.control.envelopes import Envelope
from quchip.devices.base import BaseDevice
from tests.extension_guide import FrequencyModulatedMode, ModulatedCapacitive
from quchip.control.ops import DriveOp


def _assert_json_primitives(value: Any) -> None:
    if value is None or isinstance(value, (str, int, float, bool)):
        return
    if isinstance(value, list):
        for item in value:
            _assert_json_primitives(item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, str)
            _assert_json_primitives(item)
        return
    raise AssertionError(f"Non-JSON-safe value encountered: {value!r}")


def _build_chip(frame: str | float | dict[str, float] | None = "rotating") -> Chip:
    q = DuffingTransmon(
        freq=5.0,
        anharmonicity=-0.25,
        levels=3,
        label="q",
        T1=20.0,
        T2=30.0,
    )
    r = Resonator(freq=7.0, levels=5, label="r", internal_quality_factor=1e4)
    coupling = Capacitive(q, r, g=0.02)

    readout = ChargeDrive(
        target=r,
        label="readout",
    )
    flux = FluxDrive(target=q, label="flux")
    equipment = ControlEquipment(
        lines=[readout, flux],
        signal_chain=[
            Crosstalk(
                source=readout.label,
                victim=flux.label,
                beta=0.15,
                theta=0.3,
                delay=2.0,
            ),
        ],
    )

    chip = Chip(
        devices=[q, r],
        couplings=[coupling],
        label="demo",
        frame=frame,
    )
    chip.connect(equipment)
    return chip


def test_device_round_trip_is_json_safe() -> None:
    """A device's to_dict/from_dict round trip is JSON-safe and preserves its parameters."""
    device = DuffingTransmon(
        freq=5.1,
        anharmonicity=-0.3,
        levels=4,
        label="q0",
        T1=12.0,
        T2=18.0,
        thermal_occupation=0.02,
    )

    payload = device.to_dict()
    restored = DuffingTransmon.from_dict(payload)

    json.dumps(payload)
    _assert_json_primitives(payload)
    assert restored.freq == pytest.approx(device.freq)
    assert restored.anharmonicity == pytest.approx(device.anharmonicity)
    assert restored.levels == device.levels
    assert restored.label == device.label
    assert restored.thermal_occupation == pytest.approx(device.thermal_occupation)
    for levels in (3.5, "3"):
        with pytest.raises(TypeError):
            DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=levels)
        with pytest.raises(TypeError):
            BaseDevice.from_dict({**payload, "levels": levels})
        with pytest.raises(TypeError):
            device.levels = levels
    assert device.levels == 4


def test_a_saved_chip_with_baths_names_the_removal_and_the_replacements() -> None:
    """A chip saved with chip-level baths raises an error that names the replacements."""
    data = Chip([DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=2, label="q")]).to_dict()
    data["baths"] = [{"type": "quchip.chip.baths.Bath", "recipe": "thermal", "temperature": 20.0}]
    with pytest.raises(TypeError, match="Bath was removed.*thermal_occupation.*feedline.*CouplingModel"):
        Chip.from_dict(data)


def test_resonator_round_trip_preserves_internal_quality_factor() -> None:
    """A Resonator's to_dict/from_dict round trip preserves its quality factor."""
    resonator = Resonator(freq=7.2, levels=6, label="r0", internal_quality_factor=2e4)
    payload = resonator.to_dict()
    restored = Resonator.from_dict(payload)

    json.dumps(payload)
    _assert_json_primitives(payload)
    assert restored.freq == pytest.approx(resonator.freq)
    assert restored.internal_quality_factor == pytest.approx(resonator.internal_quality_factor)
    assert restored.levels == resonator.levels


def test_drive_and_equipment_round_trip_are_json_safe() -> None:
    """ControlEquipment's to_dict/from_dict round trip preserves drives and the signal chain."""
    chip = _build_chip()
    equipment = chip.control_equipment
    assert equipment is not None

    payload = equipment.to_dict()
    fresh_devices = [BaseDevice.from_dict(dev.to_dict()) for dev in chip.devices]
    restored = ControlEquipment.from_dict(
        payload,
        {dev.label: dev for dev in fresh_devices},
    )

    json.dumps(payload)
    _assert_json_primitives(payload)
    assert restored.lines[0].device_label == "r"
    assert restored.signal_chain
    assert isinstance(restored.signal_chain[0], Crosstalk)
    assert restored.signal_chain[0].beta == pytest.approx(0.15)
    assert restored.signal_chain[0].theta == pytest.approx(0.3)
    assert restored.signal_chain[0].delay == pytest.approx(2.0)


def test_signal_chain_round_trip_is_json_safe() -> None:
    """A signal chain's to_dict/from_dict round trip preserves Delay and Gain parameters."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    drive = ChargeDrive(
        target=q,
        label="q_drive",
    )
    equipment = ControlEquipment(
        lines=[drive],
        signal_chain=[
            Delay(line="q_drive", delta_t=1.5),
            Gain(line="q_drive", factor=0.2 + 0.05j),
        ],
    )

    payload = equipment.to_dict()
    fresh_q = BaseDevice.from_dict(q.to_dict())
    restored = ControlEquipment.from_dict(payload, {"q": fresh_q})

    json.dumps(payload)
    _assert_json_primitives(payload)
    assert len(restored.signal_chain) == 2
    assert isinstance(restored.signal_chain[0], Delay)
    assert isinstance(restored.signal_chain[1], Gain)
    assert restored.signal_chain[0].delta_t == pytest.approx(1.5)
    assert restored.signal_chain[1].factor == pytest.approx(0.2 + 0.05j)


def test_transform_settings_preserve_containers_and_numeric_values() -> None:
    """Saved metadata cannot be mistaken for numeric type tags."""
    from quchip.control import SignalTransform
    from quchip.declarative import setting

    class Metadata(SignalTransform, serializable=True):
        config: Any = setting()

        def apply(self, signals):
            return signals

    config = ({"array": [1, 2]}, {"complex": [1, 2]}, {"tuple": []}, {7: 1j, "units": "GHz"})
    saved = json.loads(json.dumps(Metadata(config=config).to_dict()))
    assert SignalTransform.from_dict(saved).config == config


def test_envelope_round_trip_is_json_safe() -> None:
    """A Gaussian envelope's to_dict/from_dict round trip preserves its parameters."""
    envelope = Gaussian(duration=20.0, sigmas=4.0, amplitude=0.25)
    payload = envelope.to_dict()
    restored = Envelope.from_dict(payload)

    json.dumps(payload)
    _assert_json_primitives(payload)
    assert isinstance(restored, Gaussian)
    assert restored.duration == pytest.approx(20.0)
    assert restored.sigmas == pytest.approx(4.0)
    assert restored.amplitude == pytest.approx(0.25)


@pytest.mark.parametrize(
    "frame",
    [None, "lab", "rotating", 4.75, {"q": 4.9, "r": 6.8}],
)
def test_chip_round_trip_preserves_topology_and_frame(
    frame: str | float | dict[str, float] | None,
) -> None:
    """A chip's to_dict/from_dict round trip preserves topology and every frame form."""
    chip = _build_chip(frame=frame)
    payload = chip.to_dict()
    restored = Chip.from_dict(payload)

    json.dumps(payload)
    _assert_json_primitives(payload)
    assert set(payload) >= {"label", "frame", "devices", "couplings"}
    assert "backend" not in payload
    assert "result" not in payload
    assert restored.label == chip.label
    assert len(restored.devices) == len(chip.devices)
    assert len(restored.couplings) == len(chip.couplings)
    assert restored.frame == chip.frame
    assert restored.devices[0].label == "q"
    assert restored.devices[1].label == "r"
    assert restored.couplings[0].g == pytest.approx(chip.couplings[0].g)


def test_saved_chip_rejects_unsupported_versions_and_dangling_edges() -> None:
    payload = _build_chip().to_dict()
    for version in (None, True, 0, 2):
        with pytest.raises(ValueError, match="format_version"):
            Chip.from_dict({**payload, "format_version": version})
    payload["couplings"][0]["device_a_label"] = "missing"
    with pytest.raises(ValueError, match="unknown device endpoints"):
        Chip.from_dict(payload)


def test_chip_round_trip_preserves_control_equipment() -> None:
    """A chip's to_dict/from_dict round trip preserves control equipment and crosstalk."""
    chip = _build_chip()
    restored = Chip.from_dict(chip.to_dict())

    assert restored.control_equipment is not None
    assert len(restored.control_equipment.lines) == 2
    readout = restored["r"]["readout"]
    signal = readout.signal(
        DriveOp(
            target_label="r",
            drive_label="readout",
            envelope=Square(duration=1.0, amplitude=1.0),
            freq=None,
        ),
        restored["r"],
    )
    assert readout.hamiltonian(restored["r"], signal).labels == ("r",)
    assert restored.control_equipment.signal_chain
    xt = restored.control_equipment.signal_chain[0]
    assert isinstance(xt, Crosstalk)
    assert xt.source == "readout"
    assert xt.victim == "flux"


def test_chip_round_trip_can_dress_and_simulate() -> None:
    """A deserialized chip can still be dressed and simulated end-to-end."""
    chip = _build_chip()
    restored = Chip.from_dict(chip.to_dict())
    restored.dress()

    seq = QuantumSequence(restored)
    seq.schedule(
        restored["r"]["readout"],
        envelope=Square(duration=10.0, amplitude=0.005),
        freq=restored.freq("r") + 1.0,
    )
    result = seq.simulate(tlist=np.linspace(0.0, 10.0, 101))

    assert isinstance(result, SimulationResult)
    assert restored.is_dressed
    assert not hasattr(restored, "result")
    assert not hasattr(restored, "sequence")
    assert len(result.times) == 101


def test_time_dependent_extension_round_trip_preserves_sampled_hamiltonian() -> None:
    first = FrequencyModulatedMode(5.0, 0.03, 0.2, levels=2, label="a")
    second = FrequencyModulatedMode(5.2, 0.02, 0.3, levels=2, label="b")
    coupling = ModulatedCapacitive(
        first,
        second,
        static_strength=0.01,
        modulation_amplitude=0.005,
        modulation_frequency=0.1,
        label="mc",
    )
    chip = Chip([first, second], [coupling], frame="lab", approximation=Exact())

    restored = Chip.from_dict(chip.to_dict())

    assert isinstance(restored.devices[0], FrequencyModulatedMode)
    assert isinstance(restored.couplings[0], ModulatedCapacitive)
    assert restored.couplings[0].device_a_label == "a"
    assert restored.couplings[0].device_b_label == "b"
    np.testing.assert_allclose(
        restored.hamiltonian().matrix(t=0.37),
        chip.hamiltonian().matrix(t=0.37),
        atol=1e-12,
    )
