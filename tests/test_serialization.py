"""Versioned topology and time-dependent extension round trips."""

from __future__ import annotations

from quchip.approximations import Exact

import json

import numpy as np
import pytest

from quchip import Capacitive, Chip, DuffingTransmon, Resonator
from tests.extension_guide import FrequencyModulatedMode, ModulatedCapacitive


def test_a_saved_chip_with_baths_names_the_removal_and_the_replacements() -> None:
    """A chip saved with chip-level baths raises an error that names the replacements."""
    data = Chip([DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=2, label="q")]).to_dict()
    data["baths"] = [{"type": "quchip.chip.baths.Bath", "recipe": "thermal", "temperature": 20.0}]
    with pytest.raises(TypeError, match="Bath was removed.*thermal_occupation.*feedline.*CouplingModel"):
        Chip.from_dict(data)


def test_saved_chip_rejects_unsupported_versions_and_dangling_edges() -> None:
    """A saved coupling requires a known endpoint and an exact integer format version."""
    a, b = [Resonator(freq=f, levels=2, label=k) for k, f in (("a", 5.), ("b", 7.))]
    payload = Chip([a, b], [Capacitive(a, b, g=.02)]).to_dict()
    for version in (None, True, 0, 2):
        with pytest.raises(ValueError, match="format_version"):
            Chip.from_dict({**payload, "format_version": version})
    payload["couplings"][0]["device_a_label"] = "missing"
    with pytest.raises(ValueError, match="unknown device endpoints"):
        Chip.from_dict(payload)


def test_time_dependent_extension_round_trip_preserves_sampled_hamiltonian() -> None:
    """JSON preserves the dynamic device and coupling terms at a nonzero time."""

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

    restored = Chip.from_dict(json.loads(json.dumps(chip.to_dict())))

    assert isinstance(restored.devices[0], FrequencyModulatedMode)
    assert isinstance(restored.couplings[0], ModulatedCapacitive)
    assert restored.couplings[0].device_a_label == "a"
    assert restored.couplings[0].device_b_label == "b"
    np.testing.assert_allclose(
        restored.hamiltonian().matrix(t=0.37),
        chip.hamiltonian().matrix(t=0.37),
        atol=1e-12,
    )
