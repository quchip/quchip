"""Frame resolution and simulation-time frame integration tests.

These tests validate the frame abstraction:
- ``resolve_frame`` converts user-facing frame specs into ``ResolvedFrame``.
- ``simulate`` consumes resolved frames through ``SolveProblem`` state.
"""

from __future__ import annotations

import numpy as np
import pytest

from quchip.chip.chip import Chip
from quchip.chip.couplings import Capacitive
from quchip.chip.port_network import PortNetwork
from quchip.devices.resonator import Resonator
from quchip.devices.transmon.duffing import DuffingTransmon
from quchip.engine.frames import resolve_frame


pytestmark = pytest.mark.unit


@pytest.fixture
def coupled_chip():
    """Return a coupled transmon-resonator chip plus device handles."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=5, label="r")
    coupling = Capacitive(q, r, g=0.02)
    chip = Chip([q, r], [coupling])
    return chip, q, r


def test_resolve_frame_float_applies_shared_reference(coupled_chip) -> None:
    """A float frame spec applies the same reference frequency to every device."""
    chip, _, _ = coupled_chip
    resolved = resolve_frame(chip, 5.2)
    assert resolved.mode == "float"
    assert resolved.frequencies == {"q": 5.2, "r": 5.2}


def test_resolve_frame_dict_supports_device_keys_and_missing_defaults(coupled_chip) -> None:
    """A dict frame spec keys by device object and defaults omitted devices to zero."""
    chip, q, _ = coupled_chip
    resolved = resolve_frame(chip, {q: 5.1})
    assert resolved.mode == "dict"
    assert resolved.frequencies["q"] == pytest.approx(5.1)
    assert resolved.frequencies["r"] == pytest.approx(0.0)


def test_frame_info_of_a_chip_without_a_frame_needs_no_solver(coupled_chip) -> None:
    """frame_info() reports the frame of a solve without pulses, rotating or planned, with no solver library."""
    chip, _, _ = coupled_chip
    assert chip.frame is None
    assert chip.frame_info() == pytest.approx({"q": chip.freq("q"), "r": chip.freq("r")})
    # Both resonators share one hanger feedline, so its ports do not fit the rotating frame and the planned one is used.
    resonators = [Resonator(freq=freq, levels=2, label=f"r{index}") for index, freq in enumerate((7.0, 7.2), 1)]
    line = PortNetwork(label="feedline")
    right = [line.port(f"{mode.label}_right", target=mode, rate=np.pi * 1e-3) for mode in resonators]
    left = [line.port(f"{mode.label}_left", target=mode, rate=np.pi * 1e-3) for mode in resonators]
    line.cascade(*right)
    line.cascade(*reversed(left))
    line.expose("in", input=right[0], output=left[0])
    line.expose("out", input=left[-1], output=right[-1])
    hanger = Chip(resonators, port_network=line)
    assert hanger.frame_info() == pytest.approx({"r1": 7.0, "r2": 7.0})
