"""FluxDrive channel generation, signal-chain composition, and population preservation."""

from __future__ import annotations

import numpy as np
import pytest

from quchip.algebra.array import array_kernel

from quchip import Chip, ControlEquipment, DuffingTransmon, Square
from quchip.control.drive import FluxDrive
from quchip.dynamics.solve import simulate
from quchip.control.ops import DriveOp


def test_flux_drive_rabi():
    """An on-resonance flux drive causes no transitions from the ground state (n_hat|0>=0)."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=4, label="q")
    d = FluxDrive(target=q)
    chip = Chip(devices=[q], control_equipment=ControlEquipment(lines=[d]))
    tlist = np.linspace(0, 50, 301)

    drive_op = DriveOp(
        target_label="q",
        envelope=Square(amplitude=0.02, duration=50),
        freq=5.0,
        start_time=0.0,
        drive_label=d.label,
    )

    result = simulate(chip, [drive_op], tlist)

    pops = result.populations
    p0 = pops[(0,)]
    assert p0[-1] > 0.99, f"FluxDrive on ground state should not cause transitions, but P(|0>) at t=50 is {p0[-1]:.4f}"


@pytest.mark.validation
def test_longitudinal_phase_matches_integrated_frequency():
    """A longitudinal tone gives the analytic relative phase without changing populations."""
    from quchip import QuantumSequence

    q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=2, label="q")
    drive = FluxDrive(q)
    chip = Chip([q], frame={"q": 5.0})
    chip.wire(drive)
    sequence = QuantumSequence(chip)
    amplitude, frequency, duration = 0.02, 0.1, 3.0
    sequence.schedule(drive, envelope=Square(duration=duration, amplitude=amplitude), freq=frequency)
    initial = (array_kernel().basis(2, 0) + array_kernel().basis(2, 1)) / np.sqrt(2)
    options = {"atol": 1e-10, "rtol": 1e-9}
    result = sequence.simulate(tlist=[0.0, duration], initial_state=initial, states="final", options=options)
    state = np.asarray(chip.backend.to_array(result.final_state)).ravel()
    phase = amplitude * np.sin(2 * np.pi * frequency * duration) / frequency
    expected = np.array([1.0, np.exp(-1j * phase)]) / np.sqrt(2)
    # Integrating the sinusoidal frequency gives this phase; tolerance exceeds solver settings.
    np.testing.assert_allclose(np.outer(state, state.conj()), np.outer(expected, expected.conj()), atol=2e-8)
