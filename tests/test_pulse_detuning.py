"""Start-referenced carrier detuning of scheduled pulses."""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from quchip import ChargeDrive, Chip, QuantumSequence, Qubit, RWA, Square


def test_detuned_pulse_pair_matches_analytic_evolution_at_every_gap():
    """Start-referenced square pulses have the same analytic propagator at each start time."""
    q = Qubit(freq=5.0, label="q")
    chip = Chip([q], frame="rotating", approximation=RWA(), backend="qutip")
    chip.wire(ChargeDrive(q, label="xy"))
    duration, amplitude, detuning = 20.0, 0.017, 0.006
    pulse = Square(duration=duration, amplitude=amplitude)
    options = {"atol": 1e-11, "rtol": 1e-9}

    # In the qubit frame, H01 = -iπ A exp(2πi δτ). Transforming with
    # R(τ) = diag(1, exp(-2πi δτ)) gives Hc = π A i(a†-a) - 2π δ n.
    # The propagator R(T) exp(-i Hc T) is exact for the declared two-level RWA.
    number = np.diag([0.0, 1.0])
    rotating = np.diag([1.0, np.exp(-2j * np.pi * detuning * duration)])
    constant = np.pi * amplitude * np.array([[0, -1j], [1j, 0]]) - 2 * np.pi * detuning * number
    propagator = rotating @ expm(-1j * constant * duration)
    reference = propagator @ propagator @ np.array([1.0, 0.0])

    def final_state(gap, carrier):
        seq = QuantumSequence(chip)
        for start in (0.0, duration + gap):
            if carrier == "fixed":
                seq.schedule("xy", envelope=pulse, freq=q.freq + detuning, start_time=start)
            else:
                phase = -2 * np.pi * detuning * start if carrier == "fixed by hand" else 0.0
                seq.schedule("xy", envelope=pulse, freq=q.freq, detuning=detuning,
                             phase=phase, start_time=start)
        result = seq.simulate(tlist=[0.0, 2 * duration + gap], states="final", options=options)
        return result.final_state.full().ravel()

    # Idle evolution vanishes in this frame. The bound allows accumulated solver error.
    for gap in (0.0, 13.0, 50.0):
        np.testing.assert_allclose(final_state(gap, "start"), reference, atol=1e-7, rtol=0)
    # A fixed oscillator has phase -2πδ t0 relative to a start-referenced pulse.
    np.testing.assert_allclose(final_state(50.0, "fixed"), final_state(50.0, "fixed by hand"),
                               atol=1e-7, rtol=0)
