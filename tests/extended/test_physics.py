"""State reduction, coherent and thermal distributions, and flux-drive population invariance."""

from __future__ import annotations

import numpy as np

from quchip.backend.protocol import Backend
from quchip.chip.chip import Chip
from quchip.chip.couplings import Capacitive
from quchip.control.drive import FluxDrive
from quchip.control.envelopes import Square
from quchip.control.equipment import ControlEquipment
from quchip.devices.resonator import Resonator
from quchip.devices.transmon.duffing import DuffingTransmon
from quchip.dynamics.solve import simulate
from quchip.control.ops import DriveOp


def test_reduced_state_after_swap(backend: Backend) -> None:
    """At t = 1/(4g) a resonant exchange moves the excitation out of the first transmon."""
    q0, q1 = [DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label=label) for label in ("q0", "q1")]
    g = 0.01
    chip = Chip([q0, q1], [Capacitive(q0, q1, g=g)], frame="lab")
    times = np.linspace(0, 1 / (4 * g), 201)
    result = simulate(chip, [], times, initial_state=chip.bare_state(q0=1))
    reduced = result.reduced_state(times[-1], "q0")
    np.testing.assert_allclose(backend.to_array(reduced), np.diag([1., 0., 0.]), atol=1e-5)


def test_poisson_distribution() -> None:
    """The first five Fock populations of a coherent state follow a Poisson law of mean |α|²."""
    from math import factorial

    alpha = 2.0
    state = Resonator(freq=6.0, levels=20, label="r").coherent_state(alpha)
    mean = abs(alpha)**2
    expected = [np.exp(-mean) * mean**n / factorial(n) for n in range(5)]
    np.testing.assert_allclose(abs(np.asarray(state).ravel()[:5])**2, expected, atol=1e-6, rtol=0)


def test_thermal_occupation() -> None:
    """Thermal relaxation gives the Boltzmann ratio between the lowest two levels."""
    from quchip.utils.constants import k_B

    freq, temperature = 5.0, 100.0
    ratio = np.exp(-freq / (k_B * temperature))
    q = DuffingTransmon(freq=freq, anharmonicity=-0.25, levels=3, label="q", T1=500.,
                        thermal_occupation=ratio / (1 - ratio))
    result = simulate(Chip([q], frame="rotating"), [], np.linspace(0, 5000., 501))
    p0, p1 = result.final_population(q, 0), result.final_population(q, 1)
    assert p0 > 0.01
    np.testing.assert_allclose(p1 / p0, ratio, rtol=1e-3, atol=0)


def test_flux_drive_preserves_fock_populations() -> None:
    """A diagonal flux drive preserves a single excitation throughout the pulse."""
    q = DuffingTransmon(freq=5., anharmonicity=-0.2, levels=4, label="q")
    drive = FluxDrive(target=q)
    chip = Chip([q], control_equipment=ControlEquipment(lines=[drive]))
    pulse = DriveOp(target_label="q", envelope=Square(amplitude=0.1, duration=200),
                    freq=5.3, start_time=0., drive_label=drive.label)
    result = simulate(chip, [pulse], np.linspace(0, 200, 1001), initial_state=chip.bare_state(q=1))
    np.testing.assert_allclose(result.population(q, 1), 1., atol=2e-5, rtol=0)
