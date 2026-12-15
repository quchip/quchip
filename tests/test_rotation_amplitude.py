"""The amplitude for a rotation angle follows θ = 2π|Σ m H||A a| on a resonant two-level transition."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from quchip import (RWA, ChargeDrive, Chip, Crosstalk, Delay, DuffingTransmon, Gaussian, GaussianDRAG, QuantumSequence)

TIGHT = {"atol": 1e-12, "rtol": 1e-10}


def transmon(levels=2, backend=None):
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=levels, label="q")
    chip = Chip([q], approximation=RWA(), frame="rotating", backend=backend)
    chip.wire(ChargeDrive(q, label="xy"))
    return chip


def excited_population(chip, envelope, options=TIGHT):
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=envelope, freq=chip.freq("q"))
    duration = float(envelope.duration)
    result = sequence.simulate(np.array([0.0, duration]), options=options)
    return float(np.asarray(result.population("q", 1))[-1])


def two_lines(*transforms, second=ChargeDrive):
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    chip = Chip([q], approximation=RWA(), frame="rotating")
    chip.wire(ChargeDrive(q, label="xy"), second(q, label="xy2"), signal_chain=list(transforms))
    return chip


def test_a_seed_through_a_delay_and_crosstalk_inverts_the_transmon():
    """A delayed line and a delayed, phase-turned crosstalk path drive one transmon; the seed's π pulse inverts it
    to the accuracy of the bare-line seed on three levels (P1 = 0.98985)."""
    envelope = Gaussian(duration=20.0)
    chip = two_lines(Delay("xy", 0.07), Crosstalk("xy", "xy2", beta=0.3, theta=0.4, delay=0.13))
    amplitude = float(chip.rotation_amplitude("q", "xy", envelope))
    bare = float(two_lines().rotation_amplitude("q", "xy", envelope))
    # The crosstalk path adds 0.3 e^{i(0.4 + 2π f 0.13)} to the direct transfer of one.
    phase = 0.4 + 2 * np.pi * float(chip.freq("q")) * 0.13
    np.testing.assert_allclose(amplitude, bare / abs(1 + 0.3 * np.exp(1j * phase)), rtol=1e-9)
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=envelope.with_params({"amplitude": amplitude}), freq=chip.freq("q"))
    result = sequence.simulate(np.array([0.0, 20.5]), options=TIGHT)
    assert abs(float(np.asarray(result.population("q", 1))[-1]) - 0.98985) < 5e-3


@pytest.mark.validation
@pytest.mark.optional_backend
def test_drag_quadrature_changes_the_rotation_as_an_independent_integration_predicts():
    """With β = 1 ns the π amplitude no longer inverts the transition. P1 matches a SciPy integration of
    H̃/ħ = π(s m σ₊ + s* m* σ₋), with m = i and s = I + iβ dI/dt. dynamiqs evaluates the envelope exactly."""
    dq = pytest.importorskip("dynamiqs")
    chip = transmon(backend="dynamiqs")
    duration, beta = 20.0, 1.0
    amplitude = float(chip.rotation_amplitude("q", "xy", Gaussian(duration=duration, sigmas=3.0)))
    envelope = GaussianDRAG(duration=duration, sigmas=3.0, beta=beta, amplitude=amplitude)
    m = complex(np.asarray(chip.drive_matrix_elements("q")["xy"]))

    def rhs(t, psi):
        s = complex(np.asarray(envelope.value(np.asarray(t))))
        # Rows are |0⟩ and |1⟩, and σ₊ = |1⟩⟨0|.
        h = np.pi * np.array([[0, np.conj(s * m)], [s * m, 0]])
        return -1j * (h @ psi)

    final = solve_ivp(rhs, (0.0, duration), np.array([1, 0], dtype=complex), method="DOP853",
                      rtol=1e-12, atol=1e-13).y[:, -1]
    expected = abs(final[1]) ** 2
    assert expected < 0.95
    population = excited_population(chip, envelope, {"method": dq.method.Tsit5(rtol=1e-12, atol=1e-13)})
    np.testing.assert_allclose(population, expected, rtol=0, atol=1e-9)
