"""Exact diagonalization and unsupported routes for effective terms."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla
from scipy.constants import e, h, hbar

from quchip import Chip, EffectiveTerms, Resonator, eliminate

C_Q, C_R, C_G, L_R, L_J = 90e-15, 400e-15, 6e-15, 1.2e-9, 11e-9
CAPACITANCE = np.array([[C_Q + C_G, -C_G], [-C_G, C_R + C_G]])
JOSEPHSON = (hbar / (2 * e)) ** 2 / L_J / h / 1e9  # GHz


def _modes():
    """Return linear mode frequencies in GHz and each mode's reduced junction phase."""
    omega2, vectors = sla.eigh(np.diag([1 / L_J, 1 / L_R]), CAPACITANCE)
    freqs = np.sqrt(omega2) / (2 * np.pi * 1e9)
    flux = vectors[0]
    participations = flux**2 / (L_J * omega2)
    return freqs, np.sign(flux) * np.sqrt(participations * freqs / (2 * JOSEPHSON))


def _quadrature(levels, mode):
    """Return a + a† of one mode on the product space of ``levels``."""
    lower = np.diag(np.sqrt(np.arange(1.0, levels[mode])), 1)
    factors = [np.eye(level) for level in levels]
    factors[mode] = lower + lower.T
    return np.kron(*factors)


def _black_box(levels, *, extra_devices=()):
    """Linear modes q and r plus -E_J [cos(phi) - 1 + phi^2 / 2] on their Fock product space."""
    freqs, phases = _modes()
    phase = phases[0] * _quadrature(levels, 0) + phases[1] * _quadrature(levels, 1)
    junction = -JOSEPHSON * (sla.cosm(phase) - np.eye(phase.shape[0]) + phase @ phase / 2)
    modes = [
        Resonator(freq=freqs[0], levels=levels[0], label="q"),
        Resonator(freq=freqs[1], levels=levels[1], label="r", internal_quality_factor=1.5e4),
    ]
    terms = EffectiveTerms(("q", "r"), tuple(levels), 0.5 * (junction + junction.T), label="junctions",
                           notes=("Exact junction cosine.",))
    return Chip([*modes, *extra_devices], effective_terms=[terms])


def _spectrum(chip, count):
    return np.linalg.eigvalsh(np.asarray(chip.hamiltonian().matrix()))[:count]


@pytest.mark.unit
def test_effective_terms_reduction_rejects_unsupported_routes_and_unknown_labels():
    """Only the exact route is implemented, and an unknown label names every target kind."""
    chip = _black_box((4, 3))

    with pytest.raises(NotImplementedError, match="method='exact' only"):
        eliminate(chip, "junctions")
    with pytest.raises(KeyError, match="no device, coupling or effective terms"):
        eliminate(chip, "unknown", method="exact")


def test_exact_reduction_diagonalizes_the_terms_and_keeps_the_spectrum():
    """The retained chip is diagonal in its product basis, keeps its spectrum and reports its dressed values."""
    chip = _black_box((8, 4))
    source_matrix = np.asarray(chip.hamiltonian().matrix())
    kerr = chip.kerr_matrix()

    result = eliminate(chip, "junctions", method="exact")
    reduced = result.chip
    matrix = np.asarray(reduced.hamiltonian().matrix())

    # A unitary change of coordinates: eigvalsh roundoff on GHz-scale entries is below 1e-10.
    np.testing.assert_allclose(_spectrum(reduced, 20), _spectrum(chip, 20), atol=1e-10)
    np.testing.assert_allclose(matrix, np.diag(np.diag(matrix)), atol=1e-10)
    np.testing.assert_array_equal(np.asarray(chip.hamiltonian().matrix()), source_matrix)
    assert [device.label for device in reduced.devices] == ["q", "r"]
    params = result.effective_params
    assert float(params["q"]["freq_after"]) == pytest.approx(float(chip.freq("q")), abs=1e-10)
    assert float(params["q"]["anharmonicity"]) == pytest.approx(float(kerr["q", "q"]), abs=1e-10)
    assert float(params["q"]["cross_kerr"]["r"]) == pytest.approx(float(kerr["q", "r"]), abs=1e-10)
    assert float(params["r"]["cross_kerr"]["q"]) == pytest.approx(float(kerr["q", "r"]), abs=1e-10)
    notes = reduced.physics_notes()["effective:retained_junctions"]
    assert "junctions: Exact junction cosine." in notes
    assert any(note.startswith("Diagonalized effective terms 'junctions' exactly") for note in notes)
    assert "retained_junctions : q (8), r (4)" in reduced.describe()
