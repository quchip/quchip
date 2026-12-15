"""The statics eigensystem against the chip's own lab-frame Hamiltonian, and its limits at ties and asymmetries."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from quchip import Capacitive, Chip, DuffingTransmon, Exact, Resonator, eliminate

pytestmark = pytest.mark.filterwarnings("ignore::quchip.AccuracyWarning")

DYNAMIQS = pytest.mark.optional_backend


@pytest.mark.unit
def test_exact_elimination_keeps_an_exchange_below_the_tidy_up_of_qutip() -> None:
    """Modes detuned by 2e-15 GHz with g = 1e-15 GHz: the lifted |1> of an exact elimination has P_b = 0.1464."""
    exchange = 1e-15
    a = Resonator(freq=0.001, levels=2, label="a")
    b = Resonator(freq=0.001 + 2e-15, levels=2, label="b")
    detuning = float(b.freq) - float(a.freq)
    chip = Chip([a, b], [Capacitive(a, b, g=exchange, label="ab")], approximation=Exact(), backend="qutip")

    lifted = np.asarray(eliminate(chip, "b", method="exact").mapping.embedding)[:, 1]

    # The two-state mixing. QuTiP's addition removes this exchange, and a reduction built with it gave zero.
    two_state = (1 - abs(detuning) / np.sqrt(detuning**2 + 4 * exchange**2)) / 2
    # Rounding of the two frequencies at 1e-19 GHz moves the mixing in its fifth digit.
    assert two_state == pytest.approx(0.14645, abs=1e-5)
    assert abs(lifted[1]) ** 2 + abs(lifted[3]) ** 2 == pytest.approx(two_state, abs=5e-5)


def _identical_transmons(**options: Any) -> Chip:
    """Two identical three-level transmons (5.0 GHz, anharmonicity -0.25 GHz) with g = 0.01 GHz under Exact()."""
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="a")
    b = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="b")
    return Chip([a, b], [Capacitive(a, b, g=0.01, label="g")], approximation=Exact(), **options)


@pytest.mark.unit
@DYNAMIQS
def test_tied_labels_take_the_two_tied_levels_and_the_backends_agree() -> None:
    """The tied labels (1, 2) and (2, 1) share 14.730020534 and 14.770020492 GHz, the same way on each backend."""
    pytest.importorskip("dynamiqs")
    tied = [14.730020534, 14.770020492]
    chips = [_identical_transmons(), _identical_transmons(backend="qutip"), _identical_transmons(backend="dynamiqs")]
    energies = [(float(chip.energy({"a": 1, "b": 2})), float(chip.energy({"a": 2, "b": 1}))) for chip in chips]

    # Rounding in the eigenvectors decides which label takes which level, so it can differ between LAPACK builds.
    assert sorted(energies[0]) == pytest.approx(tied, abs=5e-10)
    assert energies[1] == energies[0] and energies[2] == energies[0]


@pytest.mark.unit
def test_statics_keep_an_exchange_below_the_tidy_up_of_qutip() -> None:
    """Two identical modes with g = 1e-15 GHz split by 2g, where QuTiP's addition removes entries below 1e-14."""
    a = Resonator(freq=0.001, levels=2, label="a")
    b = Resonator(freq=0.001, levels=2, label="b")
    chip = Chip([a, b], [Capacitive(a, b, g=1e-15, label="g")], approximation=Exact())

    energies = sorted([float(chip.energy({"a": 0, "b": 1})), float(chip.energy({"a": 1, "b": 0}))])

    assert energies[1] - energies[0] == pytest.approx(2e-15, abs=1e-17)
    assert chip.dress().assignment_overlaps[(0, 1)] == pytest.approx(0.5, abs=1e-9)


@pytest.mark.unit
def test_number_statics_read_the_lower_triangle_of_an_asymmetric_effective_term() -> None:
    """Opposite entries 2 and 2 + 2e-12 GHz pass the Hermitian check, and the energies are those of the entry 2."""
    from quchip import EffectiveTerms

    def energies(upper: float) -> np.ndarray:
        mode = Resonator(freq=5.0, levels=2, label="a")
        terms = EffectiveTerms(("a",), (2,), np.array([[0.0, upper], [2.0, 0.0]]))
        return np.asarray(Chip([mode], effective_terms=(terms,), approximation=Exact()).dress().eigenvalues)

    np.testing.assert_array_equal(energies(2.0 + 2e-12), energies(2.0))
    # The symmetrized matrix, which the traced solver and v0.5.0 use, has its upper level 6.25e-13 GHz higher.
    symmetrized = 2.5 + np.sqrt(2.5**2 + (2.0 + 1e-12) ** 2)
    assert symmetrized - energies(2.0)[1] == pytest.approx(6.25e-13, abs=5e-15)
