"""The public excitation-number record names what decides the sector routes."""


import numpy as np
import pytest

from quchip import Capacitive, Chip, DuffingTransmon, EffectiveTerms, RWA

pytestmark = pytest.mark.unit


def chain(n, *, entry=None, approximation=None):
    """Transmons in a chain, optionally with a retained correction on q0 that has a 0-1 entry."""
    qs = [DuffingTransmon(freq=5.0 + 0.1 * i, anharmonicity=-0.25, levels=3, label=f"q{i}") for i in range(n)]
    couplings = [Capacitive(a, b, g=0.01, label=f"{a.label}_{b.label}") for a, b in zip(qs, qs[1:])]
    effective = []
    if entry is not None:
        h = np.diag([0.0, 0.0, 0.0005])
        h[0, 1] = h[1, 0] = entry
        effective = [EffectiveTerms(("q0",), (3,), h, label="q0_correction")]
    return Chip(qs, couplings, effective_terms=effective, approximation=approximation or RWA())


def sector_line(chip):
    return next(line for line in chip.describe().splitlines() if line.startswith("Sectors"))


def test_round_off_entry_is_named_and_warns_without_changing_the_verdict():
    """A 1e-16 GHz entry between levels 0 and 1 breaks conservation, and dressed calculations say why."""
    structure = chain(7, entry=1e-16).excitation_structure()

    assert not structure.conserves
    (term,) = structure.breaking
    assert (term.label, term.kind, term.changes) == ("q0_correction", "retained", frozenset({-1, 0, 1}))
    assert term.largest_entry == pytest.approx(1e-16)
    assert structure.largest_block(2) == 3**7

    chip = chain(3, entry=1e-16)
    with pytest.warns(UserWarning, match="q0_correction"):
        chip.freq("q1")
    assert not chip.excitation_structure().conserves
    assert "q0_correction (0, ±1)" in sector_line(chip)
