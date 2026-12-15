"""Remodulation of single-mode and joint observable bands."""

from __future__ import annotations

import numpy as np

from quchip.dynamics.observables import BandMeta, recombine_expect


def test_recombine_remodulate() -> None:
    """Remodulate direction applies exp(-i·ω·w·t) per band (rotating→lab)."""
    tlist = np.array([0.0, 0.125, 0.25])
    freqs = {"q": 5.0, "r": 7.0}

    amplitudes = [np.full(tlist.shape, value, dtype=complex) for value in (1, 2j, .5, .25j)]
    joint = ("q", "r")
    bands = [
        BandMeta(key="q", weight=1, device_labels="q"),
        BandMeta(key="q", weight=-1, device_labels="q"),
        BandMeta(key=joint, weight=(1, -1), device_labels=joint),
        BandMeta(key=joint, weight=(-1, 1), device_labels=joint),
    ]
    total, lab = recombine_expect(amplitudes, bands, tlist, freqs, direction="remodulate")

    # The joint coherence rotates at the difference frequency, 5 − 7 GHz.
    single = np.exp(-2j * np.pi * 5 * tlist)
    difference = np.exp(2j * np.pi * 2 * tlist)
    np.testing.assert_allclose(total["q"], 1 + 2j, rtol=0, atol=1e-14)
    np.testing.assert_allclose(total[joint], .5 + .25j, rtol=0, atol=1e-14)
    np.testing.assert_allclose(lab["q"], single + 2j * single.conj(), rtol=0, atol=1e-14)
    np.testing.assert_allclose(lab[joint], .5 * difference + .25j * difference.conj(), rtol=0, atol=1e-14)
