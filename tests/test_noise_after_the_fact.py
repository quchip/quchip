"""Noise edits affect subsequent solves and fail atomically for invalid input."""

from __future__ import annotations

import numpy as np
import pytest

from quchip import (
    Chip,
    CollapseChannel,
    DuffingTransmon,
    Resonator,
    Scalar,
    parameter,
    simulate,
)

TLIST = np.linspace(0.0, 300.0, 61)


def _lossless_pair() -> tuple[Chip, DuffingTransmon, Resonator]:
    """Noise-free q + r, deliberately uncoupled so single-device decay laws are exact.

    Three levels each with dynamics confined to {|0>, |1>} — the decay laws stay
    exact and the top level stays empty, so the truncation check stays quiet.
    """
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=3, label="r")
    return Chip([q, r]), q, r


def test_noise_removed_posthoc_restores_lossless_evolution():
    """Clearing T1/internal_quality_factor after the fact restores lossless evolution."""
    chip, q, r = _lossless_pair()
    q.T1 = 51_600.0
    r.internal_quality_factor = 5_000.0
    excited = chip.bare_state({q: 1, r: 1})
    e_ops = {q: q.number_operator(), r: r.number_operator()}

    noisy = simulate(chip, [], TLIST, initial_state=excited, e_ops=e_ops)
    assert np.real(noisy.expect("r"))[-1] < 0.5  # sanity: dissipation was active

    q.T1 = None
    r.internal_quality_factor = None

    clean = simulate(chip, [], TLIST, initial_state=excited, e_ops=e_ops)
    assert np.real(clean.expect("q"))[-1] == pytest.approx(1.0, abs=1e-9)
    assert np.real(clean.expect("r"))[-1] == pytest.approx(1.0, abs=1e-9)


class LeakyTransmon(DuffingTransmon):
    """DuffingTransmon plus one declared leakage-loss channel (test fixture)."""

    _type_prefix = "leaky"
    leakage_rate: Scalar = parameter(default=None, positive=True, noise=True)

    def dissipation(self, op, p):
        channels = super().dissipation(op, p)
        if self.leakage_rate is None:
            return channels
        return channels + (CollapseChannel(op.a, p.leakage_rate, "leakage"),)


def test_custom_channel_rate_set_posthoc_reflected_in_next_simulate():
    """Setting a custom channel's rate after construction is reflected in the next simulate call."""
    q = LeakyTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    chip = Chip([q])
    excited = chip.bare_state({q: 1})
    e_ops = {q: q.number_operator()}

    before = simulate(chip, [], TLIST, initial_state=excited, e_ops=e_ops)
    assert np.real(before.expect("q"))[-1] == pytest.approx(1.0, abs=1e-9)

    q.leakage_rate = 0.01

    after = simulate(chip, [], TLIST, initial_state=excited, e_ops=e_ops)
    assert np.real(after.expect("q"))[-1] == pytest.approx(np.exp(-0.01 * TLIST[-1]), rel=1e-3)


def test_set_noise_is_atomic_on_invalid_input():
    """chip.set_noise() applies nothing when any target in the call is invalid."""
    chip, q, r = _lossless_pair()
    q.T1 = 50_000.0

    with pytest.raises(ValueError, match="T2"):
        chip.set_noise({q: dict(T1=50_000.0, T2=150_000.0)})          # target violates T2 <= 2*T1
    assert q.T1 == 50_000.0 and q.T2 is None                          # nothing applied

    with pytest.raises(ValueError, match="ghost"):
        chip.set_noise({q: dict(T1=1_000.0), "ghost": dict(T1=1_000.0)})
    assert q.T1 == 50_000.0                                           # bad target blocked the whole call
