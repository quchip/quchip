"""Executable reference models for component-owned time dependence."""

from __future__ import annotations

from quchip.approximations import Exact, RWA

import numpy as np

from quchip import Chip, DuffingTransmon
from quchip.declarative.signals import evaluate_signal_program
from tests.extension_guide import ModulatedCapacitive
from quchip.utils.constants import TWO_PI

import pytest


pytestmark = pytest.mark.unit


def _dynamic_hamiltonian(result: object, time: float) -> np.ndarray:
    terms = [term for term in result.dynamic_terms if term.origin == "coupling"]
    return sum(
        (
            np.asarray(term.operator.to_dense())
            / TWO_PI
            * evaluate_signal_program(term.time_dependence.signal, time, xp=np)
        )
        for term in terms
    )


def test_modulated_capacitive_rwa_keeps_only_exchange_bands() -> None:
    first = DuffingTransmon(5.0, -0.25, levels=2, label="a")
    second = DuffingTransmon(5.2, -0.25, levels=2, label="b")
    coupling = ModulatedCapacitive(
        first,
        second,
        static_strength=0.0,
        modulation_amplitude=0.02,
        modulation_frequency=0.2,
        label="mc",
    )
    lowering = np.asarray([[0.0, 1.0], [0.0, 0.0]])
    raising = lowering.T
    charge = 1j * (raising - lowering)

    full = Chip([first, second], [coupling], frame="lab", approximation=Exact()).resolve()
    rotating_wave = Chip([first, second], [coupling], frame="lab", approximation=RWA()).resolve()

    np.testing.assert_allclose(_dynamic_hamiltonian(full, 0.0), 0.02 * np.kron(charge, charge), atol=1e-12)
    np.testing.assert_allclose(
        _dynamic_hamiltonian(rotating_wave, 0.0),
        0.02 * (np.kron(lowering, raising) + np.kron(raising, lowering)),
        atol=1e-12,
    )
    assert {term.band_weights for term in rotating_wave.dropped_terms} >= {
        (-1, -1),
        (1, 1),
    }
