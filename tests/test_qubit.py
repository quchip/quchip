"""Physical contracts for the ideal two-level device."""

import numpy as np
import pytest

from quchip import Chip, Qubit, QuantumSequence


def test_qubit_noise_matches_relaxation_and_coherence_times():
    """The declared T1 and total T2 give their analytic population and coherence decays."""
    q = Qubit(freq=5.0, T1=100.0, T2=80.0, label="q")
    chip = Chip([q], frame="rotating")
    plus = (chip.bare_state({q: 0}) + chip.bare_state({q: 1})) / np.sqrt(2)
    t = np.linspace(0, 200, 101)
    result = QuantumSequence(chip).simulate(
        tlist=t, initial_state=plus, e_ops=chip.e_ops(q=[q.sigma_x, q.sigma_z]),
        options={"atol": 1e-10, "rtol": 1e-10},
    )
    np.testing.assert_allclose(result.expect(q, 0), np.exp(-t / 80), atol=2e-9)
    np.testing.assert_allclose(result.expect_final(q, 0), np.exp(-t[-1] / 80), atol=2e-9)
    np.testing.assert_allclose(result.expect(q, 1), 1 - np.exp(-t / 100), atol=2e-9)


def test_qubit_rejects_extra_levels():
    """Construction and mutation cannot turn a qubit into an oscillator."""
    with pytest.raises(ValueError, match="levels=2"):
        Qubit(freq=5.0, levels=3)
    q = Qubit(freq=5.0, label="q")
    with pytest.raises(ValueError, match="levels=2"):
        q.levels = 3
    assert q.levels == 2
