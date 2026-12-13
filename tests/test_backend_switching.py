"""Batched initial states survive a per-call backend override."""

from __future__ import annotations

import numpy as np
import pytest

from quchip import ChargeBasisTransmon, Chip, QuantumSequence
from quchip.backend import coerce_backend


# Populations are read at t = 0, before any integration step, so only
# floating-point roundoff separates them from the prepared values.
_ROUNDOFF = 1e-12


def _transmon_chip(backend: str, levels: int = 7):
    """Return a projected charge-basis transmon, its chip on *backend*, and an empty sequence."""
    q = ChargeBasisTransmon(E_C=0.25, E_J=12.5, num_basis=7, levels=levels, basis="eigen", label="q")
    chip = Chip([q], backend=backend)
    return q, chip, QuantumSequence(chip)


def _initial_populations(result) -> np.ndarray:
    return np.array([float(np.real(np.asarray(result.population("q", level))[0])) for level in range(3)])


@pytest.mark.optional_backend
def test_backend_override_keeps_batched_chip_states() -> None:
    """Each batched chip.state() ket starts in its prepared level under a per-call backend override."""
    pytest.importorskip("dynamiqs")
    q, chip, sequence = _transmon_chip("qutip")
    states = sequence.vary("initial_state", [chip.state({q: level}) for level in range(3)])
    results = sequence.simulate_batch(states, tlist=np.array([0.0, 1.0]), backend="dynamiqs", progress=False)
    for level, result in enumerate(results):
        assert result._backend is coerce_backend("dynamiqs")
        np.testing.assert_allclose(_initial_populations(result), np.eye(3)[level], rtol=0, atol=_ROUNDOFF)
    assert chip.backend is coerce_backend("qutip")
    with pytest.raises(ValueError, match="must belong"):
        QuantumSequence(chip).simulate_batch(states, tlist=[0.0, 1.0], backend="dynamiqs")
