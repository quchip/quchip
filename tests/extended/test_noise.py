"""A three-level transmon in |+⟩ loses coherence at 1/T2 and population at 1/T1."""

import numpy as np
import qutip

from quchip import Chip, DuffingTransmon
from quchip.dynamics.solve import simulate


def test_dephasing_preserves_the_relaxation_rate():
    """The off-diagonal and the excitation independently follow the two declared lifetimes."""
    t1, t2 = 50_000, 10_000
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q", T1=t1, T2=t2)
    chip = Chip([q], frame="rotating")
    plus = (qutip.basis(3, 0) + qutip.basis(3, 1)).unit()
    times = np.linspace(0, 2 * t2, 51)
    result = simulate(chip, [], times, initial_state=plus, options={"nsteps": 5000})

    # Pure dephasing contributes 1/T2 - 1/(2 T1) only to the off-diagonal decay.
    coherence = [abs(complex(result.dm_at(t)[0, 1])) for t in times]
    excited = 0.5 * np.exp(-times / t1)
    np.testing.assert_allclose(coherence, 0.5 * np.exp(-times / t2), rtol=0, atol=2e-5)
    np.testing.assert_allclose(result.population("q", 1), excited, rtol=0, atol=2e-5)
    np.testing.assert_allclose(result.population("q", 0), 1 - excited, rtol=0, atol=2e-5)
