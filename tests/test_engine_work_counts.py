"""Counts of the work that one call of the sweep, the engine and the kernel does."""

from __future__ import annotations

import numpy as np
import pytest

from quchip import Capacitive, Chip, DuffingTransmon, Resonator
from quchip.algebra.array import ArrayAlgebra
from quchip.sweep import SpectrumSweep, Sweep

pytestmark = pytest.mark.filterwarnings("ignore::quchip.AccuracyWarning")


@pytest.mark.unit
def test_sweep_builds_only_the_requested_kets(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sweep that stores the first two states builds two kets at each point, and assigns with all states."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    chip = Chip([q, r], [Capacitive(q, r, g=0.05)])
    kets = []
    from_array = ArrayAlgebra.from_array

    def counted(self, data, dims=None):
        if np.ndim(data) == 2 and np.shape(data)[1] == 1:
            kets.append(np.shape(data))
        return from_array(self, data, dims)

    monkeypatch.setattr(ArrayAlgebra, "from_array", counted)
    result = SpectrumSweep(chip, [Sweep([6.8, 7.0], name="r.freq")], evals_count=2,
                           store_eigenstates=True).run(progress=False)

    assert kets == [(12, 1)] * 4
    full = chip.with_params({"r.freq": 6.8}).dress()
    for index, ket in enumerate(result.eigenstates[0]):
        np.testing.assert_array_equal(ket.to_array(), full.eigenstates[index].to_array())
    # The label (0, 1) is the third dressed state, the first one outside the two that the sweep stores.
    assert full.state_map[(0, 1)] == 2
    assert np.all(np.isnan(result.dressed_index(q=0, r=1)))
    np.testing.assert_array_equal(result.dressed_index(q=1, r=0), [1.0, 1.0])
