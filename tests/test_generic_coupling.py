"""The exchange coefficient in a callable two-body interaction."""

from __future__ import annotations

import numpy as np
import pytest

from quchip import RWA, Capacitive, Chip, Coupling, DuffingTransmon, Resonator


pytestmark = pytest.mark.unit


def test_callable_form_jc():
    """RWA keeps the exchange matrix element g and removes the pair-creation term."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    res = Resonator(freq=7.0, levels=5, label="r0")

    def jc(dev_a, dev_b, bk):
        a = dev_a.lowering_operator()
        b = dev_b.lowering_operator()
        return bk.tensor(bk.dag(a), b) + bk.tensor(a, bk.dag(b)) + bk.tensor(a, b) + bk.tensor(bk.dag(a), bk.dag(b))

    c = Coupling(q0, res, g=0.02, interaction=jc)
    cap = Capacitive(q0, res, g=0.02)

    H, H_cap = (
        np.asarray(Chip([q0, res], [coupling], frame="lab", approximation=RWA()).hamiltonian().matrix(t=0.0))
        for coupling in (c, cap)
    )
    assert abs(H[5, 1] - 0.02) < 1e-12  # ⟨1,0|H|0,1⟩ = g: the exchange band stays.
    assert abs(H[6, 0]) < 1e-12
    np.testing.assert_allclose(H, H_cap, atol=1e-12)
