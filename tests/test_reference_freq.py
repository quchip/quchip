"""Ramsey signals in independent device frames."""

from __future__ import annotations

import numpy as np
import numpy.testing as npt

from quchip.chip.chip import Chip
from quchip.devices.transmon.duffing import DuffingTransmon
from quchip.dynamics.solve import simulate


class TestCoRotatingReadout:
    LEVELS = 3
    ALPHA = -0.30

    def test_per_device_references_demodulate_independently(self) -> None:
        """Each device demodulates at its own reference frequency."""
        qa = DuffingTransmon(freq=5.0, anharmonicity=self.ALPHA, levels=self.LEVELS, label="qa")
        qb = DuffingTransmon(freq=6.0, anharmonicity=self.ALPHA, levels=self.LEVELS, label="qb")
        chip = Chip([qa, qb], couplings=[])
        qa.reference_freq = 4.99  # Δ_a = 10 MHz
        qb.reference_freq = 5.98  # Δ_b = 20 MHz
        chip.set_frame("rotating")

        plus_ab = (chip.bare_state({qa: 0, qb: 0}) + chip.bare_state({qa: 1, qb: 0})
                   + chip.bare_state({qa: 0, qb: 1}) + chip.bare_state({qa: 1, qb: 1})) / 2.0
        t = np.linspace(0.0, 100.0, 201)
        res = simulate(chip, [], t, initial_state=plus_ab, e_ops={qa: [qa.sigma_x], qb: [qb.sigma_x]})
        sx_a = np.real(np.asarray(res.expect(qa, index=0)))
        sx_b = np.real(np.asarray(res.expect(qb, index=0)))

        npt.assert_allclose(sx_a, np.cos(2 * np.pi * 0.01 * t), atol=0.03,
                            err_msg="device qa must demodulate at its own reference (Δ=10 MHz)")
        npt.assert_allclose(sx_b, np.cos(2 * np.pi * 0.02 * t), atol=0.03,
                            err_msg="device qb must demodulate at its own reference (Δ=20 MHz)")
