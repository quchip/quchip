"""``BaseDevice.intrinsic_decay_rate()`` — the device-owned Purcell-fold decay hook."""

from __future__ import annotations

import numpy as np
import pytest

from quchip.devices.resonator import Resonator


pytestmark = pytest.mark.unit


def test_resonator_intrinsic_decay_rate_combines_q_t1_and_thermal_occupation():
    """Resonator's Q-derived kappa is unaffected by thermal_occupation; only the T1 channel is boosted."""
    r = Resonator(
        freq=7.0, internal_quality_factor=5000.0, levels=6, label="r", T1=15_000.0, thermal_occupation=0.05
    )
    kappa = 2 * np.pi * 7.0 / 5000.0
    t1_rate = (0.05 + 1.0) / 15_000.0
    assert r.intrinsic_decay_rate() == pytest.approx(kappa + t1_rate)
