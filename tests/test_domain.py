"""Thermal relaxation amplitudes and label validation."""

from __future__ import annotations

import numpy as np
import pytest

from quchip.devices.transmon.duffing import DuffingTransmon
from quchip.utils.labeling import resolve_label


pytestmark = pytest.mark.unit


class TestCollapseOperators:
    """Verify collapse operator counts, rates, and formulas."""

    def test_T1_thermal_foldin(self) -> None:
        """T1 + thermal_occupation → fold-in with γ=1/T1."""
        T1 = 10_000.0
        n_bar = 0.05
        q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, T1=T1, thermal_occupation=n_bar)
        down, up = (np.asarray(op) for op in q.collapse_operators())
        lowering = np.diag([1., np.sqrt(2.)], 1)
        np.testing.assert_allclose(abs(down), np.sqrt((n_bar + 1) / T1) * lowering, rtol=0, atol=1e-12)
        np.testing.assert_allclose(abs(up), np.sqrt(n_bar / T1) * lowering.T, rtol=0, atol=1e-12)


def test_resolve_label_rejects_unlabeled_objects():
    """An object without a label raises TypeError."""
    with pytest.raises(TypeError, match="label"):
        resolve_label(42)
