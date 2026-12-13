"""Dressing the resolved engine snapshot without changing ``Chip.dress()``."""

from __future__ import annotations

import numpy as np
import pytest

from quchip import Chip, DuffingTransmon


pytestmark = pytest.mark.unit


def test_resolved_dressing_is_a_snapshot_after_chip_mutation() -> None:
    """Resolved dressing retains frozen basis data after source-chip mutation."""
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    chip = Chip([qubit])
    resolved = chip.resolve()

    qubit.freq = 6.0

    np.testing.assert_allclose(resolved.dress().eigenvalues, [0.0, 5.0, 9.75])
    np.testing.assert_allclose(chip.dress().eigenvalues, [0.0, 6.0, 11.75])
