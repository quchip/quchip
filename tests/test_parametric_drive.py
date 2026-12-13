"""ParametricDrive wiring behavior."""

from __future__ import annotations

import pytest

from quchip import Capacitive, DuffingTransmon, ParametricDrive, TunableCapacitive


pytestmark = pytest.mark.unit


def _parts():
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.24, levels=3, label="q1")
    tc = TunableCapacitive(q0, q1, g_0=0.0, label="tc")
    return q0, q1, tc


def test_static_coupling_is_rejected_with_teaching_error():
    """Wrapping a static coupling in ParametricDrive raises TypeError naming the missing parametric_interaction hook."""
    q0, q1, _ = _parts()
    c = Capacitive(q0, q1, g=0.005, label="c")
    with pytest.raises(TypeError, match="parametric_interaction"):
        ParametricDrive(c)
