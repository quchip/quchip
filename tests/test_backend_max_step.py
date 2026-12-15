"""Regression coverage for QuTiPBackend.resolve_solver_options' max_step consumption."""

from __future__ import annotations

import numpy as np
import pytest


pytestmark = pytest.mark.unit


def test_user_step_budget_is_preserved_with_automatic_pulse_cap():
    """The automatic maximum step limits the interval without overriding the user step budget."""
    from quchip.backend.qutip import QuTiPBackend

    options = QuTiPBackend().resolve_solver_options(
        {"nsteps": 1234}, metadata={"max_step_ns": 0.01}, tlist=np.array([0.0, 308.0])
    )
    assert options["nsteps"] == 1234
    assert options["max_step"] == 0.01
