"""State shorthand and subsystem dimensions on a three-by-two chip."""

from __future__ import annotations

import numpy as np
import pytest

from quchip.chip.chip import Chip
from quchip.devices.resonator import Resonator
from quchip.devices.transmon.duffing import DuffingTransmon


@pytest.fixture
def pair():
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=6.0, levels=2, label="r")
    return Chip([q, r])


def test_string_shorthand_rejects_unknown_symbols(pair):
    """Each subsystem must understand its assigned symbol."""
    pair.set_state_order("q", "r")
    with pytest.raises(ValueError, match="Unknown level symbol"):
        pair.bare_state("xz")


def test_from_array_embeds_local_operator_for_device_object(pair):
    """A local operator leaves the second device alone in the product basis."""
    local = np.diag([0., 1., 2.]).astype(complex)
    local[2, 0] = 0.75j
    actual = pair.from_array(local, device=pair["q"])
    np.testing.assert_array_equal(np.asarray(actual), np.kron(local, np.eye(2)))


def test_from_array_validates_full_space_shape(pair):
    """An operator without a target must have the full product dimension."""
    with pytest.raises(ValueError, match="full-space operator shape"):
        pair.from_array(np.eye(3, dtype=complex))
