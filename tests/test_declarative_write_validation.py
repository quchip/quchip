from __future__ import annotations

import jax
import pytest

from quchip.declarative import Envelope, Scalar, parameter


pytestmark = pytest.mark.unit


class _LinearEnvelope(Envelope):
    duration: Scalar = parameter(positive=True, unit="ns")

    def value(self, t):
        return t / self.duration


def test_envelope_shape_validates_after_pytree_round_trip():
    """An envelope rebuilt via tree_unflatten still rejects a negative write to a positive=True field."""
    env = _LinearEnvelope(duration=20.0)
    leaves, treedef = jax.tree_util.tree_flatten(env)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)
    with pytest.raises(ValueError):
        restored.duration = -1.0
