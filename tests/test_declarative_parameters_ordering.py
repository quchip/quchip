from __future__ import annotations

import pytest

from quchip.declarative import Envelope, Scalar, parameter
from quchip.declarative.parameters import UNBOUND


pytestmark = pytest.mark.unit


def test_inherited_envelope_parameter_can_explicitly_remain_unbound():
    """Inherited defaults and symbolic child parameters compose without constructor ordering rules."""

    class BaseEnv(Envelope):
        duration: Scalar = parameter(default=10.0)

        def value(self, t):
            return t

    class SymbolicEnvelope(BaseEnv):
        edge: Scalar = parameter(default=UNBOUND)

    envelope = SymbolicEnvelope()
    assert envelope.duration == 10.0
    assert envelope.edge is UNBOUND
