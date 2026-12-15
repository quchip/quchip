from __future__ import annotations

import pytest

from quchip import parameter
from quchip.declarative.parameters import validate_declared_fields


pytestmark = pytest.mark.unit


def test_noise_parameter_must_be_serializable():
    class InvalidNoiseField:
        rate: float = parameter(default=None, noise=True, serialize=False)

    with pytest.raises(TypeError, match="Noise parameter 'rate' must be serializable"):
        validate_declared_fields(InvalidNoiseField)


def test_time_coefficient_leaves_out_a_parameter_defined_without_serialization():
    """A time coefficient saves its serializable parameters only, and loads the rest at their defaults."""
    from quchip.declarative.dynamics import TimeCoefficient
    from quchip.declarative.parameters import parameter

    class Tagged(TimeCoefficient):
        amplitude: float = parameter(default=1.0)
        tag: float = parameter(default=0.0, serialize=False)

        def value(self, t):
            return self.amplitude * t

    try:
        data = Tagged(amplitude=2.0, tag=3.0).to_dict()
        assert "tag" not in data and data["amplitude"] == 2.0
        loaded = TimeCoefficient.from_dict(data)
        assert (loaded.amplitude, loaded.tag) == (2.0, 0.0)
    finally:
        TimeCoefficient._registry.pop(Tagged._type_key(), None)
