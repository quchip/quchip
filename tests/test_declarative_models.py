from __future__ import annotations

import pytest

from quchip import CouplingModel, DeviceModel, Scalar, parameter


pytestmark = pytest.mark.unit


class HarmonicMode(DeviceModel):
    freq: Scalar = parameter(positive=True)
    approximation = None

    def local_hamiltonian(self, op, p):
        return p.freq * op.n


@pytest.mark.parametrize(
    "names,error,message",
    [
        (("not_a_field",), ValueError, r"not a parameter\(\) field"),
        (("freq", "freq"), ValueError, "duplicate"),
        ("freq", TypeError, "must be a tuple"),
        ((1,), TypeError, "must be strings"),
    ],
)
def test_invalid_tunable_declarations_fail_at_class_definition(names, error, message):
    """Reject unknown, duplicate, and malformed tunable-field declarations."""
    with pytest.raises(error, match=message):
        class BadTunables(HarmonicMode):
            tunable_param_names = names


def test_time_terms_reject_values_outside_the_public_contract():
    """The private bridge rejects values outside the public time-term contract."""
    class BadDynamic(CouplingModel):
        g: Scalar = parameter()

        def interaction(self, a, b, p):
            return p.g * a.x * b.x

        def time_terms(self, a, b, p):
            return p.g * a.x * b.x

    a = HarmonicMode(freq=5.0, levels=3, label="a")
    b = HarmonicMode(freq=6.0, levels=4, label="b")
    coupling = BadDynamic(a, b, g=0.01)
    with pytest.raises(TypeError, match="must return TimeDependentTerm"):
        coupling._time_terms()
