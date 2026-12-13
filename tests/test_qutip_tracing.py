"""Actionable errors at QuTiP lowering and supported dynamiqs overrides."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quchip import (
    RWA, VNA, Capacitive, ChargeBasisTransmon, ChargeDrive, Chip,
    DuffingTransmon, Gaussian, PortNetwork, QuantumSequence, Resonator,
)


def _chip(backend: str) -> Chip:
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q", T1=2000.0)
    readout = Resonator(freq=6.0, levels=3, label="r")
    network = PortNetwork(label="m")
    network.port("r", target=readout, rate=0.05)
    chip = Chip(
        [qubit, readout], [Capacitive(qubit, readout, g=0.06, label="qr")],
        port_network=network, approximation=RWA(), backend=backend,
    )
    chip.wire(ChargeDrive(chip["q"], label="xy"))
    return chip


def _population(
    chip: Chip, *, backend: str | None = None, amplitude=0.02, carrier_frequency=4.99,
):
    sequence = QuantumSequence(chip)
    sequence.schedule(
        "xy", envelope=Gaussian(duration=40.0, sigmas=3.0, amplitude=amplitude), freq=carrier_frequency,
    )
    result = sequence.simulate(
        tlist=np.linspace(0.0, 60.0, 121), initial_state={"q": 0}, backend=backend,
    )
    return jnp.real(result.population("q", level=1)[-1])


_QUERIES = {
    "frequency": lambda chip: jnp.asarray(chip.freq("q")),
    "dispersive_shift": lambda chip: jnp.asarray(chip.dispersive_shift("q", "r")),
    "vna": lambda chip: jnp.abs(VNA(chip).sweep(np.array([6.0])).matrix[0, 0, 0]) ** 2,
    "pulse": _population,
}


@pytest.mark.parametrize("query", ["frequency", "dispersive_shift"])
def test_qutip_chip_differentiates_static_queries(query):
    """A static query of a QuTiP chip takes a JAX gradient that equals a central difference."""
    chip = _chip("qutip")

    def evaluate(frequency):
        return _QUERIES[query](chip.with_params({"q.freq": frequency}))

    step = 1e-4
    difference = (evaluate(5.0 + step) - evaluate(5.0 - step)) / (2 * step)
    np.testing.assert_allclose(jax.grad(evaluate)(5.0), difference, rtol=2e-5, atol=1e-9)


def test_qutip_chip_differentiates_an_eigenbasis_frequency():
    """The dressed frequency of a QuTiP chip with a projected device takes a JAX gradient."""
    def frequency(josephson_energy):
        qubit = ChargeBasisTransmon(E_C=0.25, E_J=josephson_energy, num_basis=7, levels=3, label="q")
        return Chip([qubit], backend="qutip").freq("q")

    step = 1e-4
    difference = (frequency(12.5 + step) - frequency(12.5 - step)) / (2 * step)
    np.testing.assert_allclose(jax.grad(frequency)(12.5), difference, rtol=1e-6)


@pytest.mark.parametrize("parameter,value", [("amplitude", 0.02), ("carrier_frequency", 4.99)])
@pytest.mark.parametrize("transform", [jax.grad, jax.jit], ids=["grad", "jit"])
def test_qutip_traced_pulse_coefficients_name_supported_backend(parameter, value, transform):
    """Traced pulse signals retain the backend remedy and solver exception cause."""
    chip = _chip("qutip")
    with pytest.raises(RuntimeError, match="JAX tracing requires backend='dynamiqs'.*'qutip'") as error:
        transform(lambda bound: _population(chip, **{parameter: bound}))(value)
    # The kernel builds the model with numbers, so the traced signal reaches the coefficients of the solver.
    assert isinstance(error.value.__cause__, ValueError)
    assert "backend='dynamiqs'" in str(error.value.__cause__)
