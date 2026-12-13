"""Statics on a chip with no backend argument: the array kernel computes them and no solver library loads."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quchip import Capacitive, Chip, DuffingTransmon, Exact, PortNetwork, Resonator, fit_a_dress

pytestmark = pytest.mark.filterwarnings("ignore::quchip.AccuracyWarning")


def _readout_pair() -> Chip:
    """A three-level transmon and a three-level resonator under Exact()."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=6.0, levels=3, label="r")
    return Chip([q, r], [Capacitive(q, r, g=0.06, label="qr")], approximation=Exact())


def _feedback_loop(rate: float) -> Chip:
    """One resonator at 5.0 GHz in a loop through a beam splitter and a phase shift."""
    resonator = Resonator(freq=5.0, levels=3, label="r")
    network = PortNetwork(label="loop")
    port = network.port("p", target=resonator, rate=rate)
    splitter = network.beam_splitter("bs", eta=0.36)
    phase = network.phase_shift("phi", phase=0.7)
    network.cascade(splitter.output_terminal("left"), port, phase, splitter.input_terminal("right"))
    network.expose("line", input=splitter.input_terminal("left"), output=splitter.output_terminal("right"))
    return Chip([resonator], port_network=network, approximation=Exact())


@pytest.mark.unit
@pytest.mark.parametrize(("rate", "frequency"), [(0.04, 5.007882171846), (0.16, 5.031528687386)])
def test_feedback_loop_frequency_follows_the_port_rate(rate: float, frequency: float) -> None:
    """The dressed frequency of a resonator in a feedback loop of one port moves with the rate of that port."""
    assert float(_feedback_loop(rate).freq("r")) == pytest.approx(frequency, abs=5e-12)


@pytest.mark.e2e
def test_coupling_derivatives_match_a_finite_difference_and_an_independent_value() -> None:
    """jax.jacfwd of freq and dispersive_shift on a default chip equals a central difference to 1e-6."""
    chip = _readout_pair()

    def observables(g: object) -> jax.Array:
        rebound = chip.with_params({"qr.g": g})
        return jnp.stack([jnp.asarray(rebound.freq("q")), jnp.asarray(rebound.dispersive_shift("q", "r"))])

    derivative = np.asarray(jax.jacfwd(observables)(0.06), dtype=float)
    step = 1e-5
    difference = (np.asarray(observables(0.06 + step)) - np.asarray(observables(0.06 - step))) / (2 * step)
    np.testing.assert_allclose(derivative, difference, atol=1e-6)
    # The independent values hold eight decimals.
    np.testing.assert_allclose(derivative, [-0.13058222, -0.04659428], atol=5e-9)


@pytest.mark.e2e
def test_cross_kerr_fit_seeds_its_coupling_without_a_solver_library() -> None:
    """A fit of a cross-Kerr target finds the coupling from its isolated-pair seed on a default chip."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=6.0, levels=3, label="r")
    chip = Chip([q, r], [Capacitive(q, r, g=0.02, label="qr")], frame="rotating")

    result = fit_a_dress(chip, constraints={"qr": {"cross_kerr": -1.2e-3}})

    (report,) = [entry for entry in result.parameter_reports if entry.seed_source == "isolated-pair root solve"]
    assert result.converged
    assert result.solver_info["jacobian"] == "finite-difference"
    assert report.name == "qr.g"
    assert float(result.chip.static_zz("q", "r")) == pytest.approx(-1.2e-3, abs=1e-7)
