"""Statics on a chip with no backend argument: the array kernel computes them and no solver library loads."""

from __future__ import annotations

import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quchip import Capacitive, Chip, DuffingTransmon, Exact, PortNetwork, Resonator, fit_a_dress
from quchip.declarative.parameters import UNBOUND

pytestmark = pytest.mark.filterwarnings("ignore::quchip.AccuracyWarning")


def _lossy_pair(**loss: object) -> Chip:
    """Two coupled transmons under Exact(), with optional loss parameters on the first."""
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="a", **loss)
    b = DuffingTransmon(freq=5.3, anharmonicity=-0.22, levels=3, label="b")
    return Chip([a, b], [Capacitive(a, b, g=0.02, label="g")], approximation=Exact())


def _readout_pair() -> Chip:
    """A three-level transmon and a three-level resonator under Exact()."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=6.0, levels=3, label="r")
    return Chip([q, r], [Capacitive(q, r, g=0.06, label="qr")], approximation=Exact())


def _cascade(rate: float) -> Chip:
    """Two resonators at 5.0 and 5.4 GHz in a zero-phase cascade from a to b."""
    a = Resonator(freq=5.0, levels=3, label="a")
    b = Resonator(freq=5.4, levels=3, label="b")
    network = PortNetwork(label="line")
    port_a = network.port("a_port", target=a, rate=rate)
    port_b = network.port("b_port", target=b, rate=0.03)
    network.cascade(port_a, port_b)
    network.expose("feedline", input=port_a.input, output=port_b.output)
    return Chip([a, b], port_network=network, approximation=Exact())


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


@pytest.mark.e2e
def test_first_frequency_of_a_default_chip_loads_no_solver_library() -> None:
    """After chip.freq() on a chip with no backend argument, sys.modules holds neither qutip nor dynamiqs."""
    script = (
        "import sys\n"
        "from quchip import Capacitive, Chip, DuffingTransmon\n"
        "a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label='a')\n"
        "b = DuffingTransmon(freq=5.3, anharmonicity=-0.22, levels=3, label='b')\n"
        "print(repr(float(Chip([a, b], [Capacitive(a, b, g=0.02, label='g')]).freq('a'))))\n"
        "print(sorted(name for name in ('qutip', 'dynamiqs') if name in sys.modules))\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    frequency, loaded = done.stdout.strip().splitlines()[-2:]
    assert loaded == "[]"
    assert float(frequency) == pytest.approx(4.9987, abs=1e-3)


@pytest.mark.unit
def test_default_chip_returns_numpy_numbers() -> None:
    """A chip with no backend argument returns NumPy numbers from its statics."""
    chip = _lossy_pair()
    assert type(chip.freq("a")) is np.float64
    assert type(chip.dress().eigenvalues) is np.ndarray
    assert type(chip.dress().eigenvector_matrix) is np.ndarray


@pytest.mark.unit
def test_statics_do_not_read_the_loss_rates_of_a_device() -> None:
    """Under Exact(), a dressed frequency is the same without T1, with T1 and with T1 left unbound."""
    reference = _lossy_pair().freq("a")
    assert _lossy_pair(T1=30e3, T2=20e3).freq("a") == reference
    assert _lossy_pair(T1=UNBOUND).freq("a") == reference


@pytest.mark.unit
@pytest.mark.parametrize("approximation", [None, Exact()], ids=["sectors", "full"])
def test_statics_do_not_read_the_rate_of_an_unconnected_port(approximation: Exact | None) -> None:
    """A port that no connection uses can leave its rate unbound, and the dressed frequency does not move."""

    def frequency(rate: object) -> float:
        q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q", T2=UNBOUND)
        r = Resonator(freq=7.0, levels=3, label="r")
        network = PortNetwork(label="readout")
        network.expose("r", at=network.port("r", target=r, rate=rate))
        options = {} if approximation is None else {"approximation": approximation}
        return float(Chip([q, r], [Capacitive(q, r, g=0.05, label="g")], port_network=network, **options).freq("q"))

    assert frequency(UNBOUND) == frequency(0.006)


@pytest.mark.unit
def test_gradient_of_a_frequency_with_respect_to_a_loss_rate_is_zero() -> None:
    """jax.grad of a dressed frequency with respect to T1 is zero and raises nothing."""
    chip = _lossy_pair(T1=30e3)
    assert float(jax.grad(lambda t1: chip.with_params({"a.T1": t1}).freq("a"))(30e3)) == 0.0


@pytest.mark.unit
@pytest.mark.parametrize(("rate", "frequency"), [(0.04, 4.999981003180), (0.16, 4.999924023543)])
def test_cascade_frequency_follows_the_port_rate(rate: float, frequency: float) -> None:
    """The dressed frequency of the first resonator of a cascade moves with the rate of its port."""
    assert float(_cascade(rate).freq("a")) == pytest.approx(frequency, abs=5e-12)


@pytest.mark.unit
def test_static_model_holds_the_cascade_exchange_with_its_sign() -> None:
    """The static model of a zero-phase cascade from a to b has <01|H|10> = -i sqrt(rate_a rate_b) / (4 pi) GHz."""
    engine = _cascade(0.04).analysis.engine_result()
    (term,) = [term for term in engine.static_terms if term.origin == "network"]
    generated = np.asarray(term.operator.to_dense(), dtype=complex) * term.coefficient / (2 * np.pi)
    # With three levels on each resonator, |10> is product state 3 and |01> is product state 1.
    assert generated[1, 3] == pytest.approx(-1j * np.sqrt(0.04 * 0.03) / (4 * np.pi), abs=1e-15)
    assert generated[1, 3] == pytest.approx(-0.002756644477j, abs=5e-13)
    assert not engine.collapse_terms


@pytest.mark.unit
@pytest.mark.parametrize(("rate", "frequency"), [(0.04, 5.007882171846), (0.16, 5.031528687386)])
def test_feedback_loop_frequency_follows_the_port_rate(rate: float, frequency: float) -> None:
    """The dressed frequency of a resonator in a feedback loop of one port moves with the rate of that port."""
    assert float(_feedback_loop(rate).freq("r")) == pytest.approx(frequency, abs=5e-12)


@pytest.mark.unit
def test_tied_label_of_identical_transmons_takes_the_lower_level() -> None:
    """Two identical coupled transmons assign the tied label (1, 2) to the level at 14.730020534 GHz."""
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="a")
    b = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="b")
    chip = Chip([a, b], [Capacitive(a, b, g=0.01, label="g")], approximation=Exact())
    assert float(chip.energy({"a": 1, "b": 2})) == pytest.approx(14.730020534, abs=5e-10)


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
