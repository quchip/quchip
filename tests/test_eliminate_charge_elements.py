"""Device elimination reports exchange and validity in the units of an edge between survivors."""

import numpy as np
import pytest

from quchip import (
    RWA, Capacitive, ChargeBasisTransmon, Chip, DuffingTransmon, Exact, Fluxonium, Resonator, eliminate,
)
from quchip.chip.effective import EffectiveTerms
from tests.extension_guide import SpinHalf

# |<0|n|1>| is about 1.15 for this charge-basis transmon. The fluxonium's
# <0|n|1> is imaginary.
_PARTNERS = {
    "charge_basis": lambda: ChargeBasisTransmon(E_C=.24, E_J=15., levels=3, basis="eigen", num_basis=31, label="b"),
    "fluxonium": lambda: Fluxonium(E_C=1., E_J=4., E_L=1., levels=3, basis="eigen", num_basis=60, label="b"),
}
_BUSES = {
    "resonator": lambda: Resonator(freq=6.5, levels=3, label="bus"),
    "charge_basis": lambda: ChargeBasisTransmon(E_C=.24, E_J=30., levels=3, basis="eigen", num_basis=31, label="bus"),
}


def _bus_chip(partner, bus="resonator", effective_terms=()):
    a = DuffingTransmon(freq=5., anharmonicity=-.25, levels=3, label="a")
    b = _PARTNERS[partner]()
    mode = _BUSES[bus]()
    couplings = [Capacitive(a, mode, g=.06, label="a_bus"), Capacitive(b, mode, g=.06, label="b_bus")]
    return Chip([a, b, mode], couplings, effective_terms=effective_terms, approximation=RWA())


def _element(chip, row, column):
    """``<1_row|H|1_column>`` in the devices' energy coordinates, from the resolved chip."""
    resolved = chip.resolve(frame="lab")
    h = np.asarray(resolved.hamiltonian().matrix())
    labels = [device.label for device in chip.devices]

    def index(label):
        return np.ravel_multi_index(tuple(int(name == label) for name in labels), resolved.dims)

    return h[index(row), index(column)]


def _edge_only(result):
    """The reduced survivors joined only by the emitted mediated edge."""
    edge = result.chip.coupling(result.effective_params["exchange"]["coupling"])
    devices = [device.copy() for device in result.chip.devices]
    return Chip(devices, [edge.copy({device.label: device for device in devices})],
                approximation=result.chip.approximation)


@pytest.mark.parametrize("partner", ["charge_basis", "fluxonium"])
def test_mediated_edge_alone_carries_the_reduced_exchange(partner):
    """The emitted edge reproduces the reduced chip's exchange element when a survivor's charge element is not 1."""
    result = eliminate(_bus_chip(partner), "bus")
    reduced = _element(result.chip, "a", "b")
    assert abs(reduced) > 1e-3
    # Both sides hold the same GHz-scale matrices up to double-precision round-off.
    np.testing.assert_allclose(_element(_edge_only(result), "a", "b"), reduced, rtol=0, atol=1e-13)


def test_g_over_delta_uses_the_resolved_exchange_element():
    """g_over_delta is the resolved element over the bare detuning, for a device or an edge target."""
    source = _bus_chip("charge_basis")
    validity = eliminate(source, "bus").validity
    leg = _element(source, "b", "bus")
    detuning = (_element(source, "b", "b") - _element(source, "bus", "bus")).real
    assert abs(leg) != pytest.approx(.06, rel=.1)
    assert float(validity["b_bus"]["g_over_delta"]) == pytest.approx(abs(leg / detuning), rel=1e-12)
    # A unit Duffing leg keeps |g/Δ|.
    assert float(validity["a_bus"]["g_over_delta"]) == pytest.approx(.06 / 1.5, rel=1e-12)

    a, b = DuffingTransmon(freq=6., anharmonicity=-.25, levels=3, label="a"), _PARTNERS["charge_basis"]()
    pair = Chip([a, b], [Capacitive(a, b, g=.03, label="ab")])
    detuning = (_element(pair, "a", "a") - _element(pair, "b", "b")).real
    assert float(eliminate(pair, "ab").validity["ab"]["g_over_delta"]) == pytest.approx(
        abs(_element(pair, "a", "b") / detuning), rel=1e-12)


def test_flux_gain_is_the_coupler_frequency_derivative_of_the_edge_strength():
    """dJ_domega_c equals the derivative of j_eff with respect to the coupler's first transition frequency.

    The fluxonium's charge element is imaginary, and the charge-basis coupler's is not 1.
    """
    partner, bus = "fluxonium", "charge_basis"
    base = _bus_chip(partner, bus)
    vector = np.asarray(base.resolve(frame="lab").bases["bus"].energy_vectors)[:, 1]

    def exchange(shift):
        # Raise only the coupler's first excited level: its charge elements stay fixed.
        terms = EffectiveTerms(("bus",), (vector.size,), shift * np.outer(vector, vector.conj()), label="shift")
        return eliminate(_bus_chip(partner, bus, (terms,)), "bus").effective_params["exchange"]

    step = 1e-4
    derivative = (float(exchange(step)["j_eff"]) - float(exchange(-step)["j_eff"])) / (2 * step)
    # Second-order SW exchange through the single coupler excitation: the central
    # difference has truncation error (step/Δ)² ≈ 2e-9 and round-off near 1e-8.
    assert derivative == pytest.approx(float(exchange(0.)["dJ_domega_c"]), rel=1e-6)


class LongitudinalSpin(SpinHalf):
    """A spin whose charge operator is sigma_z, so it has no 0-1 charge element."""

    def charge_coupling_operator(self):
        return self.local_space().matrix("sigma_z")


def test_survivor_without_a_charge_transition_gets_a_zero_edge():
    """A survivor whose charge operator cannot flip it receives a finite zero-strength edge."""
    a = DuffingTransmon(freq=5., anharmonicity=-.25, levels=3, label="a")
    spin = LongitudinalSpin(5.2, label="b")
    bus = Resonator(freq=6.5, levels=3, label="bus")
    chip = Chip([a, spin, bus], [Capacitive(a, bus, g=.06), Capacitive(spin, bus, g=.06)], approximation=Exact())
    result = eliminate(chip, "bus")
    exchange = result.effective_params["exchange"]
    assert float(exchange["j_eff"]) == 0.
    assert float(exchange["dJ_domega_c"]) == 0.
    assert abs(_element(result.chip, "a", "b")) == pytest.approx(0., abs=1e-15)


@pytest.mark.validation
@pytest.mark.optional_backend
def test_edge_strength_gradient_with_an_imaginary_charge_element():
    """d j_eff / d g_b is g_a/2 (1/Δ_a + 1/Δ_b) when the partner's 0-1 charge element is imaginary."""
    pytest.importorskip("dynamiqs")
    import jax

    def chip(g):
        a = DuffingTransmon(freq=5., anharmonicity=-.25, levels=3, label="a")
        b = _PARTNERS["fluxonium"]()
        bus = Resonator(freq=6.5, levels=3, label="bus")
        couplings = [Capacitive(a, bus, g=.06, label="a_bus"), Capacitive(b, bus, g=g, label="b_bus")]
        return Chip([a, b, bus], couplings, backend="dynamiqs", approximation=RWA())

    def j_eff(g):
        return eliminate(chip(g), "bus").effective_params["exchange"]["j_eff"]

    energies = np.asarray(chip(.06).resolve(frame="lab").bases["b"].energies)
    expected = .06 / 2 * (1 / (5. - 6.5) + 1 / (energies[1] - energies[0] - 6.5))
    # The second-order exchange is linear in g_b, so the derivative is exact.
    assert float(jax.jit(jax.grad(j_eff))(.06)) == pytest.approx(expected, rel=1e-10)


def test_flux_scaled_survivors_and_coupler_keep_emitted_edge_units():
    """Survivor charge scales cancel from j_eff, while the coupler scale enters twice."""
    from quchip import FluxTunableTransmon

    devices = [FluxTunableTransmon(freq=freq, anharmonicity=-0.2, flux_bias=flux,
                                  asymmetry=0.2, levels=3, label=label)
               for label, freq, flux in (("a", 5.0, 0.2), ("b", 5.2, 0.3), ("bus", 7.0, 0.25))]
    a, b, bus = devices
    ga, gb = 0.04, 0.05
    result = eliminate(Chip(devices, [Capacitive(a, bus, g=ga), Capacitive(b, bus, g=gb)]), "bus")
    scales = [(np.cos(np.pi * d.flux_bias)**2 + d.asymmetry**2 * np.sin(np.pi * d.flux_bias)**2)**0.125
              for d in devices]
    da, db = a.freq - bus.freq, b.freq - bus.freq
    # Second-order exchange contains both bus matrix elements. Dividing by the
    # emitted edge's unit element removes the two survivor scales.
    expected = ga * gb * scales[2]**2 / 2 * (1 / da + 1 / db)
    exchange = result.effective_params["exchange"]
    assert float(exchange["j_eff"]) == pytest.approx(expected, rel=1e-11)
    assert float(exchange["dJ_domega_c"]) == pytest.approx(
        ga * gb * scales[2]**2 / 2 * (1 / da**2 + 1 / db**2), rel=1e-11)
    np.testing.assert_allclose(_element(_edge_only(result), "a", "b"), expected * scales[0] * scales[1],
                               rtol=0, atol=1e-13)


@pytest.mark.unit
@pytest.mark.parametrize("local, calls", [(True, 10), (False, 9)])
def test_reduction_resolves_the_local_bases_of_each_chip_once(monkeypatch, local, calls):
    """A reduction resolves the local bases once for the chip, once for its patch and once for the reduced model."""
    from quchip import PortNetwork
    from quchip.engine import assembly

    a = DuffingTransmon(freq=5., anharmonicity=-.25, levels=3, label="a")
    b = DuffingTransmon(freq=5.3, anharmonicity=-.25, levels=3, label="b")
    s = DuffingTransmon(freq=5.4, anharmonicity=-.25, levels=3, label="s")
    t = DuffingTransmon(freq=5.9, anharmonicity=-.25, levels=3, label="t")
    bus = _BUSES["charge_basis"]()
    network = PortNetwork(label="line")
    port = network.port("a_port", target=a, rate=.006)
    network.expose("p", input=port.input, output=port.output)
    couplings = [Capacitive(a, bus, g=.06, label="a_bus"), Capacitive(b, bus, g=.06, label="b_bus"),
                 Capacitive(a, s, g=.01, label="as"), Capacitive(s, t, g=.01, label="st")]
    chip = Chip([a, b, bus, s, t], couplings, port_network=network, approximation=RWA())
    resolved = []
    resolve_local_basis = assembly.resolve_local_basis
    monkeypatch.setattr(assembly, "resolve_local_basis",
                        lambda *args, **kwargs: resolved.append(1) or resolve_local_basis(*args, **kwargs))

    eliminate(chip, "bus", local=local)

    # Local: the five devices of the chip, the three of the patch and its two survivors. Otherwise five and four.
    assert len(resolved) == calls
