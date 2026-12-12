"""Device elimination reports exchange and validity in the units of an edge between survivors."""

import numpy as np
import pytest

from quchip import (
    RWA, Capacitive, ChargeBasisTransmon, Chip, ControlEquipment, DuffingTransmon, Exact, FluxDrive, Fluxonium,
    FluxTunableTransmon, Qubit, Resonator, eliminate,
)
from quchip.transformations import EliminationError
from quchip.chip.effective import EffectiveTerms
from quchip.interop.eigenbasis import EigenbasisDevice
from tests.extension_guide import SpinHalf

# |<0|n|1>| is about 1.15 for this charge-basis transmon. The fluxonium's
# <0|n|1> is imaginary.
_PARTNERS = {
    "duffing": lambda: DuffingTransmon(freq=5.3, anharmonicity=-.25, levels=3, label="b"),
    "charge_basis": lambda: ChargeBasisTransmon(E_C=.24, E_J=15., levels=3, basis="eigen", num_basis=31, label="b"),
    "fluxonium": lambda: Fluxonium(E_C=1., E_J=4., E_L=1., levels=3, basis="eigen", num_basis=60, label="b"),
}
_BUSES = {
    "resonator": lambda: Resonator(freq=6.5, levels=3, label="bus"),
    "duffing": lambda: DuffingTransmon(freq=6.5, anharmonicity=-.25, levels=3, label="bus"),
    "charge_basis": lambda: ChargeBasisTransmon(E_C=.24, E_J=30., levels=3, basis="eigen", num_basis=31, label="bus"),
}


def _bus_chip(partner, bus="resonator", effective_terms=(), approximation=RWA()):
    a = DuffingTransmon(freq=5., anharmonicity=-.25, levels=3, label="a")
    b = _PARTNERS[partner]()
    mode = _BUSES[bus]()
    couplings = [Capacitive(a, mode, g=.06, label="a_bus"), Capacitive(b, mode, g=.06, label="b_bus")]
    return Chip([a, b, mode], couplings, effective_terms=effective_terms, approximation=approximation)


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


@pytest.mark.parametrize(("partner", "bus", "expected"), [
    ("duffing", "charge_basis", .00149767),
    ("fluxonium", "duffing", .00212438),
])
def test_flux_gain_under_exact_is_the_derivative_of_the_edge_strength(partner, bus, expected):
    """Under Exact(), dJ_domega_c includes the counter-rotating paths, such as |1_a 1_b 1_bus>.

    The perturbation moves every coupler level k by k times the shift, at fixed
    charge elements and fixed anharmonicities.
    """
    source = _bus_chip(partner, bus, approximation=Exact())
    vectors = np.asarray(source.resolve(frame="lab").bases["bus"].energy_vectors)
    levels = vectors @ np.diag(np.arange(vectors.shape[1])) @ vectors.conj().T

    def exchange(shift):
        terms = EffectiveTerms(("bus",), (vectors.shape[0],), shift * levels, label="shift")
        return eliminate(_bus_chip(partner, bus, (terms,), Exact()), "bus").effective_params["exchange"]

    step = 1e-4
    derivative = (float(exchange(step)["j_eff"]) - float(exchange(-step)["j_eff"])) / (2 * step)
    gain = float(exchange(0.)["dJ_domega_c"])
    assert gain == pytest.approx(derivative, rel=1e-5)
    assert gain == pytest.approx(expected, abs=5e-9)


def _higher_transition_bridge(shift=0.):
    """A detuned coupler with nonzero charge elements from the ground state to all three upper levels."""
    a, b = Qubit(freq=5., label="a"), Qubit(freq=5.3, label="b")
    charge = np.zeros((4, 4), dtype=complex)
    charge[0, 1:] = [.7, .4j, -.35]
    charge[1:, 0] = charge[0, 1:].conj()
    bus = EigenbasisDevice([0., 7., 10.9, 14.7], charge_operator=charge, label="bus")
    offset = EffectiveTerms(("bus",), (4,), np.diag(np.arange(4) * shift), label="offset")
    return Chip([a, b, bus], [Capacitive(a, bus, g=.06), Capacitive(b, bus, g=.06)],
                effective_terms=(offset,), approximation=Exact())


@pytest.mark.e2e
def test_exchange_gain_weights_every_coupler_level_by_its_index():
    """The paths through |00k> and |11k> have the same product of charge elements."""
    gain = eliminate(_higher_transition_bridge(), "bus").effective_params["exchange"]["dJ_domega_c"]
    expected = 0.
    for k, (energy, charge) in enumerate([(7., .7), (10.9, .4j), (14.7, -.35)], start=1):
        for frequency in (5., 5.3):
            expected += k * .06**2 * abs(charge)**2 / 2 * (
                (frequency - energy)**-2 + (frequency + energy)**-2
            )
    assert float(gain) == pytest.approx(expected, rel=1.e-12, abs=0.)


@pytest.mark.validation
def test_higher_transition_gain_matches_the_slope_of_the_retained_exchange():
    """Shift all spacings equally and compare the retained matrix to an independent SW calculation."""
    def exchange(shift):
        result = eliminate(_higher_transition_bridge(shift), "bus")
        return _element(result.chip, "a", "b").real

    # The four-state bus has independent transitions at 7, 10.9 and 14.7 GHz.
    # Each product state with a bus excitation contributes the two endpoint resolvents.
    def reference(shift):
        levels = np.array([7., 10.9, 14.7]) + shift * np.arange(1, 4)
        intermediate = np.r_[levels, levels + 10.3]
        products = .06**2 * np.tile(np.array([.7, .4, .35])**2, 2)
        return products @ (.5 / (5. - intermediate) + .5 / (5.3 - intermediate))

    step = 1.e-4
    values = [exchange(delta) for delta in (-step, step)]
    np.testing.assert_allclose(values, [reference(-step), reference(step)], atol=1.e-14, rtol=0)
    slope = (values[1] - values[0]) / (2 * step)
    diagnostic = eliminate(_higher_transition_bridge(), "bus", method="exact").effective_params["exchange"]
    # The second-order derivative stays the same for exact reduction. Central error scales as (step/1.7 GHz)^2.
    assert float(diagnostic["dJ_domega_c"]) == pytest.approx(slope, rel=1.e-8, abs=0.)


@pytest.mark.e2e
def test_flux_gain_gradient_through_a_zero_leg():
    """The gradient of dJ_domega_c in one leg strength stays finite and exact at a zero leg under Exact()."""
    import jax

    def chip(g):
        a, b, bus = Qubit(freq=5., label="a"), Qubit(freq=5.3, label="b"), Qubit(freq=6.5, label="bus")
        couplings = [Capacitive(a, bus, g=g, label="a_bus"), Capacitive(b, bus, g=.06, label="b_bus")]
        return Chip([a, b, bus], couplings, approximation=Exact())

    def gain(g):
        return eliminate(chip(g), "bus").effective_params["exchange"]["dJ_domega_c"]

    # Every path holds one a-leg element, so the gain is linear in g_a.
    expected = float(gain(.06)) / .06
    assert float(gain(0.)) == 0.
    assert float(jax.grad(gain)(0.)) == pytest.approx(expected, rel=1e-12)


@pytest.mark.e2e
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_flux_gain_gradient_is_undefined_where_a_leg_opens_a_resonant_path():
    """At a coupler degenerate with a and g_a = 0, the gain is 0 and its derivative in g_a is NaN."""
    import jax

    def gain(g):
        a, b, bus = Qubit(freq=5., label="a"), Qubit(freq=5.3, label="b"), Qubit(freq=5., label="bus")
        couplings = [Capacitive(a, bus, g=g, label="a_bus"), Capacitive(b, bus, g=.06, label="b_bus")]
        chip = Chip([a, b, bus], couplings, approximation=RWA())
        return eliminate(chip, "bus", method="exact").effective_params["exchange"]["dJ_domega_c"]

    assert float(gain(0.)) == 0.
    # Any g_a != 0 gives NaN, so the derivative at 0 does not exist.
    assert np.isnan(float(gain(1e-5)))
    assert np.isnan(float(jax.grad(gain)(0.)))


@pytest.mark.e2e
def test_flux_gain_gradient_ignores_a_degenerate_state_that_no_survivor_couples_to():
    """A degenerate eliminated state that neither survivor couples to keeps the gain and gradient of a detuned one."""
    import jax

    def gain(g, spectator):
        a, b, bus = Qubit(freq=5., label="a"), Qubit(freq=5.3, label="b"), Qubit(freq=4.5, label="bus")
        # |1_d 1_bus> sits at 0.5 + 4.5 = 5 GHz, on |1_a>, for the spectator at 0.5 GHz.
        d = Qubit(freq=spectator, label="d")
        couplings = [Capacitive(a, bus, g=g, label="a_bus"), Capacitive(b, bus, g=.06, label="b_bus")]
        chip = Chip([a, b, bus, d], couplings, approximation=Exact())
        return eliminate(chip, "bus").effective_params["exchange"]["dJ_domega_c"]

    detuned = jax.grad(gain)(.06, .6)
    assert float(gain(.06, .5)) == pytest.approx(float(gain(.06, .6)), rel=1e-12)
    assert float(jax.grad(gain)(.06, .5)) == pytest.approx(float(detuned), rel=1e-12)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_flux_gain_is_undefined_at_a_degenerate_coupler():
    """At a coupler degenerate with a survivor, method='exact' keeps j_eff and reports dJ_domega_c as NaN."""
    def chip(control=False):
        a, b = Qubit(freq=5., label="a"), Qubit(freq=5.3, label="b")
        bus = FluxTunableTransmon(freq=5., anharmonicity=-.25, levels=2, label="bus")
        lines = ControlEquipment([FluxDrive(bus, label="flux")]) if control else None
        return Chip([a, b, bus], [Capacitive(a, bus, g=.02, label="a_bus"), Capacitive(b, bus, g=.06, label="b_bus")],
                    approximation=RWA(), control_equipment=lines)

    result = eliminate(chip(), "bus", method="exact")
    exchange = result.effective_params["exchange"]
    assert float(exchange["j_eff"]) == pytest.approx(.0224585504, abs=1e-10)
    assert np.isnan(float(exchange["dJ_domega_c"]))
    assert any("dJ_domega_c" in note and "undefined" in note for note in result.notes)
    with pytest.raises(EliminationError, match="Flux line 'flux' cannot become a pump"):
        eliminate(chip(control=True), "bus", method="exact")


def _dark_edge(frequency, *, g=.02, control=False):
    """The b charge cannot exchange an excitation. A retained b-bus interaction supplies the second leg."""
    a = Qubit(freq=5., label="a")
    b = EigenbasisDevice([0., 5.3], charge_operator=np.diag([1., -1.]), label="b")
    bus = Resonator(freq=frequency, levels=2, label="bus")
    exchange = np.zeros((4, 4))
    exchange[1, 2] = exchange[2, 1] = .06
    terms = EffectiveTerms(("b", "bus"), (2, 2), exchange, label="prior")
    lines = ControlEquipment([FluxDrive(bus, label="flux")]) if control else None
    return Chip([a, b, bus], [Capacitive(a, bus, g=g), Capacitive(b, bus, g=0.)],
                effective_terms=(terms,), approximation=RWA(), control_equipment=lines)


@pytest.mark.filterwarnings("ignore:divide by zero encountered in scalar divide:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:invalid value encountered in scalar divide:RuntimeWarning")
def test_dark_edge_preserves_a_pole_from_retained_terms():
    """A zero edge unit leaves the resonant path undefined and the detuned path in the retained matrix."""
    detuned = eliminate(_dark_edge(6.5, control=True), "bus")
    assert detuned.effective_params["exchange"]["j_eff"] == 0.
    assert detuned.chip.control_equipment.signal_chain[-1].factor == 0.
    expected = .02 * .06 / 2 * (1 / -1.5 + 1 / -1.2)
    assert _element(detuned.chip, "a", "b") == pytest.approx(expected, abs=1.e-14)

    result = eliminate(_dark_edge(5.), "bus", method="exact")
    edge = result.effective_params["exchange"]
    assert edge["j_eff"] == 0.
    assert abs(_element(result.chip, "a", "b")) > .02
    assert np.isnan(float(edge["dJ_domega_c"]))
    assert any("dJ_domega_c" in note and "undefined" in note for note in result.notes)
    with pytest.raises(EliminationError, match="Flux line 'flux' cannot become a pump"):
        eliminate(_dark_edge(5., control=True), "bus", method="exact")


@pytest.mark.validation
@pytest.mark.parametrize("frequency", [5., 6.5])
def test_traced_dark_edge_preserves_a_resonant_path_in_the_pump(frequency):
    """An infinitesimal change of one leg opens a pole only when the coupler is resonant."""
    import jax

    @jax.jit
    def gain(g):
        result = eliminate(_dark_edge(frequency, g=g, control=True), "bus", method="exact")
        return result.chip.control_equipment.signal_chain[-1].factor.real

    value, tangent = jax.jvp(gain, (0.,), (1.,))
    assert float(value) == 0.
    for probe in (gain(.02), gain(-1.e-8), gain(1.e-8), tangent, jax.grad(gain)(0.)):
        if frequency == 5.:
            assert np.isnan(float(probe))
        else:
            assert float(probe) == 0.


@pytest.mark.e2e
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_traced_flux_conversion_at_a_degenerate_coupler_gives_a_nan_gain():
    """Under jax.jit the conversion passes on NaN for an undefined traced gain."""
    import jax

    def pump_gain(g):
        a, b = Qubit(freq=5., label="a"), Qubit(freq=5.3, label="b")
        bus = FluxTunableTransmon(freq=5., anharmonicity=-.25, levels=2, label="bus")
        chip = Chip([a, b, bus], [Capacitive(a, bus, g=g, label="a_bus"), Capacitive(b, bus, g=.06, label="b_bus")],
                    approximation=RWA(), control_equipment=ControlEquipment([FluxDrive(bus, label="flux")]))
        return eliminate(chip, "bus", method="exact").chip.control_equipment.signal_chain[-1].factor

    assert np.isnan(float(jax.jit(pump_gain)(.02)))


def _flux_pump_gain(a, b, bus):
    """Return the pump gain of the bus's flux line as a function of the leg a-bus, for devices built outside a trace."""
    def gain(g):
        chip = Chip([a, b, bus], [Capacitive(a, bus, g=g, label="a_bus"), Capacitive(b, bus, g=.06, label="b_bus")],
                    approximation=RWA(), control_equipment=ControlEquipment([FluxDrive(bus, label="flux")]))
        return eliminate(chip, "bus").chip.control_equipment.signal_chain[-1].factor.real

    return gain


@pytest.mark.e2e
def test_traced_flux_pump_without_the_exchange_element_gets_a_nan_gain():
    """Under jax.jit a pump whose exchange bands are pruned gets a NaN gain, and a zero gain stays zero."""
    import jax

    charge = np.array([[0., 1.], [1., 2e6]])
    gain = jax.jit(_flux_pump_gain(EigenbasisDevice([0., 5.], charge_operator=charge, label="a"),
                                   EigenbasisDevice([0., 5.3], charge_operator=charge, label="b"),
                                   Resonator(freq=6.5, levels=2, label="bus")))
    assert np.isnan(float(gain(.06)))
    assert float(gain(0.)) == 0.


@pytest.mark.e2e
def test_traced_flux_pump_of_an_ordinary_bridge_keeps_its_gain_and_gradient():
    """Under jax.jit the ordinary bridge keeps the gain (g_a g_b / 2)(1/Δ_a² + 1/Δ_b²) and its gradient in g_a."""
    import jax

    gain = _flux_pump_gain(DuffingTransmon(freq=5., anharmonicity=-.25, levels=3, label="a"),
                           DuffingTransmon(freq=5.3, anharmonicity=-.25, levels=3, label="b"),
                           DuffingTransmon(freq=6.5, anharmonicity=-.25, levels=3, label="bus"))
    slope = .06 / 2 * (1 / 1.5**2 + 1 / 1.2**2)
    assert float(jax.jit(gain)(.06)) == pytest.approx(.06 * slope, rel=1e-12)
    assert float(jax.jit(jax.grad(gain))(.06)) == pytest.approx(slope, rel=1e-12)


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
    resolve = assembly.resolve_local_eigensystem
    monkeypatch.setattr(assembly, "resolve_local_eigensystem",
                        lambda *args, **kwargs: resolved.append(1) or resolve(*args, **kwargs))

    eliminate(chip, "bus", local=local)

    # Local: the five devices of the chip, the three of the patch and its two survivors. Otherwise five and four.
    assert len(resolved) == calls
