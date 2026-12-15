"""Retarget control lines stranded by eliminate()."""

from __future__ import annotations

import numpy as np
import pytest

from quchip import (
    RWA,
    Exact,
    Capacitive,
    ChargeBasisTransmon,
    ChargeDrive,
    Chip,
    ControlEquipment,
    DuffingTransmon,
    FluxDrive,
    Fluxonium,
    FluxTunableTransmon,
    ParametricDrive,
    QuantumSequence,
    Qubit,
    Resonator,
    Square,
    TunableCapacitive,
)
from quchip.analysis.sw import EliminationError
from quchip.chip.effective import EffectiveTerms, OperatorProjection
from quchip.declarative.expr import as_operator_expr
from quchip.transformations import eliminate


class _TransverseBus(Qubit):
    """A two-level bus with H = 3.25 X, whose flux line diag(0, 1) mixes its two energy levels."""

    def local_hamiltonian(self, op, p):
        return 3.25 * (op.a + op.adag)

    def flux_coupling_operator(self):
        return np.diag([0.0, 1.0]).astype(complex)


class _OffsetLine(Resonator):
    """A two-level resonator whose flux line is 1e16 I, which moves no level spacing."""

    def flux_coupling_operator(self):
        return 1e16 * np.eye(2, dtype=complex)


class _LargeOffsetLine(Resonator):
    """A three-level resonator whose flux line is 1.5e32 I, which moves no level spacing."""

    def flux_coupling_operator(self):
        return 1.5e32 * np.eye(3, dtype=complex)


class _HalfXLine(Resonator):
    """A two-level resonator whose flux line is (I + X)/2, which an earlier rotation can map to N."""

    def flux_coupling_operator(self):
        return np.array([[1.0, 1.0], [1.0, 1.0]], dtype=complex) / 2


class _ShiftedLine(Resonator):
    """A resonator whose flux line also adds a constant, N + 2 I, which moves no level spacing."""

    def flux_coupling_operator(self):
        return np.diag(np.arange(3) + 2.0).astype(complex)


_FLUX_BUSES = {
    "duffing": lambda: DuffingTransmon(freq=6.5, anharmonicity=-0.25, levels=3, label="bus"),
    "resonator": lambda: Resonator(freq=6.5, levels=3, label="bus"),
    "shifted": lambda: _ShiftedLine(freq=6.5, levels=3, label="bus"),
    "flux_tunable": lambda: FluxTunableTransmon(freq=6.5, anharmonicity=-0.25, levels=3, label="bus"),
    # The fluxonium's flux line is its phase operator, and the charge-basis transmon has none.
    "fluxonium": lambda: Fluxonium(E_C=1.0, E_J=4.0, E_L=1.0, levels=3, basis="eigen", num_basis=60, label="bus"),
    "charge_basis": lambda: ChargeBasisTransmon(E_C=0.24, E_J=30.0, levels=3, basis="eigen", num_basis=31, label="bus"),
    "transverse": lambda: _TransverseBus(freq=1.0, label="bus"),
    "offset": lambda: _OffsetLine(freq=6.5, levels=2, label="bus"),
    "large_offset": lambda: _LargeOffsetLine(freq=6.5, levels=3, label="bus"),
    "two_level": lambda: Resonator(freq=6.5, levels=2, label="bus"),
    "half_x": lambda: _HalfXLine(freq=6.5, levels=2, label="bus"),
}


def _rotated_bus(rotation):
    """Return an earlier map of a two-level bus by *rotation*."""
    projection = OperatorProjection(("bus",), (2,), ("bus",), (2,), rotation)
    return (EffectiveTerms(("bus",), (2,), np.zeros((2, 2)), projection=projection, label="prior"),)


def _flux_bus_chip(bus, approximation=None, effective_terms=()):
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="a")
    b = DuffingTransmon(freq=5.3, anharmonicity=-0.25, levels=3, label="b")
    mode = _FLUX_BUSES[bus]()
    return Chip([a, b, mode], [Capacitive(a, mode, g=0.06), Capacitive(b, mode, g=0.06)],
                approximation=RWA() if approximation is None else approximation, effective_terms=effective_terms,
                control_equipment=ControlEquipment([FluxDrive(mode, label="flux")]))


@pytest.mark.unit
@pytest.mark.parametrize("approximation", [RWA(), Exact()], ids=["rwa", "exact"])
@pytest.mark.parametrize("bus", ["duffing", "resonator", "shifted", "flux_tunable", "identity_map"])
def test_flux_line_that_moves_level_k_by_k_converts_with_its_gain(bus, approximation):
    """A flux line whose operator is N + beta I on the bus becomes a pump with gain dJ_domega_c."""
    chip = (_flux_bus_chip("two_level", approximation, _rotated_bus(np.eye(2))) if bus == "identity_map"
            else _flux_bus_chip(bus, approximation))
    result = eliminate(chip, "bus")
    (line,) = result.chip.control_equipment.lines
    (gain,) = result.chip.control_equipment.signal_chain
    assert isinstance(line, ParametricDrive)
    assert complex(gain.factor).real == float(result.effective_params["exchange"]["dJ_domega_c"])
    assert any("quasistatic second-order" in note and "Lamb shifts" in note for note in result.notes)
    # The exchange-band check keeps both ordinary bridges, with their gains bit for bit.
    expected = 0.0020499999999999967 if isinstance(approximation, RWA) else 0.002076537905747047
    assert complex(gain.factor).real == expected
    if isinstance(approximation, RWA):
        # Under RWA() only |1_c> contributes, which gives (g^2/2)(1/Δ_a² + 1/Δ_b²).
        assert complex(gain.factor).real == pytest.approx(0.06**2 / 2 * (1 / 1.5**2 + 1 / 1.2**2), rel=1e-12)


@pytest.mark.validation
@pytest.mark.parametrize("target, method", [("e", "exact"), ("de", "sw"), ("de", "exact")])
def test_independent_elimination_keeps_a_flux_line_that_acts_as_identity_on_spectators(target, method):
    """Reducing d,e can record all the survivors, while the line still shifts only c."""
    a, b, c, d, e = [Resonator(freq=f, levels=2, label=name) for name, f in zip("abcde", [5., 5.3, 6.5, 7.7, 9.04])]
    edges = [Capacitive(a, c, g=.06), Capacitive(b, c, g=.06), Capacitive(d, e, g=.02, label="de")]
    source = Chip([a, b, c, d, e], edges, frame="lab", approximation=RWA(),
                  control_equipment=ControlEquipment([FluxDrive(c, label="flux")]))
    first = eliminate(source, target, method=method).chip
    sequence = QuantumSequence(first)
    sequence.schedule("flux", envelope=Square(duration=2., amplitude=.125))
    measured = (sequence.hamiltonian().matrix(t=.75) - first.hamiltonian().matrix(t=.75)) / .125
    expected = np.diag([state[2] for state in np.ndindex(first.dims)])
    np.testing.assert_allclose(measured, expected, atol=1.e-12, rtol=0)
    result = eliminate(first, "c")
    gain, = result.chip.control_equipment.signal_chain
    assert float(gain.factor) == pytest.approx(.06**2 / 2 * (1 / 1.5**2 + 1 / 1.2**2), rel=1.e-12)


@pytest.mark.unit
def test_flux_line_that_flips_the_sign_of_its_shift_on_one_spectator_has_no_rule():
    """The bus spacings shift normally except when a occupies level one."""
    labels, dims = ("a", "bus"), (3, 2)
    rotation = np.eye(6)[[0, 1, 3, 2, 4, 5]]
    projection = OperatorProjection(labels, dims, labels, dims, rotation)
    terms = EffectiveTerms(labels, dims, np.zeros((6, 6)), projection=projection, label="prior")
    with pytest.raises(ValueError, match="no retarget rule converts it"):
        eliminate(_flux_bus_chip("two_level", effective_terms=(terms,)), "bus")


@pytest.mark.unit
@pytest.mark.parametrize("bus", ["fluxonium", "charge_basis", "transverse", "offset", "large_offset"])
def test_flux_line_that_is_no_frequency_modulation_has_no_rule(bus):
    """A flux line that is not N + beta I in the levels of its bus, or has no operator, raises before the reduction."""
    with pytest.raises(ValueError, match="no retarget rule converts it.*or keep the target"):
        eliminate(_flux_bus_chip(bus), "bus")


@pytest.mark.unit
def test_flux_line_turned_transverse_by_an_earlier_map_has_no_rule():
    """An earlier pi/4 rotation of a two-level bus turns its N into (I + X)/2, which no rule converts."""
    rotation = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)
    with pytest.raises(ValueError, match="no retarget rule converts it"):
        eliminate(_flux_bus_chip("two_level", RWA(), _rotated_bus(rotation)), "bus")


@pytest.mark.unit
def test_flux_line_with_carrier_bands_has_no_rule_after_a_map_to_n():
    """A line (I + X)/2 that an earlier rotation maps to N raises, since RWA() filters its charge bands first."""
    rotation = np.array([[1.0, 1.0], [-1.0, 1.0]]) / np.sqrt(2)
    with pytest.raises(ValueError, match="no retarget rule converts it"):
        eliminate(_flux_bus_chip("half_x", RWA(), _rotated_bus(rotation)), "bus")


@pytest.mark.unit
def test_flux_line_whose_band_the_source_drops_has_no_rule():
    """A flux line raises when keep_bands of the source chip drops its zero-charge band."""
    with pytest.raises(ValueError, match="no retarget rule converts it"):
        eliminate(_flux_bus_chip("duffing", RWA(keep_bands={(1, -1), (-1, 1)})), "bus")


class _QuadratureFluxLine(FluxDrive):
    """A flux line that applies the quadrature signal.q times the flux operator."""

    def hamiltonian(self, device, signal):
        return signal.q * as_operator_expr(device.flux_coupling_operator(), labels=(device.label,),
                                           dims=(device.local_space().dimension,), name="H_q")


class _DoubledFluxLine(FluxDrive):
    """A flux line that delivers twice the scheduled waveform."""

    def signal(self, pulse, target):
        return super().signal(pulse, target).polar_scaled(2.0, 0.0)


class _PlainFluxLine(FluxDrive):
    """A subclass of FluxDrive that changes nothing."""


@pytest.mark.unit
@pytest.mark.parametrize("line_type", [_QuadratureFluxLine, _DoubledFluxLine, _PlainFluxLine],
                         ids=["quadrature", "doubled", "plain"])
def test_flux_line_of_a_subclass_has_no_rule(line_type):
    """A FluxDrive subclass raises before the reduction, since it can change the signal or the operator."""
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="a")
    b = DuffingTransmon(freq=5.3, anharmonicity=-0.25, levels=3, label="b")
    bus = DuffingTransmon(freq=6.5, anharmonicity=-0.25, levels=3, label="bus")
    chip = Chip([a, b, bus], [Capacitive(a, bus, g=0.06), Capacitive(b, bus, g=0.06)],
                control_equipment=ControlEquipment([line_type(bus, label="flux")]))
    with pytest.raises(ValueError, match="no retarget rule converts it"):
        eliminate(chip, "bus")


def _exchange_terms_chip(keep_bands):
    """Return the 5.0/5.3/6.5 GHz chip whose 0.06 GHz exchange legs are EffectiveTerms, under RWA(keep_bands)."""
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="a")
    b = DuffingTransmon(freq=5.3, anharmonicity=-0.25, levels=3, label="b")
    bus = DuffingTransmon(freq=6.5, anharmonicity=-0.25, levels=3, label="bus")
    lower = np.diag(np.sqrt([1.0, 2.0]), 1)
    leg = 0.06 * (np.kron(lower.T, lower) + np.kron(lower, lower.T))
    legs = tuple(EffectiveTerms((label, "bus"), (3, 3), leg, label=f"leg_{label}") for label in ("a", "b"))
    # Couplings of zero strength make a and b the survivors of the bus.
    return Chip([a, b, bus], [Capacitive(a, bus, g=0.0), Capacitive(b, bus, g=0.0)],
                approximation=RWA(keep_bands=keep_bands), effective_terms=legs,
                control_equipment=ControlEquipment([FluxDrive(bus, label="flux")]))


@pytest.mark.unit
@pytest.mark.filterwarnings("ignore:At the band tolerance, the explicit coupling term 'elim_bus' vanishes entirely")
def test_flux_line_whose_pump_the_reduced_chip_drops_has_no_rule():
    """A flux line raises when the reduced chip's keep_bands drop the exchange bands of its pump."""
    with pytest.raises(EliminationError, match="lacks the exchange element.*keep_bands.*unwire.*keep the coupler"):
        eliminate(_exchange_terms_chip({(0,)}), "bus")


@pytest.mark.unit
def test_filtering_the_explicit_edge_leaves_exchange_in_the_retained_term():
    """Both assembly paths name the filtered edge while the two virtual legs still mediate exchange."""
    from quchip import AccuracyWarning
    from quchip.algebra.array import array_kernel
    from quchip.analysis.sw import bare_hamiltonian
    from quchip.engine.assembly import resolve_system, resolved_energy_interactions

    chip = _exchange_terms_chip({(0,)})
    chip.disconnect()
    message = ("At the band tolerance, the explicit coupling term 'elim_bus' vanishes entirely "
               "under RWA(keep_bands={(0,)}).")
    with pytest.warns(AccuracyWarning) as caught:
        reduced = eliminate(chip, "bus").chip
    assert [str(w.message) for w in caught] == [message]
    with pytest.warns(AccuracyWarning) as local:
        terms = list(resolved_energy_interactions(reduced, resolve_system(reduced, array_kernel()),
                                                  reduced.approximation))
    with pytest.warns(AccuracyWarning) as full:
        h, labels, dims = bare_hamiltonian(reduced, approximation=reduced.approximation)
    assert [str(w.message) for w in local] == [str(w.message) for w in full] == [message]
    assert labels == ["a", "b"] and dims == (3, 3)
    exchange = 0.06**2 * (1 / (5.0 - 6.5) + 1 / (5.3 - 6.5)) / 2
    assert sum(op[3, 1] for op, support in terms if support == (0, 1)) == pytest.approx(exchange, abs=1e-14)
    assert h[3, 1] == pytest.approx(exchange, abs=1e-14)


@pytest.mark.unit
def test_flux_pump_read_in_retained_coordinates_without_exchange_has_no_rule():
    """A pump that an earlier X map on a survivor leaves with pair-creation bands alone raises."""
    a, b = Resonator(freq=5.0, levels=2, label="a"), Resonator(freq=5.3, levels=2, label="b")
    bus = Resonator(freq=6.5, levels=2, label="bus")
    lower = np.array([[0.0, 1.0], [0.0, 0.0]])
    leg = 0.06 * (np.kron(lower.T, lower) + np.kron(lower, lower.T))
    flip = OperatorProjection(("a",), (2,), ("a",), (2,), np.array([[0.0, 1.0], [1.0, 0.0]]))
    terms = (EffectiveTerms(("a",), (2,), np.zeros((2, 2)), projection=flip, label="prior"),
             *(EffectiveTerms((label, "bus"), (2, 2), leg, label=f"leg_{label}") for label in ("a", "b")))
    chip = Chip([a, b, bus], [Capacitive(a, bus, g=0.0), Capacitive(b, bus, g=0.0)],
                approximation=RWA(keep_bands={(0,), (1, 1), (-1, -1)}), effective_terms=terms,
                control_equipment=ControlEquipment([FluxDrive(bus, label="flux")]))
    with pytest.raises(EliminationError, match="lacks the exchange element"):
        eliminate(chip, "bus")


@pytest.mark.unit
def test_flux_pump_whose_exchange_element_the_reduced_chip_prunes_has_no_rule():
    """A pump whose exchange bands are pruned against a large diagonal charge element moves no exchange and raises."""
    from quchip.interop.eigenbasis import EigenbasisDevice

    charge = np.array([[0.0, 1.0], [1.0, 2e6]])
    a = EigenbasisDevice([0.0, 5.0], charge_operator=charge, label="a")
    b = EigenbasisDevice([0.0, 5.3], charge_operator=charge, label="b")
    bus = Resonator(freq=6.5, levels=2, label="bus")
    chip = Chip([a, b, bus], [Capacitive(a, bus, g=0.06), Capacitive(b, bus, g=0.06)], approximation=RWA(),
                control_equipment=ControlEquipment([FluxDrive(bus, label="flux")]))
    with pytest.raises(EliminationError, match="lacks the exchange element"):
        eliminate(chip, "bus")


@pytest.mark.unit
def test_flux_line_whose_pump_keeps_its_exchange_bands_converts():
    """The same chip with keep_bands that hold the exchange bands converts with the gain dJ_domega_c."""
    result = eliminate(_exchange_terms_chip({(0,), (1, -1), (-1, 1)}), "bus")
    (gain,) = result.chip.control_equipment.signal_chain
    assert complex(gain.factor).real == pytest.approx(0.06**2 / 2 * (1 / 1.5**2 + 1 / 1.2**2), rel=1e-12)


def _flux_bridge_chip():
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.24, levels=3, label="q1")
    fc = FluxTunableTransmon(freq=6.3, anharmonicity=-0.2, levels=3, label="fc")
    couplings = [Capacitive(q0, fc, g=0.08, label="leg0"), Capacitive(q1, fc, g=0.08, label="leg1")]
    flux = FluxDrive(fc, label="flux_fc")
    chip = Chip(
        [q0, q1, fc],
        couplings=couplings,
        control_equipment=ControlEquipment([flux]),
    )
    return chip, flux


def test_flux_drive_on_eliminated_bridge_converts_to_parametric_pump():
    """A FluxDrive on the bridge mode becomes a ParametricDrive on the emitted edge."""
    chip, flux = _flux_bridge_chip()
    res = eliminate(chip, "fc")
    reduced = res.chip

    ce = reduced.control_equipment
    assert ce is not None
    (line,) = ce.lines
    assert line.label == flux.label  # retargeting preserves the line label
    assert isinstance(line, ParametricDrive)
    assert line.target_label == "elim_fc"

    (gain,) = ce.signal_chain
    assert gain.line == flux.label
    assert np.isclose(complex(gain.factor).real, float(res.effective_params["exchange"]["dJ_domega_c"]))


def test_flux_drive_on_a_subclass_of_the_coupler_takes_the_flux_rule():
    """A FluxDrive on a subclass of the coupler converts as on the coupler, with a positive gain."""
    class Coupler(FluxTunableTransmon):
        pass

    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.24, levels=3, label="q1")
    fc = Coupler(freq=6.3, anharmonicity=-0.2, levels=3, label="fc")
    chip = Chip([q0, q1, fc], couplings=[Capacitive(q0, fc, g=0.08, label="leg0"), Capacitive(q1, fc, g=0.08)],
                control_equipment=ControlEquipment([FluxDrive(fc, label="bias")]))

    res = eliminate(chip, "fc")

    (line,) = res.chip.control_equipment.lines
    (gain,) = res.chip.control_equipment.signal_chain
    assert isinstance(line, ParametricDrive) and line.label == "bias"
    # With the coupler above both qubits, J = g0 g1 / 2 (1/D0 + 1/D1) is negative and grows with its frequency.
    assert float(res.effective_params["exchange"]["j_eff"]) < 0
    assert complex(gain.factor).real == pytest.approx(0.08 * 0.08 / 2 * (1 / 1.3**2 + 1 / 1.1**2), rel=1e-6)


def test_charge_drive_on_eliminated_leaf_still_raises_with_upgraded_message():
    """A ChargeDrive probe on an eliminated leaf raises ValueError that says to unwire the line or keep the target."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    probe = ChargeDrive(r, label="probe")
    chip = Chip(
        [q, r],
        couplings=[Capacitive(q, r, g=0.05)],
        control_equipment=ControlEquipment([probe]),
    )
    with pytest.raises(ValueError) as exc_info:
        eliminate(chip, "r")
    message = str(exc_info.value)
    assert "no retarget rule converts it" in message
    assert "chip.unwire('probe')" in message and "or keep the target" in message


def test_parametric_drive_on_doomed_leg_edge_raises():
    """A pump line on a leg coupling of the eliminated mode always raises (no edge->? rule ships)."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    leg = TunableCapacitive(q, r, g_0=0.05, label="leg")
    pump = ParametricDrive(leg, label="pump")
    chip = Chip(
        [q, r],
        couplings=[leg],
        control_equipment=ControlEquipment([pump]),
    )
    with pytest.raises(ValueError) as exc_info:
        eliminate(chip, "r")
    message = str(exc_info.value)
    assert "no retarget rule converts it" in message
    assert "chip.unwire('pump')" in message and "or keep the target" in message


def _three_survivor_chip(signal_chain=None):
    qs = [DuffingTransmon(freq=f, anharmonicity=-0.25, levels=3, label=f"q{i}") for i, f in enumerate([5.0, 5.2, 5.4])]
    fc = FluxTunableTransmon(freq=6.3, anharmonicity=-0.2, levels=3, label="fc")
    legs = [Capacitive(q, fc, g=0.08, label=f"leg{i}") for i, q in enumerate(qs)]
    equipment = ControlEquipment([FluxDrive(fc, label="cflux")], signal_chain=signal_chain)
    return Chip(qs + [fc], couplings=legs, control_equipment=equipment)


@pytest.mark.unit
def test_flux_pump_label_that_the_source_signal_chain_names_has_no_rule():
    """A generated pump label that a Crosstalk of the source already feeds raises, since that signal would add to it."""
    from quchip.control.signal import Crosstalk

    chip = _three_survivor_chip(signal_chain=[Crosstalk("cflux", "cflux_q0_q2", beta=1.0)])
    with pytest.raises(EliminationError, match="label 'cflux_q0_q2' already names"):
        eliminate(chip, "fc")


@pytest.mark.unit
def test_flux_line_named_like_an_emitted_edge_raises():
    """A flux line named like the edge that eliminate() emits for a and d raises, since the edge would shadow it."""
    survivors = [DuffingTransmon(freq=f, anharmonicity=-0.25, levels=3, label=label)
                 for label, f in (("a", 5.0), ("b", 5.3), ("d", 5.5))]
    bus = DuffingTransmon(freq=6.5, anharmonicity=-0.25, levels=3, label="c")
    chip = Chip([*survivors, bus], [Capacitive(q, bus, g=0.06) for q in survivors],
                control_equipment=ControlEquipment([FluxDrive(bus, label="elim_c_a_d")]))
    with pytest.raises(EliminationError, match="emitted edge 'elim_c_a_d'.*Rename the line"):
        eliminate(chip, "c")


@pytest.mark.unit
def test_survivor_line_named_like_the_emitted_edge_raises():
    """A charge line of a survivor named like the emitted edge raises, since the edge would shadow it."""
    chip, flux = _flux_bridge_chip()
    chip = Chip(chip.devices, couplings=chip.couplings, control_equipment=ControlEquipment(
        [flux, ChargeDrive(chip["q0"], label="elim_fc")]))
    with pytest.raises(EliminationError, match="emitted edge 'elim_fc'.*Rename the line"):
        eliminate(chip, "fc")


@pytest.mark.validation
def test_flux_drive_on_three_survivor_mode_converts_one_pump_per_edge():
    """One flux knob moves every pairwise J; the conversion emits one weighted pump per emitted edge."""
    from quchip.control.signal import Crosstalk, Gain

    res = eliminate(_three_survivor_chip(), "fc")
    ce = res.chip.control_equipment
    assert ce is not None

    exchange = res.effective_params["exchange"]
    assert set(exchange) == {("q0", "q1"), ("q0", "q2"), ("q1", "q2")}

    lines = {line.label: line for line in ce.lines}
    assert all(isinstance(line, ParametricDrive) for line in lines.values())
    # The first emitted pair's pump keeps the flux line's label (static,
    # emission-order choice); the rest carry derived labels.
    assert set(lines) == {"cflux", "cflux_q0_q2", "cflux_q1_q2"}
    pump_targets = {line.target_label for line in lines.values()}
    assert pump_targets == {entry["coupling"] for entry in exchange.values()}

    copies = [t for t in ce.signal_chain if isinstance(t, Crosstalk)]
    gains = {t.line: t for t in ce.signal_chain if isinstance(t, Gain)}
    assert {(c.source, c.victim, c.beta) for c in copies} == {
        ("cflux", "cflux_q0_q2", 1.0),
        ("cflux", "cflux_q1_q2", 1.0),
    }
    # Every pump carries its own linearized weight — no ratios anywhere.
    expected_gain = {
        ("q0", "q1"): "cflux",
        ("q0", "q2"): "cflux_q0_q2",
        ("q1", "q2"): "cflux_q1_q2",
    }
    for pair, pump_label in expected_gain.items():
        assert np.isclose(complex(gains[pump_label].factor).real, float(exchange[pair]["dJ_domega_c"]))
    # Copies precede gains in the chain: a Gain on a copy-fed line is a
    # no-op until the copy has landed.
    chain_types = [type(t).__name__ for t in ce.signal_chain]
    assert chain_types.index("Gain") > max(i for i, t in enumerate(chain_types) if t == "Crosstalk")
