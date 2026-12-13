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
    Qubit,
    Resonator,
)
from quchip.analysis.sw import EliminationError
from quchip.chip.effective import EffectiveTerms, OperatorProjection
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
def test_flux_line_whose_band_the_source_drops_has_no_rule():
    """A flux line raises when keep_bands of the source chip drops its zero-charge band."""
    with pytest.raises(ValueError, match="no retarget rule converts it"):
        eliminate(_flux_bus_chip("duffing", RWA(keep_bands={(1, -1), (-1, 1)})), "bus")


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


def _flux_bridge_chip():
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.24, levels=3, label="q1")
    fc = FluxTunableTransmon(freq=6.3, anharmonicity=-0.2, levels=3, label="fc")
    couplings = [Capacitive(q0, fc, g=0.08, label="leg0"), Capacitive(q1, fc, g=0.08, label="leg1")]
    flux = FluxDrive(fc, label="flux_fc")
    chip = Chip([q0, q1, fc], couplings=couplings, control_equipment=ControlEquipment([flux]))
    return chip, flux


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
