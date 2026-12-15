"""Tests for the model-reduction transform ``eliminate()``."""

import pytest

from quchip import Capacitive, Chip, DuffingTransmon, Resonator


def test_eliminate_bridge_fold_target_and_preserved_edge_are_each_counted_exactly_once():
    """A foldable edge and a preserved edge between the same pair each contribute exactly once."""
    from quchip.analysis.sw import bare_hamiltonian, bare_index
    from quchip.transformations import eliminate
    from quchip.declarative.models import CouplingModel
    from quchip.declarative.parameters import Scalar, parameter

    class CustomExchange(CouplingModel):
        """Minimal honest exchange coupling that owns its authored interaction."""

        j: Scalar = parameter(unit="GHz")

        def interaction(self, a, b, p):
            return p.j * (a.adag * b.a + a.a * b.adag)

    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=2, label="q0")
    q1 = DuffingTransmon(freq=5.1, anharmonicity=-0.25, levels=2, label="q1")
    bus = Resonator(freq=7.0, levels=3, label="bus")
    direct_j = 0.01
    foldable_g = 0.02
    chip = Chip(
        [q0, q1, bus],
        couplings=[
            Capacitive(q0, bus, g=0.05, label="leg0"),
            Capacitive(q1, bus, g=0.05, label="leg1"),
            Capacitive(q0, q1, g=foldable_g, label="foldable"),
            CustomExchange(q0, q1, j=direct_j, label="preserved"),
        ],
    )

    res = eliminate(chip, "bus")
    reduced = res.chip

    assert {c.label for c in reduced.couplings} == {"foldable", "preserved", "elim_bus"}
    assert float(reduced.coupling_map["preserved"].j) == pytest.approx(direct_j)  # untouched

    j_mediated_expected = 0.05 * 0.05 / 2.0 * (1.0 / (5.0 - 7.0) + 1.0 / (5.1 - 7.0))
    total_expected = foldable_g + direct_j + j_mediated_expected

    h, labels, dims = bare_hamiltonian(reduced)
    row = bare_index(labels, dims, "q0")
    col = bare_index(labels, dims, "q1")
    assert complex(h[row, col]).real == pytest.approx(total_expected, rel=1e-6)


def test_eliminate_three_survivors_emits_pairwise_edges_matching_yan_formula():
    """A mode touching three survivors emits one edge per pair, each carrying the Yan mediated J."""
    from quchip.transformations import eliminate

    qs = [DuffingTransmon(freq=5.0 + 0.15 * i, anharmonicity=-0.25, levels=3, label=f"q{i}") for i in range(3)]
    bus = Resonator(freq=7.0, levels=4, label="bus")
    chip = Chip(qs + [bus], couplings=[Capacitive(q, bus, g=0.06, label=f"leg{i}") for i, q in enumerate(qs)])

    res = eliminate(chip, "bus")
    reduced = res.chip
    assert sorted(d.label for d in reduced.devices) == ["q0", "q1", "q2"]
    pairs = {frozenset((c.device_a_label, c.device_b_label)) for c in reduced.couplings}
    assert pairs == {frozenset({"q0", "q1"}), frozenset({"q0", "q2"}), frozenset({"q1", "q2"})}
    assert all(type(c) is Capacitive for c in reduced.couplings)

    exchange = res.effective_params["exchange"]
    assert set(exchange) == {("q0", "q1"), ("q0", "q2"), ("q1", "q2")}
    freqs = {q.label: q.freq for q in qs}
    for (a, b), entry in exchange.items():
        delta_a = freqs[a] - 7.0
        delta_b = freqs[b] - 7.0
        expected = 0.06 * 0.06 / 2.0 * (1.0 / delta_a + 1.0 / delta_b)
        assert float(entry["j_eff"]) == pytest.approx(expected, rel=1e-6)
