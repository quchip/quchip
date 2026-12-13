"""Labeling margins and typed errors of eliminate() (#198), its virtual-state pathways (#199), and loss diagnostics."""

import itertools

import numpy as np
import pytest

from quchip import Capacitive, Chip, DuffingTransmon, EliminationError, Exact, Resonator, eliminate


def bus_chip(f_bus, backend="qutip", spectator=False):
    """The chip of #198 and #199: two transmons coupled through a bus, optionally with a spectator on qb."""
    a = DuffingTransmon(freq=5.05, anharmonicity=-0.22, levels=3, label="qa")
    b = DuffingTransmon(freq=5.35, anharmonicity=-0.24, levels=3, label="qb")
    bus = Resonator(freq=f_bus, levels=4, label="bus")
    devices = [a, b, bus]
    couplings = [Capacitive(a, bus, g=0.07, label="ga"), Capacitive(b, bus, g=0.07, label="gb")]
    if spectator:
        c = DuffingTransmon(freq=5.9, anharmonicity=-0.2, levels=2, label="qc")
        devices.append(c)
        couplings.append(Capacitive(b, c, g=0.01, label="gc"))
    return Chip(devices, couplings, approximation=Exact(), backend=backend)


@pytest.mark.unit
def test_labeling_entry_reports_the_overlap_conditioning_and_residual():
    """The exact route reports the overlap matrix's smallest eigenvalue and its orthonormalization residual;
    the SW route has no labeling entry."""
    entry = eliminate(bus_chip(5.08), "bus", method="exact").validity["bus_labeling"]
    assert set(entry["labels"]) == {(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)}
    assert entry["threshold"] == 0.5 + 1e-6 and entry["residual_threshold"] == 1e-9
    assert 0 < entry["gram_min_eigenvalue"] < 1 and 0 <= entry["residual"] < 1e-12
    np.testing.assert_allclose(entry["residual_margin"], 1e-9 - entry["residual"], rtol=0, atol=1e-24)
    assert "bus_labeling" not in eliminate(bus_chip(5.08), "bus", method="sw").validity
    assert "bus_labeling weight margin=0.014 ✓" in eliminate(bus_chip(5.08), "bus", method="exact").describe()


@pytest.mark.unit
def test_sw_degeneracy_error_names_its_levels_and_coupling():
    """At 4.83 GHz, |qa=1, bus=1⟩ and |qa=2⟩ both lie at 9.88 GHz and couple through √2 · 0.07 GHz."""
    with pytest.raises(EliminationError) as caught:
        eliminate(bus_chip(4.83), "bus", method="sw")
    error = caught.value
    assert (error.route, error.check, error.levels) == ("sw", "degeneracy", ((1, 0, 1), (2, 0, 0)))
    np.testing.assert_allclose(abs(error.coupling), 0.07 * np.sqrt(2), rtol=1e-12)
    assert str(error).startswith("Schrieffer-Wolff reduction is undefined for degenerate levels with nonzero "
                                 "coupling. Keep the coupled levels together or change the operating point.")


@pytest.mark.validation
def test_element_pathways_sum_to_the_retained_second_order_part():
    """For every retained element, diagonal or not, the pathways sum to the reduced Hamiltonian minus its bare part."""
    chip = bus_chip(6.40)
    result = eliminate(chip, "bus", method="sw")
    bare = np.asarray(chip.hamiltonian().matrix())
    kept = [np.ravel_multi_index((a, b, 0), chip.dims) for a, b in itertools.product(range(3), range(3))]
    second = np.asarray(result.chip.hamiltonian().matrix()) - bare[np.ix_(kept, kept)]
    assert np.max(np.abs(second)) > 1e-2
    for (row, final), (column, initial) in itertools.product(enumerate(itertools.product(range(3), range(3))),
                                                             repeat=2):
        pathways = result.pathways(dict(zip(("qa", "qb"), final)), dict(zip(("qa", "qb"), initial)))
        np.testing.assert_allclose(sum(complex(value) for _, value in pathways), second[row, column],
                                   rtol=0, atol=1e-14)


@pytest.mark.unit
def test_pathways_keep_contributions_below_the_old_reporting_floor():
    """A 1e-7 GHz coupling across a 1e-5 GHz gap shifts the qubit by g²/Δ = −1e-9 GHz, through one pathway."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=2, label="q")
    r = Resonator(freq=5.0 + 1e-5, levels=2, label="r")
    result = eliminate(Chip([q, r], [Capacitive(q, r, g=1e-7)], approximation=Exact()), "r", method="sw")
    [(key, value)] = result.pathways({"q": 1})
    assert key == (0, 1)
    np.testing.assert_allclose(complex(value), -1e-14 / 1e-5, rtol=1e-9)


@pytest.mark.unit
def test_readout_loss_diagnostics_count_only_the_channels_the_readout_declares():
    """A retained channel on the readout alone stays out of kappa and the Purcell rate on every route."""
    from quchip import CollapseChannel, EffectiveTerms

    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    readout = Resonator(freq=7.0, levels=3, internal_quality_factor=200_000, label="r")
    lowering = np.diag(np.sqrt([1.0, 2.0]), 1)
    extra = EffectiveTerms(("r",), (3,), np.zeros((3, 3)), channels=(CollapseChannel(lowering, 0.01, "extra"),))
    chip = Chip([q, readout], [Capacitive(q, readout, g=0.08)], effective_terms=[extra])
    kappa = 2 * np.pi * 7.0 / 200_000
    for method, local in (("sw", False), ("exact", False), ("sw", True)):
        params = eliminate(chip, "r", method=method, local=local).effective_params["q"]
        np.testing.assert_allclose(float(params["kappa"]), kappa, rtol=1e-12)
        # The Purcell rate is kappa (g/Delta)^2 = kappa (0.08/2.0)^2 at leading order; the next order in g/Delta
        # changes it by 3 (0.08/2.0)^2 = 4.8e-3.
        np.testing.assert_allclose(float(params["purcell_rate"]), kappa * (0.08 / 2.0) ** 2, rtol=1e-2)
