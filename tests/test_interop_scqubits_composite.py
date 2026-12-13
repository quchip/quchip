"""Composite scqubits units, gauge, couplings and export boundaries."""

from __future__ import annotations

from quchip.approximations import Exact

from typing import Any

import numpy as np
import pytest

scq = pytest.importorskip("scqubits")

from quchip import Chip  # noqa: E402
from quchip.chip.couplings import Capacitive, Coupling, CrossKerr, TunableCapacitive  # noqa: E402
from quchip.devices import Resonator  # noqa: E402
from quchip.devices.fluxonium import Fluxonium  # noqa: E402
from quchip.devices.transmon import ChargeBasisTransmon  # noqa: E402
from quchip.interop.scqubits import from_scqubits, to_scqubits  # noqa: E402
from quchip.interop.scqubits.composite import (  # noqa: E402
    _product_interaction,
)


def _ground_shifted(evals: np.ndarray) -> np.ndarray:
    """Return the real spectrum sorted and shifted so the ground sits at zero."""
    evals = np.real(np.sort(np.asarray(evals)))
    return evals - evals[0]


def _solver_spectrum(chip: Chip, count: int) -> np.ndarray:
    """Return the engine-materialized lab-frame spectrum in ordinary GHz."""
    matrix = np.asarray(chip.resolve().hamiltonian().matrix())
    return _ground_shifted(np.linalg.eigvalsh(matrix)[:count])


def _transmon_oscillator_hilbertspace(units_per_ghz: float = 1.0) -> Any:  # type: ignore[valid-type]
    """Build the reference transmon <-> oscillator ``HilbertSpace`` with energies in the given unit."""
    tmon = scq.Transmon(EJ=30.0 * units_per_ghz, EC=0.2 * units_per_ghz, ng=0.25, ncut=31, truncated_dim=4,
                        id_str="tmon")
    osc = scq.Oscillator(E_osc=6.0 * units_per_ghz, truncated_dim=3, id_str="osc")
    hs = scq.HilbertSpace([tmon, osc])
    hs.add_interaction(g=0.035 * units_per_ghz, op1=tmon.n_operator, op2=osc.creation_operator, add_hc=True)
    return hs


@pytest.mark.parametrize(
    ("scqubits_version", "qutip_version", "rejected"),
    [("4.3.1", "5.3.1", True), ("4.3.1", "5.3.0", False), ("5.0", "5.3.1", False)],
)
def test_hilbertspace_rejects_scqubits_4_with_qutip_sparse_arrays(
    monkeypatch, scqubits_version, qutip_version, rejected
):
    """scqubits 4.x with QuTiP 5.3.1+ raises a clear ImportError on both composite paths."""
    import qutip

    hs = _transmon_oscillator_hilbertspace()
    chip = _transmon_oscillator_chip()
    monkeypatch.setattr(scq, "__version__", scqubits_version)
    monkeypatch.setattr(qutip, "__version__", qutip_version)
    for call in (lambda: from_scqubits(hs), lambda: to_scqubits(chip)):
        if rejected:
            with pytest.raises(ImportError, match="scqubits 5.0 or later"):
                call()
        else:
            call()


def test_hilbertspace_import_and_export_convert_scqubits_units(scqubits_mhz):
    """Composites import from MHz to GHz and export from GHz to MHz."""
    hs = _transmon_oscillator_hilbertspace(units_per_ghz=1e3)
    imported = _ground_shifted(np.asarray(from_scqubits(hs).dress().eigenvalues)[:6])
    np.testing.assert_allclose(imported, _ground_shifted(hs.eigenvals(evals_count=6)) / 1e3, atol=1e-6)

    chip = _transmon_oscillator_chip()
    exported = _ground_shifted(to_scqubits(chip).eigenvals(evals_count=6)) / 1e3
    np.testing.assert_allclose(exported, _solver_spectrum(chip, 6), atol=1e-6)


@pytest.mark.unit
def test_a_conversion_asks_for_one_eigensystem_of_each_subsystem(monkeypatch):
    """Import takes one scqubits eigensystem of each subsystem, and export one for each lifted subsystem."""
    import collections
    import sys

    calls: collections.Counter = collections.Counter()
    lifted: collections.Counter = collections.Counter()
    for cls in (scq.Transmon, scq.Oscillator, scq.Fluxonium):
        eigensys = cls.eigensys

        def counted(self, *args, _eigensys=eigensys, **kwargs):
            calls[self.id_str] += 1
            if sys._getframe(1).f_globals["__name__"].startswith("quchip"):
                lifted[self.id_str] += 1
            return _eigensys(self, *args, **kwargs)

        monkeypatch.setattr(cls, "eigensys", counted)
    tmon = scq.Transmon(EJ=30.0, EC=0.2, ng=0.25, ncut=31, truncated_dim=4, id_str="tmon")
    osc = scq.Oscillator(E_osc=6.0, truncated_dim=3, id_str="osc")
    flx = scq.Fluxonium(EJ=8.9, EC=2.5, EL=0.5, flux=0.5, cutoff=110, truncated_dim=5, id_str="flx")
    hs = scq.HilbertSpace([tmon, osc, flx])
    hs.add_interaction(g=0.035, op1=tmon.n_operator, op2=osc.creation_operator, add_hc=True)
    hs.add_interaction(g=0.02, op1=tmon.n_operator, op2=(np.eye(3), osc), add_hc=False)
    hs.add_interaction(g=0.01 + 0.002j, op1=(tmon.n_operator(), tmon), op2=flx.n_operator, add_hc=True)
    calls.clear()
    from_scqubits(hs)
    assert calls == {"tmon": 1, "osc": 1, "flx": 1}

    transmon = ChargeBasisTransmon(E_C=0.2, E_J=30.0, n_g=0.25, levels=4, num_basis=63, basis="eigen", label="tmon")
    first, second = Resonator(freq=6.0, levels=3, label="r1"), Resonator(freq=6.5, levels=3, label="r2")
    chip = Chip([transmon, first, second], couplings=[Capacitive(transmon, first, g=0.035, label="a"),
                                                      Capacitive(transmon, second, g=0.03, label="b"),
                                                      Capacitive(first, second, g=0.01, label="c")],
                approximation=Exact())
    lifted.clear()
    to_scqubits(chip)
    assert lifted == {"tmon": 1, "r1": 1, "r2": 1}


def test_driven_proxy_spectrum_gauge_consistent():
    """A charge term added to the frozen import reproduces the source spectrum."""
    tmon_o = scq.Transmon(EJ=30.0, EC=0.2, ng=0.25, ncut=31, truncated_dim=4, id_str="tmon")
    osc_o = scq.Oscillator(E_osc=6.0, truncated_dim=3, id_str="osc")
    hs_oracle = scq.HilbertSpace([tmon_o, osc_o])
    hs_oracle.add_interaction(g=0.035, op1=tmon_o.n_operator, op2=osc_o.creation_operator, add_hc=True)
    hs_oracle.add_interaction(g=0.5, op1=tmon_o.n_operator, op2=(np.eye(osc_o.truncated_dim), osc_o), add_hc=False)
    want = _ground_shifted(hs_oracle.eigenvals(evals_count=6))

    chip_exchange = from_scqubits(_transmon_oscillator_hilbertspace())
    device_t, device_osc = chip_exchange.devices
    charge_term = Coupling(
        device_t,
        device_osc,
        g=1.0,
        interaction=_product_interaction(
            0.5, np.asarray(device_t.charge_coupling_operator()), np.eye(device_osc.levels), False
        ),
        label="charge_proxy",
    )
    chip = Chip(
        devices=list(chip_exchange.devices),
        couplings=list(chip_exchange.couplings) + [charge_term],
        approximation=Exact(),
    )

    got = _ground_shifted(np.asarray(chip.dress().eigenvalues)[:6])
    np.testing.assert_allclose(got, want, atol=1e-6)


def _transmon_oscillator_chip() -> Chip:
    """A quchip transmon capacitively coupled to a resonator (non-RWA form).

    The coupling carries ``approximation=Exact()`` so the chip's own dressed spectrum uses
    the full ``g·Q_a Q_b`` form — the same form export emits — making
    the export oracle a clean, approximation-free comparison.
    """
    tmon = ChargeBasisTransmon(E_C=0.2, E_J=30.0, n_g=0.25, levels=4, num_basis=63, basis="eigen", label="tmon")
    res = Resonator(freq=6.0, levels=3, label="osc")
    return Chip([tmon, res], couplings=[Capacitive(tmon, res, g=0.035)], approximation=Exact())


@pytest.mark.validation
def test_export_spectrum_matches_chip_oracle():
    """The exported HilbertSpace spectrum matches the chip's dressed spectrum.

    quchip is the oracle here: the exported scqubits composite must reproduce
    the chip's own dressed energies (physics gate) to ``1e-6``.
    """
    chip = _transmon_oscillator_chip()
    hs = to_scqubits(chip)

    got = _ground_shifted(hs.eigenvals(evals_count=6))
    want = _solver_spectrum(chip, 6)
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_export_crosskerr_coupling_matches_oracle():
    """A ``CrossKerr`` chip exports its ``χ·n̂_a n̂_b`` interaction faithfully."""
    tmon = ChargeBasisTransmon(E_C=0.2, E_J=30.0, n_g=0.25, levels=4, num_basis=63, basis="eigen", label="tmon")
    res = Resonator(freq=6.0, levels=3, label="osc")
    chip = Chip([tmon, res], couplings=[CrossKerr(tmon, res, chi=0.01)])

    hs = to_scqubits(chip)
    got = _ground_shifted(hs.eigenvals(evals_count=6))
    want = _solver_spectrum(chip, 6)
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_export_product_coupling_matches_oracle():
    """A product-form ``Coupling`` exports its two operator factors faithfully."""
    tmon = ChargeBasisTransmon(E_C=0.2, E_J=30.0, n_g=0.25, levels=4, num_basis=63, basis="eigen", label="tmon")
    res = Resonator(freq=6.0, levels=3, label="osc")
    coupling = Coupling(
        tmon,
        res,
        g=0.03,
        op_a=lambda d: d.number_operator(),
        op_b=lambda d: d.lowering_operator() + d.raising_operator(),
    )
    # Export writes the full (non-RWA) product operator, so the chip's own
    # dressed spectrum must use the full form too — approximation=Exact().
    chip = Chip([tmon, res], couplings=[coupling], approximation=Exact())

    hs = to_scqubits(chip)
    got = _ground_shifted(hs.eigenvals(evals_count=6))
    want = _solver_spectrum(chip, 6)
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_export_raises_when_rwa_resolves_true_on_rwa_sensitive_coupling():
    """Band-RWA-sensitive couplings cannot be exported as complete products.

    scqubits export always emits the full (non-RWA) operator product; a chip
    that actually resolves approximation=RWA() for one of these couplings would silently
    export different physics than its own RWA-resolved dressed dynamics.
    Explicitly non-RWA export (exercised by ``test_export_*_matches_oracle``
    above) is the other half of this regression: it must keep succeeding.
    """

    def _pair():
        tmon = ChargeBasisTransmon(E_C=0.2, E_J=30.0, n_g=0.25, levels=4, num_basis=63, basis="eigen", label="tmon")
        res = Resonator(freq=6.0, levels=3, label="osc")
        return tmon, res

    tmon, res = _pair()
    with pytest.raises(ValueError, match="RWA"):
        to_scqubits(Chip([tmon, res], couplings=[Capacitive(tmon, res, g=0.035)]))

    tmon, res = _pair()
    with pytest.raises(ValueError, match="RWA"):
        to_scqubits(Chip([tmon, res], couplings=[TunableCapacitive(tmon, res, g_0=0.035)]))

    tmon, res = _pair()
    product_coupling = Coupling(
        tmon,
        res,
        g=0.03,
        op_a=lambda d: d.number_operator(),
        op_b=lambda d: d.lowering_operator() + d.raising_operator(),
    )
    with pytest.raises(ValueError, match="RWA"):
        to_scqubits(Chip([tmon, res], couplings=[product_coupling]))


def test_export_tunable_capacitive_matches_oracle():
    """A ``TunableCapacitive`` chip exports its effective dipole coupling faithfully.

    Exported in its full ``g_0·Q_a Q_b`` form (same as ``Capacitive``);
    the chip carries ``approximation=Exact()`` so its own dressed spectrum uses that form too,
    making the export oracle approximation-free.
    """
    tmon = ChargeBasisTransmon(E_C=0.2, E_J=30.0, n_g=0.25, levels=4, num_basis=63, basis="eigen", label="tmon")
    res = Resonator(freq=6.0, levels=3, label="osc")
    chip = Chip([tmon, res], couplings=[TunableCapacitive(tmon, res, g_0=0.035)], approximation=Exact())

    hs = to_scqubits(chip)
    got = _ground_shifted(hs.eigenvals(evals_count=6))
    want = _solver_spectrum(chip, 6)
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_export_fluxonium_warns_cross_basis():
    """Exporting a fluxonium (phase grid vs scqubits' cutoff basis) warns.

    The fluxonium's native dimension differs from its exported scqubits
    subsystem's, so the composites agree only to the cross-discretization level;
    a transmon+resonator export (matching bases) must not warn.
    """
    import warnings

    flx = Fluxonium(E_C=2.5, E_J=8.9, E_L=0.5, phi_ext=0.5, levels=4, basis="eigen", label="flx")
    res = Resonator(freq=6.0, levels=4, label="osc")
    chip = Chip([flx, res], couplings=[Capacitive(flx, res, g=0.02)], approximation=Exact())

    with pytest.warns(UserWarning, match="agree only to discretization accuracy"):
        assert isinstance(to_scqubits(chip), scq.HilbertSpace)

    # The transmon+resonator export shares scqubits' bases and must stay silent.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert isinstance(to_scqubits(_transmon_oscillator_chip()), scq.HilbertSpace)
