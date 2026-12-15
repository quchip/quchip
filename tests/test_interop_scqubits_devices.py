"""Device spectra and unit conversion across the scqubits adapter."""

from __future__ import annotations

import numpy as np
import pytest

scq = pytest.importorskip("scqubits")

from quchip import from_scqubits, to_scqubits  # noqa: E402
from quchip.backend import get_default_backend  # noqa: E402
from quchip.devices import DuffingTransmon  # noqa: E402
from quchip.devices.transmon import ChargeBasisTransmon  # noqa: E402


def _ground_shifted(evals: np.ndarray) -> np.ndarray:
    """Return the real spectrum shifted so the ground state sits at zero."""
    evals = np.real(np.sort(np.asarray(evals)))
    return evals - evals[0]


def _device_spectrum(device, count: int) -> np.ndarray:
    """Return the device's lowest ``count`` transition energies (``E_0 = 0``)."""
    matrix = np.asarray(device.hamiltonian().matrix())
    return _ground_shifted(np.linalg.eigvalsh(matrix)[:count])


def _oracle_spectrum(obj, count: int) -> np.ndarray:
    """Return the scqubits object's lowest ``count`` eigenvalues (``E_0 = 0``)."""
    return _ground_shifted(obj.eigenvals(evals_count=count))


def test_fluxonium_import_matches_scqubits_spectrum():
    """A Fluxonium's imported spectrum matches scqubits' at the cross-discretization tolerance."""
    flx = scq.Fluxonium(EJ=8.9, EC=2.5, EL=0.5, flux=0.5, cutoff=110, truncated_dim=5)
    dev = from_scqubits(flx)
    got = _device_spectrum(dev, 5)
    want = _oracle_spectrum(flx, 5)
    # quchip's plane-wave phase grid differs from scqubits' harmonic basis;
    # the physics is identical but the discretizations are not, so the two
    # spectra agree only to a relative tolerance (~1.5e-4), not to machine
    # precision.
    assert np.allclose(got, want, rtol=5e-4, atol=1e-6)


@pytest.mark.parametrize(
    ("make_source", "count", "tolerance"),
    [
        (lambda: scq.Transmon(EJ=30e3, EC=200.0, ng=0.25, ncut=31, truncated_dim=5), 5, {"atol": 1e-9}),
        (lambda: scq.TunableTransmon(EJmax=30e3, EC=200.0, d=0.1, flux=0.25, ng=0.0, ncut=31, truncated_dim=5),
         5, {"atol": 1e-9}),
        # Cross-discretization tolerance, as in test_fluxonium_import_matches_scqubits_spectrum.
        (lambda: scq.Fluxonium(EJ=8.9e3, EC=2.5e3, EL=0.5e3, flux=0.5, cutoff=110, truncated_dim=5), 5,
         {"rtol": 5e-4, "atol": 1e-6}),
        (lambda: scq.Oscillator(E_osc=5e3, truncated_dim=6), 6, {"atol": 1e-9}),
        (lambda: scq.KerrOscillator(E_osc=5e3, K=50.0, truncated_dim=6), 6, {"atol": 1e-9}),
        (lambda: scq.GenericQubit(E=4.5e3), 2, {"atol": 1e-9}),
    ],
    ids=["transmon", "tunable_transmon", "fluxonium", "oscillator", "kerr_oscillator", "generic_qubit"],
)
def test_import_converts_scqubits_units_to_ghz(scqubits_mhz, make_source, count, tolerance):
    """A source built in MHz imports with its scqubits spectrum converted to GHz."""
    source = make_source()
    np.testing.assert_allclose(
        _device_spectrum(from_scqubits(source), count), _oracle_spectrum(source, count) / 1e3, **tolerance
    )


def test_duffing_export_inverts_in_scqubits_units(scqubits_mhz):
    """A Duffing export under MHz keeps its GHz frequency and anharmonicity."""
    exported = to_scqubits(DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3))
    levels = _oracle_spectrum(exported, 3) / 1e3
    np.testing.assert_allclose([levels[1], levels[2] - 2 * levels[1]], [5.0, -0.25], atol=1e-6)


def test_export_of_traced_device_raises_value_error():
    """Exporting a device with a JAX-traced parameter raises ValueError rather than silently dropping it."""
    import jax

    @jax.jit
    def export_traced(e):
        return to_scqubits(ChargeBasisTransmon(E_C=0.2, E_J=e))

    with pytest.raises(ValueError):
        export_traced(30.0)


def _small_zero_pi(units_per_ghz: float = 1.0):
    """A deliberately small ZeroPi so the test stays a few seconds, with energies in the given unit."""
    grid = scq.Grid1d(-19.0, 19.0, 100)
    return scq.ZeroPi(
        grid=grid,
        EJ=10.0 * units_per_ghz,
        EL=0.04 * units_per_ghz,
        ECJ=20.0 * units_per_ghz,
        EC=0.04 * units_per_ghz,
        ng=0.1,
        flux=0.23,
        ncut=15,
        truncated_dim=4,
    )


@pytest.mark.validation
def test_zero_pi_import_matches_scqubits_spectrum_exactly():
    """One imported ZeroPi preserves both its independent spectrum and charge matrix elements."""
    zp = _small_zero_pi()
    dev = from_scqubits(zp)
    esys = zp.eigensys(evals_count=zp.truncated_dim)
    np.testing.assert_allclose(_device_spectrum(dev, 4), _ground_shifted(esys[0]), atol=1e-8)
    expected_charge = np.abs(np.asarray(zp.n_theta_operator(energy_esys=esys)))
    imported_charge = np.abs(np.asarray(get_default_backend().to_array(dev.charge_coupling_operator())))
    np.testing.assert_allclose(imported_charge, expected_charge, atol=1e-8)
