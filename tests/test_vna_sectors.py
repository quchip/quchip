"""Finite-probe VNA solves on the product states with total excitation N <= K."""

import warnings

import numpy as np
import pytest
from scipy import sparse

import quchip.dynamics.measurement as measurement
import quchip.dynamics.vna as vna_analysis
import quchip.dynamics.routes as routes
import quchip.dynamics._sector_stationary as sector_solver
from quchip import (RWA, VNA, Capacitive, Chip, DuffingTransmon, ExcitationCutoff,
                    PortNetwork, Resonator)
from quchip.declarative import CollapseChannel, CouplingModel, Scalar, parameter

OFFSETS = np.array([-0.02, -1e-3, -1e-5, 0.0, 1e-5, 1e-3, 0.02])


def feedline(*, dephasing=True, thermal_occupation=None, space=None, backend="qutip", drive=False):
    """Return a qubit and two resonators on a cascaded feedline, with 27 product states and N <= 6.

    ``drive=True`` adds a port ``"xy"`` on the qubit.
    """
    q = DuffingTransmon(freq=5.3, anharmonicity=-0.26, levels=3, label="q", T1=2e3, T2=1.5e3 if dephasing else None)
    r0 = Resonator(freq=6.5, levels=3, label="r0", internal_quality_factor=1e5, thermal_occupation=thermal_occupation)
    r1 = Resonator(freq=6.6, levels=3, label="r1", internal_quality_factor=1e5)
    network = PortNetwork(label="feedline")
    ports = [network.port(r.label, target=r, rate=2 * np.pi * 0.004) for r in (r0, r1)]
    network.cascade(*ports)
    network.expose("feed", input=ports[0], output=ports[-1])
    if drive:
        network.expose("xy", at=network.port("q", target=q, rate=2e-3))
    return Chip([q, r0, r1], [Capacitive(q, r0, g=0.06), Capacitive(r0, r1, g=0.01)], port_network=network,
                approximation=RWA(), space=space, backend=backend)


def probe_frequencies():
    """Return probe frequencies near the dressed first resonator."""
    return float(feedline().freq("r0")) + np.array([-0.002, 0.0007])


def readout_pairs(count, backend="qutip"):
    """Return ``count`` transmon-resonator pairs on one cascaded feedline, with ``9**count`` product states."""
    qubits = [DuffingTransmon(freq=5.3 - 0.1 * i, anharmonicity=-0.26, levels=3, label=f"q{i}", T1=3e4)
              for i in range(count)]
    resonators = [Resonator(freq=6.5 + 0.1 * i, levels=3, label=f"r{i}", internal_quality_factor=2e5)
                  for i in range(count)]
    network = PortNetwork(label="feedline")
    ports = [network.port(r.label, target=r, rate=2 * np.pi * 0.002) for r in resonators]
    network.cascade(*ports)
    network.expose("feed", input=ports[0], output=ports[-1])
    couplings = [Capacitive(q, r, g=0.04) for q, r in zip(qubits, resonators, strict=True)]
    return Chip(qubits + resonators, couplings, port_network=network, frame=5.2, approximation=RWA(), backend=backend)


class Shelving(CouplingModel):
    """Cross-Kerr shift and a jump that moves three photons from ``a`` into ``b``."""

    chi: Scalar = parameter(unit="GHz")
    rate: Scalar = parameter()

    def interaction(self, a, b, p):
        return p.chi * a.n * b.n

    def dissipation(self, a, b, p):
        return (CollapseChannel((a.a @ a.a @ a.a) * (b.adag @ b.adag @ b.adag), p.rate, "shelve"),)


def shelving_chip():
    """Return a probed resonator that shelves population in a slow mode, with 68 product states."""
    a = Resonator(freq=6.0, levels=17, label="a")
    b = Resonator(freq=4.0, levels=4, label="b", T1=1e6)
    network = PortNetwork(label="line")
    network.expose("line", at=network.port("a", target=a, rate=0.05))
    return Chip([a, b], [Shelving(a, b, chi=0.04, rate=0.05)], port_network=network, approximation=RWA())


def cutoff_warnings(caught):
    """Return the automatic-cutoff warnings among ``caught``."""
    return [item for item in caught if "kept the automatic excitation cutoff" in str(item.message)]


def bus_pair_generator(max_total, *, decay=0.0, conserving=()):
    """Return the sector generator of two resonant qubits on the bus ``σ_1 + 2 σ_2``, with optional own decay."""
    lower = np.array([[0.0, 1.0], [0.0, 0.0]])
    first, second = np.kron(lower, np.eye(2)), np.kron(np.eye(2), lower)
    lowering = [first + 2 * second] + ([np.sqrt(decay) * first, np.sqrt(decay) * second] if decay else [])
    # The product order |00>, |01>, |10>, |11> lists the states by N, and N <= 1 keeps the first three.
    size = 3 if max_total == 1 else 4
    return sector_solver.SectorGenerator([1, 2, 1][:max_total + 1], np.zeros((size, size)),
                                         [op[:size, :size] for op in lowering], [op[:size, :size] for op in conserving])


def dense_stationary(lowering, drive):
    """Return the stationary state of ``H = i(c* L - c L†)`` with jumps ``L`` by a dense solve for ``ρ - |0><0|``."""
    dimension = lowering[0].shape[0]
    identity = np.eye(dimension)
    hamiltonian = sum(1j * (np.conj(c) * op - c * op.conj().T) for c, op in zip(drive, lowering))
    generator = -1j * (np.kron(hamiltonian, identity) - np.kron(identity, hamiltonian.T))
    for op in lowering:
        decay = op.conj().T @ op
        generator += np.kron(op, op.conj()) - 0.5 * np.kron(decay, identity) - 0.5 * np.kron(identity, decay.T)
    generator[0] = identity.reshape(-1)
    vacuum = np.zeros(dimension**2, dtype=complex)
    vacuum[0] = 1.0
    correction = np.linalg.solve(generator, vacuum - generator @ vacuum)
    return (vacuum + correction).reshape(dimension, dimension)


@pytest.mark.unit
@pytest.mark.parametrize("beta, conserving", [(0.0, ()), (0.1, (np.diag([0.0, 1.0, 1.0, 2.0]),)), (0.1, (np.eye(4),))],
                         ids=["no_probe", "number_dephasing", "identity_jump"])
def test_the_uniqueness_check_finds_a_second_stationary_state(beta, conserving):
    """At N <= 1 the dark state stays stationary without a probe, and conserving jumps do not hide it."""
    generator = bus_pair_generator(1, conserving=conserving)
    with pytest.raises(ValueError, match="more than one stationary state"):
        generator.stationary(0.0, [beta])


@pytest.mark.unit
def test_the_uniqueness_bound_of_a_large_sector_counts_the_channels_of_each_device():
    """1100 one-excitation states share one port and each decay on their own; the bound proves no dark state."""
    count = 1100
    shape = (count + 1, count + 1)
    port = sparse.csr_matrix((np.full(count, 0.1), (np.zeros(count, dtype=int), np.arange(1, count + 1))), shape)
    local = [sparse.csr_matrix(([1e-2], ([0], [state])), shape) for state in range(1, count + 1)]
    # The port alone leaves count - 1 dark states. With the local channels the Gershgorin bound of the sum is
    # negative, but each state decays at 1e-4 / ns on its own.
    assert sector_solver.has_dark_state([1, count], [port])
    assert not sector_solver.has_dark_state([1, count], [port, *local])


@pytest.mark.unit
def test_two_starts_resolve_a_slowly_emptied_dark_state():
    """Qubit decay at 1e-6 / ns empties the dark state slowly; the solve matches a dense one, and raises without it."""
    beta, vacuum = 1e-6, np.diag([1.0, 0.0, 0.0, 0.0])
    lower = np.array([[0.0, 1.0], [0.0, 0.0]])
    first, second = np.kron(lower, np.eye(2)), np.kron(np.eye(2), lower)
    expected = dense_stationary([first + 2 * second, np.sqrt(1e-6) * first, np.sqrt(1e-6) * second], [beta, 0.0, 0.0])
    solved = bus_pair_generator(2, decay=1e-6).stationary(0.0, [beta, 0.0, 0.0])
    np.testing.assert_allclose(solved.state - vacuum, expected - vacuum, rtol=0,
                               atol=1e-8 * np.linalg.norm(expected - vacuum))
    # Without it the dark state empties at a rate of order beta^2, which the solve cannot resolve.
    with pytest.raises(ValueError, match="cannot resolve"):
        bus_pair_generator(2).stationary(0.0, [beta])


def test_automatic_cutoff_finds_population_shelved_above_the_first_cutoff():
    """N <= 2 never reaches the shelving jump; the comparison of adjacent cutoffs raises K until the means agree."""
    chip, frequencies, beta = shelving_chip(), 6.0 + np.array([-0.004, 0.0, 0.004]), 0.02
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        automatic = VNA(chip).finite_power(frequencies, beta)
    product = VNA(chip).finite_power(frequencies, beta, options={})
    first = VNA(chip.with_space(ExcitationCutoff(max_total=2))).finite_power(frequencies, beta)
    (warning,) = cutoff_warnings(caught)
    diagnostics = automatic.diagnostics[0]
    assert diagnostics["cutoff_choice"] == "automatic" and diagnostics["excitation_cutoff"] == 5
    assert diagnostics["cutoff_check"]["status"] == "passed" and diagnostics["cutoff_check"]["compared_with"] == 4
    assert "N <= 5:" in str(warning.message) and "N <= 4 changes" in str(warning.message)
    assert warning.filename == __file__
    assert np.max(np.abs(np.asarray(first.values) - np.asarray(product.values))) > 0.1 * beta
    np.testing.assert_allclose(automatic.values, product.values, rtol=0, atol=1e-6 * beta)


@pytest.mark.unit
def test_the_cutoff_check_compares_every_grid_point():
    """A small point that changes fails the check, while changes below the floor pass."""
    def points(means):
        return [measurement._SectorPoint(None, np.atleast_1d(mean), np.zeros(1), np.zeros(1), None, {})
                for mean in means]

    # Relative to the grid maximum the change is 1e-7, but relative to its own point it is 9e-6.
    assert measurement._sector_change(points([1.0, 1e-2]), points([1.0, 1e-2 * (1 + 1e-5)]), False) > 1e-6
    # A point at 1e-10 of the maximum is below the floor of 1e-9 absolute, even when it doubles.
    assert measurement._sector_change(points([1.0, 1e-10]), points([1.0, 2e-10]), False) < 1e-6


@pytest.mark.unit
def test_the_cutoff_check_compares_every_noise_offset():
    """The noise check fails on a change in the background beside a narrow peak, not only at the peak."""
    background = np.full((7, 2, 2), 1e-2)
    background[3] = 1.0

    def points(excess):
        return [measurement._SectorPoint(None, np.ones(1), np.zeros(1), np.zeros(1), excess, {})]

    shifted = background.copy()
    shifted[0] *= 1 + 1e-5
    assert measurement._sector_change(points(background), points(shifted), True) > 1e-6
    assert measurement._sector_change(points(background), points(shifted), False) == 0.0


@pytest.mark.unit
def test_the_noise_solve_takes_each_missing_negative_offset(monkeypatch):
    """A grid that is symmetric only to round-off solves the negative of its first offset, not its reversed neighbor."""
    offsets = np.array([-0.02000000000001, -0.01, 0.0, 0.01, 0.02])
    grids, resolvent = [], sector_solver.SectorGenerator.resolvent

    def record(self, frequency, drive, source, grid, observables, *args):
        grids.append(np.asarray(grid))
        return resolvent(self, frequency, drive, source, grid, observables, *args)

    monkeypatch.setattr(sector_solver.SectorGenerator, "resolvent", record)
    VNA(feedline(space=ExcitationCutoff(max_total=2))).measure(6.5, 0.01, noise_frequencies=offsets)
    assert grids and all(np.any(grid == 0.02000000000001) and np.any(grid == -0.02) for grid in grids)


@pytest.mark.unit
def test_the_output_checks_compare_every_offset_and_delay():
    """A small sample beside a large one fails the check, although the norm over the grid barely changes."""
    zeros, peak, shifted = np.zeros(2), np.array([1.0, 0.0]), np.array([1.0, 5e-7])
    # At the second sample, the change is 5e-7 over the floor, 1e-3 of the peak.
    spectra = [(peak, zeros, 1.0, 0.5), (shifted, zeros, 1.0, 0.5), (shifted, zeros, 1.0, 0.5)]
    assert vna_analysis._spectrum_change(*spectra[:2]) == pytest.approx(5e-7 / (5e-7 + 1e-3))
    cutoff, _, check = routes.automatic_cutoff(5, lambda total, lower: spectra[total - 2],
                                               vna_analysis._spectrum_change, fits=lambda total: True,
                                               states=lambda total: total)
    assert cutoff == 4 and check.status == "passed"
    assert vna_analysis._correlation_change((peak, 1.0, 2.0), (shifted, 1.0, 2.0)) > routes.CUTOFF_TOLERANCE
    # Each intensity sets its own scale, so a small output intensity is compared with itself.
    assert vna_analysis._correlation_change((peak, 1.0, 1e-6), (peak, 1.0, 1e-6 * (1 + 1e-5))) > 1e-6


@pytest.mark.unit
@pytest.mark.parametrize("method", ["finite_power", "measure"])
@pytest.mark.parametrize("case", ["passed", "noise", "memory"])
def test_automatic_cutoff_warns_once_at_the_call(monkeypatch, method, case):
    """One warning per call names K and the result of its check, at the caller's line."""
    monkeypatch.setattr(routes, "AUTOMATIC_SECTOR_STATES", 0)
    if case == "noise":
        monkeypatch.setattr(measurement, "_NOISE_CHECK_STATES", 0)
    if case == "memory":
        monkeypatch.setattr(measurement, "fits_memory", lambda size: False)
    vna, frequencies = VNA(feedline(dephasing=False)), probe_frequencies()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if method == "measure":
            result = vna.measure(frequencies, 1e-3, noise_frequencies=OFFSETS)
        else:
            result = vna.finite_power(frequencies, 1e-3)
    (warning,) = cutoff_warnings(caught)
    text, check = str(warning.message), result.diagnostics[0]["cutoff_check"]
    assert warning.filename == __file__
    cutoff = result.diagnostics[0]["excitation_cutoff"]
    if case == "memory":
        assert check["status"] == "not run" and f"N <= {cutoff}, not verified" in text
    else:
        assert check["status"] == "passed" and check["change"] <= 1e-6 and f"N <= {cutoff}:" in text
        assert ("and noise spectra by at most" in text) == (method == "measure" and case == "passed")
        assert ("noise spectra not compared" in text) == (method == "measure" and case == "noise")


@pytest.mark.validation
def test_twelve_pairs_approach_the_small_signal_response_as_beta_squared():
    """Of 3^24 product states, N <= 2 keeps 325; mean/beta - S follows the third-order term c |beta|^2."""
    chip = readout_pairs(12)
    frequency = float(chip.freq("r0"))
    small_signal = complex(np.asarray(VNA(chip).sweep(frequency).matrix)[0, 0])
    truncated = VNA(chip.with_space(ExcitationCutoff(max_total=2)))
    deviations = [(complex(np.ravel(truncated.finite_power(frequency, beta).values)[0]) / beta - small_signal) / beta**2
                  for beta in (2.5e-5, 5e-5)]
    # N <= 2 holds the whole third-order response, so the normalized deviation is the same at both amplitudes.
    assert abs(deviations[0]) > 0.1
    np.testing.assert_allclose(deviations[0], deviations[1], rtol=5e-3)
    measured = truncated.measure(frequency, 1e-3, noise_frequencies=[-0.01, -1e-4, 0.0, 1e-4, 0.01])
    assert measured.diagnostics[0]["retained_dimension"] == 325
    # A weak probe leaves the resonator close to a coherent state, so <a†a> is close to |<a>|^2.
    np.testing.assert_allclose(measured.photon_number("r0"), abs(measured.mode_amplitude("r0")) ** 2, rtol=1e-3)


def pumped(chip, port, frequency, amplitude):
    """Return a VNA of ``chip`` with one pump."""
    vna = VNA(chip)
    vna.pump(port, freq=frequency, amplitude=amplitude)
    return vna


def assert_same_output(sector, product, offsets, delays, *, port="feed", rtol):
    """Compare the spectra, fluxes and raw correlations of two VNAs, with ``rtol`` of each largest value."""
    def close(a, b):
        a, b = np.asarray(a), np.asarray(b)
        np.testing.assert_allclose(a, b, rtol=rtol, atol=rtol * np.max(np.abs(b)))

    spectra = [vna.output_spectrum(port, frequencies=offsets, **options)
               for vna, options in ((sector, {}), (product, {"options": {}}))]
    assert spectra[0].diagnostics["solver"] == "sector_stationary"
    assert spectra[1].diagnostics["solver"] == "stationary_resolvent"
    for name in ("signal_fluctuation_spectrum", "added_noise_spectrum"):
        close(getattr(spectra[0], name), getattr(spectra[1], name))
    close([spectra[0].signal_photon_flux, spectra[0].signal_coherent_flux],
          [spectra[1].signal_photon_flux, spectra[1].signal_coherent_flux])
    for method in ("g1", "g2"):
        values = [getattr(vna, method)(port, delays, **options)
                  for vna, options in ((sector, {}), (product, {"options": {}}))]
        close(values[0].unnormalized, values[1].unnormalized)
        close(values[0].values, values[1].values)
    return spectra


def test_the_cutoff_check_raises_k_for_output_statistics():
    """N <= 2 misses the shelved population; the comparison with K + 1 raises K until the statistics agree."""
    chip, offsets, delays = shelving_chip(), np.array([-0.004, 0.0, 0.004]), np.array([0.0, 5.0])
    automatic, product = (pumped(chip, "line", 6.0, 0.02) for _ in range(2))
    first = pumped(chip.with_space(ExcitationCutoff(max_total=2)), "line", 6.0, 0.02)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spectra = assert_same_output(automatic, product, offsets, delays, port="line", rtol=1e-5)
    warned = cutoff_warnings(caught)
    assert len(warned) == 3 and all(warning.filename == __file__ for warning in warned)
    diagnostics = spectra[0].diagnostics
    assert diagnostics["cutoff_choice"] == "automatic" and diagnostics["excitation_cutoff"] > 2
    assert diagnostics["cutoff_check"]["status"] == "passed" and diagnostics["cutoff_check"]["change"] <= 1e-6
    truncated = first.output_spectrum("line", frequencies=offsets)
    assert truncated.diagnostics["cutoff_choice"] == "explicit"
    # At N <= 2 the incoherent emission is almost absent.
    reference = np.asarray(spectra[1].signal_fluctuation_spectrum)
    difference = np.asarray(truncated.signal_fluctuation_spectrum) - reference
    assert np.max(np.abs(difference)) > 0.5 * np.max(np.abs(reference))
