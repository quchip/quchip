"""Conditional weak-probe response from a frozen dressed reference."""
import numpy as np
import pytest

from quchip import RWA, VNA, Capacitive, Chip, CrossKerr, DuffingTransmon, Exact, PortNetwork, Resonator
from quchip.backend import _response as algebra


def readout_chip(*, g=0.06, alpha=-0.25, levels=3, backend="qutip", T1=30000., T2=40000.,
                 approximation=RWA(), q_levels=None):
    q = DuffingTransmon(freq=5., anharmonicity=alpha, levels=levels if q_levels is None else q_levels,
                        label="q", T1=T1, T2=T2)
    r = Resonator(freq=6., levels=levels, label="r", internal_quality_factor=60000.)
    network = PortNetwork()
    network.port("readout", target=r, rate=0.01)
    return Chip([q, r], [Capacitive(q, r, g=g, label="qr")], port_network=network,
                approximation=approximation, backend=backend)


def full_response(chip, frequencies, when):
    """Independent full-space Lindblad resolvent with the frozen commutator source."""
    import qutip as qt

    engine = chip.resolve(frame="lab")
    H = sum((term.coefficient * np.asarray(term.operator.to_dense()) for term in engine.slh.H.static_terms),
            np.zeros((np.prod(engine.dims),) * 2, complex))
    channels = [np.asarray(c.coupling.to_dense()) for c in engine.slh.channels]
    generator = qt.liouvillian(qt.Qobj(H), [qt.Qobj(c) for c in channels]).full()
    psi = np.asarray(chip.backend.to_array(chip.state(when))).reshape(-1)
    rho = np.outer(psi, psi.conj())
    scattering = np.asarray(engine.slh.S)
    external_keys = {c.key for c in engine.slh.external_channels}
    external = [i for i, c in enumerate(engine.slh.channels) if c.key in external_keys]
    source = []
    for i in external:
        Kdag = sum(scattering[k, i] * c.conj().T for k, c in enumerate(channels))
        source.append(-(Kdag @ rho - rho @ Kdag).reshape(-1, order="F"))
    sources = np.stack(source, axis=1)
    result = []
    for f in frequencies:
        x = np.linalg.solve(-2j * np.pi * f * np.eye(len(generator)) - generator, sources)
        system = np.array([[np.trace(channels[i] @ x[:, j].reshape(H.shape, order="F"))
                            for j in range(len(external))] for i in external])
        result.append((scattering[np.ix_(external, external)] + system).conj())
    return np.asarray(result)


def test_uncoupled_spectator_decay_and_dephasing_do_not_broaden_readout():
    """A spectator cannot alter the readout even when its decay is fast."""
    chip = readout_chip(g=0., T1=40., T2=20.)
    f = np.array([5.99, 6., 6.01])
    np.testing.assert_allclose(VNA(chip).sweep(f, when={"q": 1}).matrix,
                               VNA(chip).sweep(f, when={"q": 0}).matrix, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("backend", ["qutip", pytest.param("dynamiqs", marks=pytest.mark.optional_backend)])
def test_exact_qnd_model_matches_analytic_conditional_lorentzian(backend):
    """A stationary QND reference gives the exact shifted cavity pole and internal linewidth.

    On dynamiqs, a derivative traced through the pull also matches the analytic
    derivative and a central difference of concrete sweeps.
    """
    if backend == "dynamiqs":
        pytest.importorskip("dynamiqs")
    q = DuffingTransmon(freq=5., anharmonicity=-.25, levels=3, label="q", T2=100.)
    r = Resonator(freq=6., levels=3, label="r", internal_quality_factor=60000.)
    network = PortNetwork()
    network.port("p", target=r, rate=.01)
    chi = -.003
    chip = Chip([q, r], [CrossKerr(q, r, chi=chi, label="qr")], port_network=network, approximation=Exact(),
                backend=backend)
    frequencies = np.array([5.99, 6. + chi, 6., 6.01])
    result = VNA(chip).sweep(frequencies, when={"q": 1})
    kappa = .01 + 2 * np.pi * 6 / 60000
    detuning = kappa / 2 + 2j * np.pi * (frequencies - 6. - chi)
    np.testing.assert_allclose(result.matrix[:, 0, 0], 1 - .01 / detuning, rtol=1e-10, atol=1e-11)
    vacuum = VNA(chip).sweep(frequencies).matrix[:, 0, 0]
    np.testing.assert_allclose(vacuum, 1 - .01 / (detuning + 2j * np.pi * chi), rtol=1e-10, atol=1e-11)
    assert result.diagnostics[0]["reference_escape_rate"] == pytest.approx(0., abs=1e-15)
    assert result.diagnostics[0]["reference_stationarity_residual"] == pytest.approx(0., abs=1e-15)
    if backend == "dynamiqs":
        import jax
        import jax.numpy as jnp

        def signal(pull):
            value = VNA(chip.with_params({"qr.chi": pull})).sweep(frequencies, when={"q": 1}).matrix[:, 0, 0]
            return jnp.stack((value.real, value.imag))

        derivative = jax.jacfwd(signal)(chi)
        derivative = derivative[0] + 1j * derivative[1]
        np.testing.assert_allclose(derivative, -.01 * 2j * np.pi / detuning**2, rtol=1e-8)
        step = 1e-7
        difference = (signal(chi + step) - signal(chi - step)) / (2 * step)
        # Truncation, of relative order (2π step / linewidth)², and round-off stay below 1e-6.
        np.testing.assert_allclose(derivative, difference[0] + 1j * difference[1], rtol=1e-6)


@pytest.mark.validation
def test_decay_correction_matches_analytic_recycling_and_scales_with_rate():
    """An independent QND coherence solution bounds the frozen-source correction on the cavity timescale."""
    kappa, chi = .01, -.003
    f = np.array([6. + chi, 6. + chi + .0005])
    errors = []
    for gamma in [1e-5, 2e-5]:
        q = DuffingTransmon(freq=5., anharmonicity=-.25, levels=3, label="q", T1=1 / gamma)
        r = Resonator(freq=6., levels=3, label="r")
        network = PortNetwork()
        network.port("p", target=r, rate=kappa)
        chip = Chip([q, r], [CrossKerr(q, r, chi=chi)], port_network=network)
        result = VNA(chip).sweep(f, when={"q": 1})
        de = kappa / 2 + 2j * np.pi * (f - 6. - chi)
        dg = kappa / 2 + 2j * np.pi * (f - 6.)
        expected = 1 - kappa / (de + gamma) * (1 + gamma / dg)
        np.testing.assert_allclose(result.matrix[:, 0, 0], expected, rtol=1e-10, atol=1e-11)
        assert result.diagnostics[0]["reference_escape_rate"] == pytest.approx(gamma, rel=1e-12)
        error = np.max(np.abs(expected - (1 - kappa / de)))
        assert error < 4 * gamma / kappa
        errors.append(error)
    assert errors[1] / errors[0] == pytest.approx(2., rel=.005)


@pytest.mark.optional_backend
@pytest.mark.validation
@pytest.mark.parametrize("iterative", [False, True])
def test_conditional_response_jit_gradient_matches_finite_difference(monkeypatch, iterative):
    """A traced dressed reference and loss response give the correct complex reflection derivative."""
    pytest.importorskip("dynamiqs")
    import jax
    import jax.numpy as jnp

    if iterative:
        monkeypatch.setattr(algebra, "_COHERENCE_DENSE_LIMIT", 0)

    frequencies = np.array([5.999, 6.002])

    def signal(parameters, backend="dynamiqs"):
        value = VNA(readout_chip(g=parameters[0], backend=backend)).sweep(
            frequencies + parameters[1], when={"q": 1}).matrix[:, 0, 0]
        return jnp.stack((value.real, value.imag))

    parameters = np.array([.06, 0.])
    derivative = jax.jit(jax.jacrev(signal))(parameters)
    # Central-difference truncation and roundoff at these steps, plus the 1e-11
    # solve tolerance, stay below this bound.
    for i, step in enumerate([1e-5, 1e-7]):
        delta = np.eye(2)[i] * step
        difference = (signal(parameters + delta, "qutip") - signal(parameters - delta, "qutip")) / (2 * step)
        np.testing.assert_allclose(derivative[..., i], difference, rtol=2e-6, atol=1e-7)
    compiled = jax.jit(signal)
    # Both backends solve the same blocks to a 1e-11 relative tolerance.
    for point in (parameters, np.array([.055, .0003])):
        np.testing.assert_allclose(compiled(point), signal(point, "qutip"), atol=1e-10)
        np.testing.assert_allclose(signal(point), signal(point, "qutip"), atol=1e-10)


@pytest.mark.optional_backend
@pytest.mark.parametrize("cascade", [False, True])
def test_compiled_response_rejects_reordered_levels(cascade):
    """A compiled diagonal model keeps its authored level order and rejects values that reorder it."""
    pytest.importorskip("dynamiqs")
    import jax
    from quchip.declarative import DeviceModel, Scalar, parameter

    class Diagonal(DeviceModel):
        freq: Scalar = parameter()

        def local_hamiltonian(self, op, p):
            return p.freq * op.n - 3. * (op.n @ op.n)

    q = Diagonal(freq=10., levels=3, label="q")
    r = Resonator(freq=6., levels=3, label="r")
    network = PortNetwork()
    first = network.port("q", target=q, rate=.01)
    last = network.port("r", target=r, rate=.008)
    if cascade:
        network.cascade(first, last)
        network.expose("feed", input=first, output=last)
    chip = Chip([q, r], port_network=network, backend="dynamiqs")

    def signal(frequency):
        result = VNA(chip.with_params({"q.freq": frequency})).sweep(6.002, when={"q": 0})
        assert result.diagnostics[0]["solver"] == "vacuum_response"
        return result.matrix

    compiled = jax.jit(signal)
    # Compiled and eager calls solve the same sector blocks, so only round-off differs.
    np.testing.assert_allclose(compiled(10.), signal(10.), atol=1e-12)
    for frequency in (5., -1.):
        with pytest.raises(ValueError, match="conserv"):
            signal(frequency)
        # The cached executable checks the traced level order during execution.
        with pytest.raises(jax.errors.JaxRuntimeError, match="out of index order"):
            compiled(frequency).block_until_ready()


def test_matrix_free_response_matches_direct_solve(monkeypatch):
    """Batched and iterative solves preserve both port columns and the residual at each probe."""
    chip = readout_chip()
    network = PortNetwork()
    network.port("a", target=chip["r"], rate=.01)
    network.port("b", target=chip["q"], rate=.003, phase=.3)
    chip = Chip(chip.devices, chip.couplings, port_network=network)
    # Leave one probe in the last batch and revisit a frequency from the first.
    monkeypatch.setattr(algebra, "_COHERENCE_BATCH_BYTES", 16 << 10)
    f = np.array([5.99, 6.002, 4.996, 6.001, 5.99])
    direct = VNA(chip).sweep(f, when={"q": 1})
    np.testing.assert_allclose(direct.matrix, full_response(chip, f, {"q": 1}), rtol=1e-9, atol=1e-10)
    monkeypatch.setattr(algebra, "_COHERENCE_DENSE_LIMIT", 0)
    iterative = VNA(chip).sweep(f, when={"q": 1})
    np.testing.assert_allclose(iterative.matrix, direct.matrix, rtol=1e-8, atol=1e-9)
    for result in (direct, iterative):
        assert len(result.diagnostics) == len(f) and all(d["residual"] < 1e-8 for d in result.diagnostics)
    assert iterative.diagnostics[0]["block_condition_number"] is None


@pytest.mark.optional_backend
@pytest.mark.parametrize("iterative", [False, True])
def test_conditional_response_rejects_nonfinite_source(monkeypatch, iterative):
    """Compiled direct and iterative solves cannot return a nonfinite response as converged."""
    pytest.importorskip("dynamiqs")
    import jax
    from dataclasses import replace

    from quchip.dynamics.conditional_response import build_conditional_response

    if iterative:
        monkeypatch.setattr(algebra, "_COHERENCE_DENSE_LIMIT", 0)
    chip = readout_chip(backend="dynamiqs")
    problem, _ = build_conditional_response(chip, np.array([6.002]), ("readout",), (1, 0))
    problem = replace(problem, sources=tuple(source * np.nan for source in problem.sources))
    with pytest.raises((ValueError, jax.errors.JaxRuntimeError), match="failed to converge"):
        chip.backend.coherence_response(problem).responses.block_until_ready()


def test_two_level_reference_keeps_stimulated_emission_without_an_upper_sector():
    """An excited two-level system emits into the probe even though its two-excitation sector is empty."""
    q = DuffingTransmon(freq=5., anharmonicity=-.25, levels=2, label="q")
    network = PortNetwork()
    network.port("p", target=q, rate=.01)
    chip = Chip([q], port_network=network)
    f = np.array([4.999, 5., 5.001])
    result = VNA(chip).sweep(f, when={"q": 1})
    expected = 1 + .01 / (.005 + 2j * np.pi * (f - 5.))
    np.testing.assert_allclose(result.matrix[:, 0, 0], expected, atol=1e-11)
    assert np.isfinite(result.diagnostics[0]["block_condition_number"])


def test_reduced_chip_uses_transformed_channels_in_conditional_response():
    """An eliminated bus carries its retained Hamiltonian and loss into the conditional sector solve."""
    from quchip import eliminate

    source = readout_chip()
    bus = Resonator(freq=7.5, levels=3, label="bus", internal_quality_factor=10000.)
    chip = Chip([*source.devices, bus], [*source.couplings, Capacitive(source["q"], bus, g=.04)],
                port_network=source.port_network)
    reduced = eliminate(chip, "bus", method="exact").chip
    f = np.array([5.99, 6.002])
    expected = full_response(reduced, f, {"q": 1})
    np.testing.assert_allclose(VNA(reduced).sweep(f, when={"q": 1}).matrix, expected, rtol=1e-9, atol=1e-10)
