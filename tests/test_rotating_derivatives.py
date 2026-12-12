"""First derivatives of deterministic solves in lab and rotating frames."""

import numpy as np
import pytest
from scipy.linalg import expm

from quchip import Chip, CollapseChannel, Exact, ExcitationCutoff, QuantumSequence, Resonator
from quchip.declarative import CouplingModel, DeviceModel, parameter

dq = pytest.importorskip("dynamiqs")
jax = pytest.importorskip("jax")
jnp = jax.numpy

from quchip.algebra.array import array_kernel  # noqa: E402
from quchip.backend.dynamiqs import DynamiqsBackend  # noqa: E402
from quchip.engine.assembly import resolve_system  # noqa: E402

pytestmark = pytest.mark.optional_backend


class _Doublet(DeviceModel):
    g: float = parameter(default=0.)

    def local_hamiltonian(self, op, p):
        return p.g * op.sigma_x


class _Damped(_Doublet):
    def dissipation(self, op, p):
        return (CollapseChannel(op.a, .2, "loss"),)


class _Detuned(_Doublet):
    def local_hamiltonian(self, op, p):
        return .7 * op.n + p.g * (op.a + op.adag)


class _Exchange(CouplingModel):
    def interaction(self, a, b, p):
        return .15 * (a.adag * b.a + a.a * b.adag)


@pytest.mark.unit
def test_expm_derivative_checks_the_superoperator_workspace_only_at_a_tie(monkeypatch):
    from quchip.backend._rotating import _memory_guard
    from quchip.utils import memory

    d = 4
    sources = (np.zeros((d, d)),)
    required = 16 * (24 * (2 * d**2)**2 + d**2)
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: required - 1)
    assert _memory_guard("mesolve", sources, False, True) == 1.
    with pytest.raises(Exception, match="Rotating-frame derivative of a matrix exponential"):
        _memory_guard("mesolve", sources, True, True)
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: required)
    assert _memory_guard("mesolve", sources, True, True) is None


def test_second_offset_of_a_tied_triplet_rotates_twice_as_fast():
    class Triplet(_Doublet):
        def local_hamiltonian(self, op, p):
            return p.g * (op.a @ op.a + op.adag @ op.adag)

    def entry(g):
        chip = Chip([Triplet(g=g, levels=3, label="q")], basis="eigen", frame={"q": .5}, approximation=Exact())
        kernel = array_kernel()
        value = 0.
        for band, rate, _ in chip.resolve()._rotating_variations:
            assert band.layout == "dia"
            op = kernel.to_array(kernel.from_canonical_operator(band))
            value += op[0, 2] * jnp.exp(.25j * rate)
        return value

    value, slope = jax.jvp(entry, (0.,), (1.,))
    np.testing.assert_allclose(value, 0., atol=1e-14)
    np.testing.assert_allclose(slope, -2j * np.pi * np.sqrt(2.), atol=2e-14, rtol=0)


@pytest.mark.validation
@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("frame", ["lab", {"q": 1.}])
def test_native_propagator_traces_its_default_ket(selected, frame):
    """The first column of exp(−i2πgt X) gives the same transition amplitude in a full or partial solve."""
    backend = DynamiqsBackend()
    columns = np.eye(2)[:, :1] if selected else None

    def amplitude(g):
        chip = Chip([_Doublet(g=g, levels=2, label="q")], basis="native", frame=frame,
                    backend=backend, approximation=Exact())
        prop = QuantumSequence(chip).propagator(
            [.125, .375], columns=columns, dissipation=False, options={"method": dq.method.Expm()},
        )
        return prop.matrix[1, 0].imag

    rate = 2 * np.pi * .25
    angle = rate * .125
    # A two-dimensional matrix exponential and its derivative agree with the closed form to roundoff.
    evaluate = jax.jit(jax.value_and_grad(amplitude))
    actual = evaluate(.125)
    np.testing.assert_allclose(actual, (-np.sin(angle), -rate * np.cos(angle)), atol=2e-14, rtol=0)
    np.testing.assert_allclose(evaluate(0.), (0., -rate), atol=2e-14, rtol=0)


@pytest.mark.validation
def test_native_ground_label_is_traceable_as_an_input_and_an_overlap_target():
    """The native excited coordinate has weight (1 − f/√(f²+4g²))/2 in the ground eigenstate."""
    backend = DynamiqsBackend()

    def weights(g):
        chip = Chip([_Detuned(g=g, levels=2, label="q")], basis="native", frame={"q": 1.},
                    backend=backend, approximation=Exact())
        seq = QuantumSequence(chip)
        options = {"method": dq.method.Expm()}
        ground = seq.simulate([0., .25], initial_state={"q": 0}, options=options)
        excited = backend.from_array(jnp.eye(2)[:, 1:])
        fixed = seq.simulate([0., .25], initial_state=excited, options=options)
        weight = abs(backend.to_array(ground.state_at(.25, frame="lab"))[1, 0])**2
        return jnp.stack([weight, fixed.overlap({"q": 0})[0]])

    gap = np.sqrt(.7**2 + 4 * .125**2)
    actual, slope = jax.jit(lambda g: jax.jvp(weights, (g,), (1.,)))(.125)
    # Only a two-level eigensystem, frame rotations and a constant exponential contribute roundoff.
    np.testing.assert_allclose(actual, .5 * (1 - .7 / gap), atol=2e-14, rtol=0)
    np.testing.assert_allclose(slope, 1.4 * .125 / gap**3, atol=2e-14, rtol=0)


@pytest.mark.validation
@pytest.mark.parametrize("density", [False, True])
def test_captured_state_uses_the_traced_native_basis(density):
    """A fixed native |1⟩ has the detuned Rabi response even when its energy coordinates vary."""
    backend = DynamiqsBackend()
    ket = jnp.eye(2)[:, 1:]
    initial = backend.from_array(ket @ ket.T if density else ket)

    def populations(g):
        chip = Chip([_Detuned(g=g, levels=2, label="q")], basis="native", frame={"q": 1.},
                    backend=backend, approximation=Exact())
        result = QuantumSequence(chip).simulate(
            [0., .25], initial_state=initial, options={"method": dq.method.Expm()},
        )
        lab = backend.to_array(result.state_at(.25, frame="lab"))
        return jnp.stack([lab[0, 0].real if density else abs(lab[0, 0])**2, result.overlap({"q": 0})[0]])

    f, g = .7, .125
    gap = np.sqrt(f**2 + 4 * g**2)
    angle = np.pi * .25 * gap
    weight = 4 * g**2 / gap**2
    expected = [weight * np.sin(angle)**2, .5 * (1 - f / gap)]
    slope = (8 * g * f**2 / gap**4 * np.sin(angle)**2
             + weight * np.sin(2 * angle) * np.pi * .25 * 4 * g / gap)
    value, derivative = jax.jit(lambda x: jax.jvp(populations, (x,), (1.,)))(g)
    # Matrix exponentials of order two and four agree with the two-level formulas to roundoff.
    for actual in (populations(g), value):
        np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=0)
    np.testing.assert_allclose(derivative, [slope, 2 * f * g / gap**3], atol=2e-14, rtol=0)


@pytest.mark.parametrize("density", [False, True])
def test_cutoff_requires_proven_support_in_the_native_energy_basis(density):
    """A cutoff rejects a captured |1⟩ with known excess weight or unknown energy support."""
    backend = DynamiqsBackend()
    ket = jnp.eye(3)[:, 1:2]
    initial = backend.from_array(ket @ ket.T if density else ket)

    def build(g):
        chip = Chip([_Detuned(g=g, levels=3, label="q")], basis="native", frame="lab",
                    backend=backend, approximation=Exact(), space=ExcitationCutoff(max_total=1))
        QuantumSequence(chip).build_problem([0., .25], initial_state=initial)

    with pytest.raises(ValueError, match="outside the excitation cutoff"):
        build(.125)
    with pytest.raises(ValueError, match="cannot prove that it lies inside the excitation cutoff N <= 1"):
        jax.jit(build)(.125)


@pytest.mark.validation
@pytest.mark.parametrize("basis", ["eigen", "native"])
def test_expm_lab_population_in_a_mixed_batch_of_tied_and_split_levels(basis):
    """The lab evolution is a rotation about X, independent of the chosen frame."""
    backend = DynamiqsBackend()
    ket = jnp.array([[np.sqrt(.75)], [.5j]])

    def probability(g, reference):
        chip = Chip([_Doublet(g=g, levels=2, label="q")], basis=basis, frame={"q": reference},
                    backend=backend, approximation=Exact())
        v = resolve_system(chip, array_kernel()).bases["q"].vectors
        initial = backend.from_array(v.conj().T @ ket)
        result = QuantumSequence(chip).simulate([0., .25], initial_state=initial, options={"method": dq.method.Expm()})
        lab = v @ backend.to_array(result.state_at(.25, frame="lab"))
        return abs(lab[1, 0]) ** 2

    def slopes(g, reference):
        value, derivative = jax.jvp(probability, (g, reference), (1., 0.))
        return value, derivative, jax.grad(probability)(g, reference)

    gs = np.array([0., .25, -.12, 0.])
    p, fwd, rev = jax.jit(jax.vmap(slopes))(gs, np.array([1., 1., -1., 0.]))
    angle = np.pi / 6 - gs * np.pi / 2
    np.testing.assert_allclose(p, np.sin(angle)**2, atol=2e-14, rtol=0)
    for actual in (fwd, rev):
        np.testing.assert_allclose(actual, -np.pi * np.sin(2 * angle) / 2, atol=2e-13, rtol=0)


@pytest.mark.validation
def test_damped_population_includes_the_initial_frame_phase_without_saving_states():
    """The initial coherence decays at half the population decay rate and drives the population response."""
    backend = DynamiqsBackend()
    times = np.array([.17, .28, .42])

    def population(g):
        chip = Chip([_Damped(g=g, levels=2, label="q")], basis="native", frame={"q": 1.},
                    backend=backend, approximation=Exact())
        result = QuantumSequence(chip).simulate(
            times, initial_state=backend.from_array(jnp.array([[np.sqrt(.75)], [.5j]])),
            e_ops={"q": backend.from_array(jnp.diag(jnp.array([0., 1.])))}, states="none",
            options={"method": dq.method.Expm()},
        )
        return jnp.asarray(result.expect("q")).real

    dt = times - times[0]
    drive = -2 * np.pi * np.sqrt(.75) * np.cos(2 * np.pi * times[0])
    expected = drive * (np.exp(-.1 * dt) - np.exp(-.2 * dt)) / .1
    p, tangent = jax.jit(lambda g: jax.jvp(population, (g,), (1.,)))(0.)
    np.testing.assert_allclose(p, .25 * np.exp(-.2 * dt), atol=2e-14, rtol=0)
    for actual in (tangent, jax.jit(jax.jacrev(population))(0.)):
        np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=0)


@pytest.mark.validation
def test_adaptive_response_of_a_stationary_ket_resolves_a_fast_neighbour():
    """The slope from |00⟩ enters |10⟩ and couples to |01⟩. The unperturbed state has zero velocity."""
    backend = DynamiqsBackend()

    def amplitudes(g, mode):
        q = _Doublet(g=g, levels=2, label="q")
        r = Resonator(freq=4., levels=2, label="r")
        chip = Chip([q, r], [_Exchange(q, r, label="qr")], basis="native", frame={"q": .01, "r": .01},
                    backend=backend, approximation=Exact())
        initial = backend.from_array(jnp.eye(4, dtype=complex)[:, :1], dims=[[2, 2], [1, 1]])
        result = QuantumSequence(chip).simulate(
            [0., 5.], initial_state=initial,
            options={"method": dq.method.Tsit5(atol=1e-12, rtol=1e-10), "gradient": mode},
        )
        return backend.to_array(result.state_at(5., frame="lab"))[:, 0].imag

    # The last coordinate supplies the constant source from |00⟩ in the lab.
    h = np.array([[4., .15, 0.], [.15, 0., 1.], [0., 0., 0.]])
    expected = np.r_[0., expm(-10j * np.pi * h)[:2, 2].imag, 0.]
    fwd = jax.jit(jax.jacfwd(lambda g: amplitudes(g, dq.gradient.Forward())))(0.)
    rev = jax.jit(jax.jacrev(lambda g: amplitudes(g, None)))(0.)
    for actual in (fwd, rev):
        np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=0)
