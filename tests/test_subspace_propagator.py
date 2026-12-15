"""A sequence returns its propagator on the dressed states of a product of levels, with leakage."""


import numpy as np
import pytest
from scipy.integrate import solve_ivp

from quchip import RWA, Capacitive, ChargeDrive, Chip, DuffingTransmon, Exact, Gaussian, QuantumSequence
from quchip.results.propagator import SubspacePropagator

# A lab-frame solve accumulates 2π·500 rad over 100 ns, so its phase error needs rtol = 1e-12.
TIGHT = {"atol": 1e-13, "rtol": 1e-12}


def tight(backend):
    """Solver tolerances far below the checked differences."""
    if backend == "dynamiqs":
        dq = pytest.importorskip("dynamiqs")
        return {"method": dq.method.Tsit5(rtol=1e-12, atol=1e-13)}
    return TIGHT


def driven_transmon(levels=2, frame="rotating", **kwargs):
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=levels, label="q", **kwargs)
    chip = Chip([q], approximation=RWA(), frame=frame)
    chip.wire(ChargeDrive(q, label="xy"))
    return chip


@pytest.mark.unit
def test_average_fidelity_counts_leakage():
    """F = (Tr M†M + |Tr V†M|²) / (d(d + 1)): 1 for the target, 1/3 for an orthogonal gate, lower with leakage."""
    def record(matrix):
        return SubspacePropagator(matrix=np.asarray(matrix, dtype=complex), labels=(), devices=(), leakage=None,
                                frame="dressed", frequencies={}, ground_energy=0.0, times=(0.0, 1.0),
                                omitted_channels=(), batch=None)

    np.testing.assert_allclose(record(np.eye(2)).fidelity(np.eye(2)), 1.0, rtol=0, atol=1e-15)
    np.testing.assert_allclose(record([[0, 1], [1, 0]]).fidelity(np.eye(2)), 1 / 3, rtol=0, atol=1e-15)
    kept = np.sqrt(0.9)
    leaky = record(np.diag([1.0, kept]))
    np.testing.assert_allclose(leaky.fidelity(np.eye(2)), (1.9 + (1 + kept) ** 2) / 6, rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="shape"):
        leaky.fidelity(np.eye(3))
    # With a level-2 label, a qubit-size target scores the computational block, so leakage to 2 counts as error.
    rng = np.random.default_rng(3)
    unitary = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
    qutrit = SubspacePropagator(matrix=unitary, labels=((0,), (1,), (2,)), devices=("q",), leakage=None,
                                frame="dressed", frequencies={}, ground_energy=0.0, times=(0.0, 1.0),
                                omitted_channels=(), batch=None)
    block = unitary[:2, :2]
    expected = (np.trace(block.conj().T @ block).real + abs(np.trace(block)) ** 2) / 6
    np.testing.assert_allclose(qutrit.fidelity(np.eye(2)), expected, rtol=0, atol=1e-15)
    np.testing.assert_allclose(qutrit.fidelity(np.eye(3)), (3 + abs(np.trace(unitary)) ** 2) / 12, rtol=0, atol=1e-15)
    np.testing.assert_allclose(qutrit.infidelity(np.eye(2)), 1 - qutrit.fidelity(np.eye(2)), rtol=0, atol=0)


def test_leakage_is_the_population_of_the_other_dressed_levels():
    """A fast pulse leaks to level 2; the leakage of each input equals its lab-frame overlap with |2̃⟩."""
    chip = driven_transmon(levels=3)
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=Gaussian(duration=4.0, sigmas=2.0, amplitude=0.25), freq=chip.freq("q"))
    record = sequence.subspace_propagator("q", tlist=np.array([0.0, 4.0]))
    leaked = chip.backend.to_array(chip.state({"q": 2})).reshape(-1)
    overlaps = [abs(np.vdot(leaked, np.asarray(chip.backend.to_array(result.state(frame="lab"))).reshape(-1))) ** 2
                for result in record.batch]
    assert min(overlaps) > 1e-3
    np.testing.assert_allclose(record.leakage, overlaps, rtol=0, atol=1e-10)


def lab_hamiltonian(f, alpha, g, levels):
    """H/h of two Duffing transmons with the full charge coupling g Q₀Q₁, Q = i(a† − a), in GHz."""
    a = np.diag(np.sqrt(np.arange(1, levels)), 1)
    n = np.diag(np.arange(levels))
    eye = np.eye(levels)
    charge = 1j * (a.T - a)
    local = [fi * n + ai / 2 * n @ (n - eye) for fi, ai in zip(f, alpha)]
    h0 = np.kron(local[0], eye) + np.kron(eye, local[1]) + g * np.kron(charge, charge)
    return h0, np.kron(charge, eye)


@pytest.mark.validation
@pytest.mark.optional_backend
def test_driven_gate_matches_an_independent_lab_frame_propagator():
    """A π/2 pulse on q0 that starts at 3.7 ns, under Exact(), against a SciPy lab-frame propagator of the
    same Hamiltonian, projected on its own dressed eigenvectors, entry by entry."""
    f, alpha, g, levels = (5.0, 5.4), (-0.25, -0.25), 0.01, 3
    q0 = DuffingTransmon(freq=f[0], anharmonicity=alpha[0], levels=levels, label="q0")
    q1 = DuffingTransmon(freq=f[1], anharmonicity=alpha[1], levels=levels, label="q1")
    backend = "dynamiqs"
    chip = Chip([q0, q1], [Capacitive(q0, q1, g=g)], approximation=Exact(), frame="rotating", backend=backend)
    chip.wire(ChargeDrive(q0, label="xy"))
    start, duration, phase = 3.7, 10.0, 0.4
    envelope = Gaussian(duration=duration, sigmas=3.0)
    amplitude = float(chip.rotation_amplitude(q0, "xy", envelope, np.pi / 2))
    carrier = chip.freq(q0)
    sequence = QuantumSequence(chip)
    sequence.delay(q0, start)
    sequence.schedule("xy", envelope=envelope.with_params({"amplitude": amplitude}), freq=carrier, phase=phase)
    record = sequence.subspace_propagator([q0, q1], tlist=np.array([start, start + duration]),
                                          options=tight(backend))

    h0, charge = lab_hamiltonian(f, alpha, g, levels)
    energies, vectors = np.linalg.eigh(h0)
    labels = [(i, j) for i in range(levels) for j in range(levels)]
    dressed = {}
    for column in range(len(energies)):
        row = int(np.argmax(np.abs(vectors[:, column])))
        dressed[labels[row]] = (energies[column], vectors[:, column] * np.exp(-1j * np.angle(vectors[row, column])))

    def field(t):
        sigma = duration / 6.0
        shape = amplitude * np.exp(-((t - start - duration / 2) ** 2) / (2 * sigma**2))
        return np.real(shape * np.exp(1j * phase) * np.exp(-2j * np.pi * carrier * t))

    def rhs(t, psi):
        return (-2j * np.pi * ((h0 + field(t) * charge) @ psi.reshape(levels**2, -1))).ravel()

    ground = dressed[(0, 0)][0]
    frequencies = {0: dressed[(1, 0)][0] - ground, 1: dressed[(0, 1)][0] - ground}
    selected = [(0, 0), (0, 1), (1, 0), (1, 1)]
    frame_energy = {k: ground + frequencies[0] * k[0] + frequencies[1] * k[1] for k in selected}
    expected = np.zeros((4, 4), dtype=complex)
    initial_states = np.stack([dressed[initial][1] for initial in selected], axis=1).astype(complex)
    finals = solve_ivp(rhs, (start, start + duration), initial_states.ravel(), method="DOP853",
                       rtol=1e-12, atol=1e-13).y[:, -1].reshape(levels**2, len(selected))
    for j, initial in enumerate(selected):
        final = finals[:, j]
        for i, label in enumerate(selected):
            expected[i, j] = (np.exp(2j * np.pi * (start + duration) * frame_energy[label])
                              * np.vdot(dressed[label][1], final) * np.exp(-2j * np.pi * start * frame_energy[initial]))
    assert abs(expected[2, 0]) > 0.6
    np.testing.assert_allclose([record.frequencies["q0"], record.frequencies["q1"]],
                               [frequencies[0], frequencies[1]], rtol=0, atol=1e-11)
    np.testing.assert_allclose(record.matrix, expected, rtol=0, atol=1e-9)


@pytest.mark.validation
@pytest.mark.optional_backend
@pytest.mark.parametrize("name, value", [("amplitude", 0.1), ("sigmas", 3.0)])
def test_propagator_entry_gradient_matches_finite_differences(name, value):
    """On dynamiqs, the derivative of a gate entry with respect to an envelope parameter matches central differences."""
    import jax

    chip = driven_transmon(levels=3)
    chip = Chip(chip.devices, approximation=RWA(), frame="rotating", backend="dynamiqs",
                control_equipment=chip.control_equipment)
    options = tight("dynamiqs")

    def entry(x):
        sequence = QuantumSequence(chip)
        envelope = Gaussian(**{"duration": 6.0, "sigmas": 3.0, "amplitude": 0.1, name: x})
        sequence.schedule("xy", envelope=envelope, freq=5.0)
        record = sequence.subspace_propagator("q", tlist=np.array([0.0, 6.0]), options=options)
        return record.matrix[1, 0].real

    step = 1e-5
    derivative = jax.grad(entry)(value)
    finite = (entry(value + step) - entry(value - step)) / (2 * step)
    np.testing.assert_allclose(derivative, finite, rtol=1e-6, atol=1e-9)
