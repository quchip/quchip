"""A sequence returns its channel with collapse channels on the dressed states of a product of levels."""

import warnings

import numpy as np
import pytest

from quchip import RWA, ChargeDrive, Chip, DuffingTransmon, Gaussian, QuantumSequence
from quchip.results.channel import SubspaceChannel
from quchip.results.propagator import SubspacePropagator
from quchip.utils.warning_categories import QuchipWarning

TIGHT = {"atol": 1e-12, "rtol": 1e-10}
T1, T2 = 20e3, 15e3
GAMMA_1 = 1 / T1
GAMMA_PHI = 1 / T2 - 1 / (2 * T1)  # the 0-1 coherence decays at γ₁/2 + γ_φ
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1.0, -1.0]).astype(complex)
# On the charge drive, a real pulse turns about −Y: a π/2 pulse aims at exp(−iπY/4) (see test_subspace_propagator).
SY = (np.eye(2) - 1j * Y) / np.sqrt(2)


def transmon(levels=3, t1=None, t2=None, backend=None):
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=levels, label="q", T1=t1, T2=t2)
    chip = Chip([q], approximation=RWA(), frame="rotating", backend=backend)
    chip.wire(ChargeDrive(q, label="xy"))
    return chip


def half_pi(chip, duration=20.0, amplitude=None):
    envelope = Gaussian(duration=duration, sigmas=3.0)
    if amplitude is None:
        amplitude = float(chip.rotation_amplitude("q", "xy", envelope, np.pi / 2))
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=envelope.with_params({"amplitude": amplitude}), freq=5.0)
    return sequence


def record(superoperator, labels=((0,), (1,)), devices=("q",)):
    superoperator = np.asarray(superoperator, dtype=complex)
    return SubspaceChannel(superoperator=superoperator, labels=labels, devices=devices, leakage=None, frame="dressed",
                         frequencies={}, times=(0.0, 1.0), channels=(), batch=None)


def conjugation(unitary):
    return np.kron(np.conj(unitary), unitary)


@pytest.mark.unit
def test_frame_tilt_counts_in_quchips_frame_but_not_in_the_spectral_score():
    """Rz(a)·U·Rz(a) on a π/2 gate: 1 − F_avg = 1 − (d + |Tr U†V|²)/(d(d + 1)), while the spectrum hardly moves."""
    angle = 8.66e-3
    rz = np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)])
    gate = rz @ SY @ rz
    channel = record(conjugation(gate))
    expected = 1 - (2 + abs(np.trace(SY.conj().T @ gate)) ** 2) / 6
    assert expected > 2e-5
    np.testing.assert_allclose(channel.infidelity(SY), expected, rtol=0, atol=1e-15)
    # The frame tilt leaves the eigenvalues unchanged to first order in the angle.
    assert channel.eigenvalue_infidelity(SY) < 1e-3 * expected
    np.testing.assert_allclose(channel.average_leakage(), 0.0, rtol=0, atol=1e-15)


@pytest.mark.unit
def test_leaky_closed_channel_matches_the_propagator_fidelity():
    """Without collapse channels, the channel infidelity equals 1 − SubspacePropagator.fidelity()."""
    rng = np.random.default_rng(5)
    matrix = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0] @ np.diag([1.0, np.sqrt(0.9)])
    propagator = SubspacePropagator(matrix=matrix, labels=(), devices=(), leakage=None, frame="dressed", frequencies={},
                                  ground_energy=0.0, times=(0.0, 1.0), omitted_channels=(), batch=None)
    channel = record(conjugation(matrix))
    np.testing.assert_allclose(channel.infidelity(SY), 1 - propagator.fidelity(SY), rtol=0, atol=1e-15)
    np.testing.assert_allclose(channel.average_leakage(), 0.05, rtol=0, atol=1e-15)
    np.testing.assert_allclose(channel.fidelity(SY), propagator.fidelity(SY), rtol=0, atol=1e-15)
    np.testing.assert_allclose(propagator.infidelity(SY), channel.infidelity(SY), rtol=0, atol=1e-15)
    # The realized block can leak. The operation it is compared with must be unitary.
    wrapped = 255 * np.eye(2, dtype=np.uint8)  # Its Gram matrix wraps to the identity in uint8.
    for score in (propagator.fidelity, channel.fidelity, channel.error, channel.eigenvalue_infidelity):
        for invalid in (matrix, 2 * np.eye(2), np.diag([1, np.nan]), wrapped, 1.0):
            with pytest.raises(ValueError, match="unitary|shape"):
                score(invalid)
    np.testing.assert_allclose(channel.fidelity(SY.astype(np.complex64)), channel.fidelity(SY),
                               rtol=0, atol=np.finfo(np.float32).eps)
    from qutip import Qobj

    np.testing.assert_allclose(propagator.fidelity(Qobj(SY)), channel.fidelity(SY), rtol=0, atol=1e-15)
    np.testing.assert_allclose(channel.error(Qobj(SY)).superoperator, channel.error(SY).superoperator)
    assert record(1e-20 * np.eye(4)).fidelity(np.eye(2)) == pytest.approx(1e-20, rel=1e-14, abs=0)


@pytest.mark.unit
def test_pauli_rates_of_a_pauli_channel_with_loss():
    """A Pauli channel times a loss factor gives back its rates, which sum to f(I…I) = 1 − L, and its twirl."""
    rates = {"I": 0.9, "X": 0.05, "Y": 0.03, "Z": 0.02}
    kept = 0.99
    paulis = {"I": np.eye(2), "X": X, "Y": Y, "Z": Z}
    superoperator = kept * sum(rate * conjugation(paulis[name]) for name, rate in rates.items())
    channel = record(superoperator)
    found = channel.error(np.eye(2)).pauli_rates()
    np.testing.assert_allclose([found[name] for name in rates], [kept * rate for rate in rates.values()],
                               rtol=0, atol=1e-15)
    np.testing.assert_allclose(sum(found.values()), channel.pauli_fidelities()["I"], rtol=0, atol=1e-15)
    np.testing.assert_allclose(channel.average_leakage(), 1 - kept, rtol=0, atol=1e-15)
    np.testing.assert_allclose(channel.twirl().superoperator, superoperator, rtol=0, atol=1e-15)
    # The error map after the gate gives Λ back when composed with the gate.
    gate = record(superoperator @ conjugation(SY))
    np.testing.assert_allclose(gate.error(SY).superoperator, superoperator, rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="level above 1"):
        channel.seepage()
    with pytest.raises(ValueError, match="shape"):
        channel.infidelity(np.eye(3))


def test_idle_transmon_gives_the_exact_relaxation_channel_at_a_late_start():
    """An idle transmon from t₀ = 3.713 ns over D: the exact amplitude-damping and dephasing channel in each frame.

    ρ₁₁ → e^(−γ₁D) ρ₁₁ and ρ₀₁ → e^(−(γ₁/2 + γ_φ)D) ρ₀₁, times e^(2πifD) in the lab frame. The twirled rates
    are p_X = p_Y = (1 − e^(−γ₁D))/4 and p_Z = (1 + e^(−γ₁D) − 2e^(−(γ₁/2 + γ_φ)D))/4. Level 2 decays to
    level 1 at 2γ₁ and nothing reaches it, so it seeps 1 − e^(−2γ₁D) and the average leakage vanishes.
    """
    start, duration = 3.713, 200.037  # endpoint phases that are not real
    times = np.array([start, start + duration])
    chip = transmon(t1=T1, t2=T2)
    decay, coherence = np.exp(-GAMMA_1 * duration), np.exp(-(GAMMA_1 / 2 + GAMMA_PHI) * duration)
    channels = {}
    for frame, phase in (("dressed", 1.0), ("lab", np.exp(2j * np.pi * chip.freq("q") * duration))):
        levels = (0, 1, 2) if frame == "dressed" else (0, 1)
        channel = QuantumSequence(chip).subspace_channel("q", levels=levels, frame=frame, tlist=times, options=TIGHT,
                                                         max_workers=1)
        expected = np.zeros((4, 4), dtype=complex)
        expected[0, 0], expected[0, 3], expected[3, 3] = 1.0, 1 - decay, decay
        expected[2, 2], expected[1, 1] = coherence * phase, coherence * np.conj(phase)
        block = channel.superoperator if frame == "lab" else channel.superoperator[np.ix_([0, 1, 3, 4], [0, 1, 3, 4])]
        np.testing.assert_allclose(block, expected, rtol=0, atol=1e-9)
        channels[frame] = channel
    dressed = channels["dressed"]
    rates = dressed.error(np.eye(2)).pauli_rates()
    np.testing.assert_allclose([rates["X"], rates["Y"], rates["Z"]],
                               [(1 - decay) / 4, (1 - decay) / 4, (1 + decay - 2 * coherence) / 4], rtol=0, atol=1e-9)
    np.testing.assert_allclose(dressed.seepage(), 1 - np.exp(-2 * GAMMA_1 * duration), rtol=0, atol=1e-9)
    np.testing.assert_allclose(dressed.average_leakage(), 0.0, rtol=0, atol=1e-9)


@pytest.mark.validation
@pytest.mark.optional_backend
def test_dynamiqs_channel_and_its_gradient():
    """dynamiqs gives the QuTiP channel, and d(1 − F_avg)/d(amplitude) matches central differences."""
    import jax

    dq = pytest.importorskip("dynamiqs")
    options = {"method": dq.method.Tsit5(rtol=1e-10, atol=1e-12)}
    times = np.array([0.0, 20.0])
    reference = half_pi(transmon(t1=T1, t2=T2)).subspace_channel("q", tlist=times, options=TIGHT)
    chip = transmon(t1=T1, t2=T2, backend="dynamiqs")
    amplitude = float(chip.rotation_amplitude("q", "xy", Gaussian(duration=20.0, sigmas=3.0), np.pi / 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", QuchipWarning)
        channel = half_pi(chip, amplitude=amplitude).subspace_channel("q", tlist=times, options=options)
    np.testing.assert_allclose(channel.superoperator, reference.superoperator, rtol=0, atol=1e-8)

    def infidelity(value):
        return half_pi(chip, amplitude=value).subspace_channel("q", tlist=times, options=options).infidelity(SY)

    step = 1e-5 * amplitude
    derivative = jax.grad(infidelity)(amplitude)
    finite = (infidelity(amplitude + step) - infidelity(amplitude - step)) / (2 * step)
    assert abs(finite) > 1e-3
    np.testing.assert_allclose(derivative, finite, rtol=1e-5, atol=0)
