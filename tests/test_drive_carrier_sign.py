"""RWA keeps the co-rotating sideband for either carrier sign; ChargePhaseDrive drives at a positive carrier."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quchip import RWA, ChargeDrive, Chip, DuffingTransmon, Exact, Gaussian, QuantumSequence, Qubit, Square
from quchip.engine.approximations import resolve_drive_program
from quchip.declarative.signals import Carrier, Constant, ImagPart, Multiply, RealPart, evaluate_signal_program
from tests.extension_guide import ChargePhaseDrive

TIMES = np.array([0.0, 0.03, 0.11, 0.4])


def _kept(freq, xp=np, part=RealPart):
    """Return the RWA signal of Re(c e^{-2πi f t}), or Im, on a raising band in a 5 GHz frame."""
    program = part(Multiply((Constant(0.3 + 0.1j), Carrier(freq=2 * np.pi * freq, sign=-1))))
    resolved = resolve_drive_program(RWA(), program, weight=1, frame_frequency=5.0, has_carrier=True)
    return evaluate_signal_program(resolved, xp.asarray(TIMES), xp=xp)


@pytest.mark.unit
@pytest.mark.parametrize("freq, expected", [
    (5.0, np.full(TIMES.shape, (0.3 - 0.1j) / 2)),
    (-5.0, np.full(TIMES.shape, (0.3 + 0.1j) / 2)),
    (0.0, 0.3 * np.exp(-2j * np.pi * 5.0 * TIMES)),
])
def test_rwa_keeps_the_co_rotating_band_for_a_concrete_or_traced_carrier(freq, expected):
    """cos(-ωt + φ) = cos(ωt - φ): a negative carrier drives with the conjugate phase. A zero carrier keeps Re c."""
    np.testing.assert_allclose(_kept(freq), expected, atol=1e-15)
    np.testing.assert_allclose(jax.jit(lambda f: _kept(f, jnp))(freq), expected, atol=1e-15)


@pytest.mark.unit
@pytest.mark.parametrize("sign", [-1, 1])
def test_jax_carrier_has_the_bits_and_derivative_of_the_complex_exponential(sign):
    """A JAX carrier equals jnp.exp(i·sign·f·t) and its derivative bit for bit, eagerly and under jit."""
    rng = np.random.default_rng(7)
    times = np.concatenate([[0.0, -0.0, 5e-324, -5e-324, np.pi, 1e16, 1e300, -np.inf], rng.uniform(-1e4, 1e4, 2000),
                            10.0 ** rng.uniform(-320.0, 308.0, 2000) * rng.choice([-1.0, 1.0], 2000)])
    clipped = np.clip(times[:-1], -1e3, 1e3)

    def carrier(freq, t):
        return Carrier(freq=freq, sign=sign).evaluate(t, xp=jnp)

    def exact(freq, t):
        return jnp.exp(1j * sign * freq * jnp.asarray(t, dtype=float))

    for compiled in (lambda function: function, jax.jit):
        new, old = compiled(carrier), compiled(exact)
        for t in (times, *times[:300]):
            np.testing.assert_array_equal(np.atleast_1d(new(1.0, t)).view(np.uint64),
                                          np.atleast_1d(old(1.0, t)).view(np.uint64))
        new, old = (compiled(jax.grad(lambda f, p=p: jnp.sum(jnp.real((0.3 + 0.7j) * p(f, clipped)))))
                    for p in (carrier, exact))
        assert all(new(freq) == old(freq) for freq in (0.0, 0.37, -12.5))


@pytest.mark.unit
def test_rwa_keeps_the_imaginary_part_of_a_zero_carrier():
    expected = 0.1 * np.exp(-2j * np.pi * 5.0 * TIMES)
    np.testing.assert_allclose(_kept(0.0, part=ImagPart), expected, atol=1e-15)
    np.testing.assert_allclose(jax.jit(lambda f: _kept(f, jnp, ImagPart))(0.0), expected, atol=1e-15)


@pytest.mark.unit
@pytest.mark.parametrize("freq, partners", [(5.0, [10.0, 10.0]), (-5.0, [10.0, 10.0]), (0.0, [])])
def test_rwa_records_the_dropped_partner_at_the_carrier_plus_the_transition(freq, partners):
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    chip = Chip([q], frame="rotating", approximation=RWA())
    chip.wire(ChargeDrive(q, label="xy"))
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=Gaussian(duration=20.0, amplitude=0.02), freq=freq)
    dropped = [float(term.frame_frequency) for term in sequence.resolve().dropped_terms if "partner" in term.operator]
    assert dropped == pytest.approx(partners)


def _final_population(drive_class, freq, amplitude, approximation):
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    chip = Chip([q], frame="rotating", approximation=approximation)
    chip.wire(drive_class(q, label="xy"))
    sequence = QuantumSequence(chip)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sequence.schedule("xy", envelope=Gaussian(duration=20.0, amplitude=amplitude), freq=freq)
        result = sequence.simulate(tlist=[0.0, 20.0], states="final")
    return float(np.real(result.population("q", 1)[-1]))


@pytest.mark.parametrize("approximation", [RWA(), Exact()], ids=["rwa", "exact"])
def test_charge_phase_drive_takes_half_the_charge_drive_pi_amplitude_at_a_positive_carrier(approximation):
    """The I/Q drive is i(s a† - s* a): the resonant sideband at twice ChargeDrive's rate, and nothing at -f."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    chip = Chip([q], frame="rotating")
    chip.wire(ChargeDrive(q, label="xy"))
    pi = float(chip.rotation_amplitude(q, "xy", Gaussian(duration=20.0)))
    reference = _final_population(ChargeDrive, 5.0, pi, approximation)
    assert reference > 0.98
    assert _final_population(ChargePhaseDrive, "auto", pi / 2, approximation) == pytest.approx(reference, abs=1e-5)
    assert _final_population(ChargePhaseDrive, -5.0, pi / 2, approximation) < 1e-6
    if isinstance(approximation, RWA):
        assert _final_population(ChargeDrive, -5.0, pi, approximation) == pytest.approx(reference, abs=1e-6)


def test_negative_carrier_rabi_oscillation_matches_the_analytic_two_level_curve():
    """On a two-level qubit at -f under RWA, H = (A/2) Q gives P1 = sin^2(π A t)."""
    q = Qubit(freq=5.0, label="q")
    chip = Chip([q], frame="rotating", approximation=RWA())
    chip.wire(ChargeDrive(q, label="xy"))
    amplitude, times = 0.01, np.linspace(0.0, 60.0, 13)
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=Square(duration=60.0, amplitude=amplitude), freq=-5.0, phase=0.7)
    result = sequence.simulate(tlist=times, options={"atol": 1e-12, "rtol": 1e-10})
    np.testing.assert_allclose(np.real(result.population("q", 1)), np.sin(np.pi * amplitude * times) ** 2, atol=1e-8)


@pytest.mark.parametrize("frame, freq, detuning, start", [("lab", 0.0, 0.0, 0.0), ("rotating", -0.01, 0.01, 7.0)])
def test_zero_carrier_rabi_oscillation_matches_the_analytic_dc_curve(frame, freq, detuning, start):
    """At a zero carrier, RWA keeps H = f_q |1><1| + C Y with C = A cos p, so P1 = 4C^2/Ω^2 sin^2(π Ω t)."""
    q = Qubit(freq=0.05, label="q")
    chip = Chip([q], frame=frame, approximation=RWA())
    chip.wire(ChargeDrive(q, label="xy"))
    amplitude, phase = 0.01, np.pi / 3
    times = start + np.linspace(0.0, 30.0, 31)
    sequence = QuantumSequence(chip)
    # freq + detuning = 0 is a zero carrier too; the detuning adds the phase 2π δ t0 at a delayed start.
    sequence.schedule("xy", envelope=Square(duration=30.0, amplitude=amplitude), freq=freq, detuning=detuning,
                      phase=phase, start_time=start)
    result = sequence.simulate(tlist=times, options={"atol": 1e-12, "rtol": 1e-10})
    coupling = amplitude * np.cos(phase + 2 * np.pi * detuning * start)
    rabi = np.sqrt(0.05**2 + 4 * coupling**2)
    expected = 4 * coupling**2 / rabi**2 * np.sin(np.pi * rabi * (times - start)) ** 2
    np.testing.assert_allclose(np.real(result.population("q", 1)), expected, atol=1e-8)


@pytest.mark.optional_backend
def test_traced_rwa_keeps_both_bands_only_at_exact_carrier_cancellation():
    """A detuned pulse keeps both DC partners at cancellation and one partner at each adjacent frequency."""
    pytest.importorskip("dynamiqs")
    q = Qubit(freq=0.05, label="q")
    chip = Chip([q], frame="lab", approximation=RWA(), backend="dynamiqs")
    line = ChargeDrive(q, label="xy")
    chip.wire(line)

    def sequence(amplitude, f, d, start):
        seq = QuantumSequence(chip)
        seq.schedule("xy", envelope=Square(duration=1.0, amplitude=amplitude), freq=f, detuning=d,
                     start_time=start, phase=0.61)
        return seq

    def entry(amplitude, f, d, start=0.25):
        seq = sequence(amplitude, f, d, start)
        return seq.hamiltonian().matrix(t=0.5, backend=chip.backend)[1, 0]

    def response(f, d):
        return jax.jvp(lambda a: entry(a, f, d), (0.125,), (1.0,))

    freq = np.nextafter(-0.016, [-np.inf, -0.016, np.inf])
    detuning = np.full_like(freq, 0.016)
    theta = 0.61 - 2 * np.pi * (0.5 * freq + 0.25 * detuning)
    # In GHz, H10 / A = i exp(±iθ)/2 off DC. At DC both halves contribute.
    slope = 0.5j * np.exp(1j * np.sign(freq + detuning) * theta)
    slope[1] = 1j * np.cos(theta[1])
    actual = jax.jit(jax.vmap(response))(freq, detuning)
    np.testing.assert_allclose(actual, (0.125 * slope, slope), atol=2e-15, rtol=0)

    # At DC the tangent holds both partners fixed. Their sum gives i A cos(θ).
    tangent = jax.jit(jax.jacfwd(entry, argnums=2))(0.125, -0.016, 0.016)
    np.testing.assert_allclose(tangent, 0.0625j * np.pi * np.sin(theta[1]), atol=2e-15, rtol=0)

    def carrier(f, a, b):
        op = sequence(0.125, f, a * b, 0.25).scheduled_ops[0]
        return line.signal(op, q).carrier

    # The product rounds to 0.016. All three differences are exactly representable.
    actual = jax.jit(jax.vmap(carrier))(freq, np.full_like(freq, 0.1), np.full_like(freq, 0.16))
    np.testing.assert_array_equal(actual, freq + detuning)

    # Both sums are positive. float32(0.016) is slightly greater than 0.016.
    for evaluate in (entry, jax.jit(entry)):
        for f, d in ((0.137, np.float32(0.0)), (-0.016, np.float32(0.016))):
            phase = 0.61 - 2 * np.pi * (0.5 * f + 0.25 * float(d))
            value = evaluate(0.125, f, d, np.float32(0.25))
            np.testing.assert_allclose(value, 0.0625j * np.exp(1j * phase), atol=2e-15, rtol=0)
