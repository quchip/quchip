"""Unit tests of the building blocks of quchip.rl that need no Gymnasium."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from quchip import Capacitive, ChargeDrive, Chip, CrosstalkMatrix, DuffingTransmon
from quchip.approximations import Exact
from quchip.rl import (
    Drift,
    Estimate,
    ExperimentPlan,
    GateKnobs,
    OrnsteinUhlenbeck,
    PinkNoise,
    Processor,
    RandomTelegraph,
    ReadoutModel,
    assignment_matrix,
    estimated_error,
)
from quchip.rl._oracle import frame_error
from quchip.rl.estimators import _rotation, fit_amplitude, fit_detuning, fit_phase, fit_victim, spectator_charge

pytestmark = pytest.mark.unit


# --------------------------------------------------------------------------- drift
def test_ou_step_matches_exact_transition():
    """An Ornstein-Uhlenbeck step equals the exact transition for the same normal draws."""
    process = OrnsteinUhlenbeck(sigma=2e-5, correlation_time=600.0)
    state = np.array([1e-5, -3e-5])
    noise = np.random.default_rng(7).standard_normal(2)
    stepped = process.advance(state, 90.0, np.random.default_rng(7))
    decay = math.exp(-90.0 / 600.0)
    np.testing.assert_allclose(stepped, state * decay + 2e-5 * math.sqrt(1 - decay ** 2) * noise, rtol=0, atol=1e-18)


def test_ou_stationary_variance_and_autocorrelation():
    """The stationary variance is sigma**2 and the correlation decays as exp(-dt / tau)."""
    process = OrnsteinUhlenbeck(sigma=1.5, correlation_time=10.0)
    rng = np.random.default_rng(1)
    start = process.initial(rng, (200_000,))
    later = process.advance(start, 5.0, rng)
    # Standard errors at 2e5 samples: variance ~0.007, correlation ~0.002.
    assert abs(np.var(later) / 1.5 ** 2 - 1.0) < 0.02
    assert abs(np.corrcoef(start, later)[0, 1] - math.exp(-0.5)) < 0.01


def test_telegraph_occupation_and_relaxation():
    """The telegraph occupation is rates[0] / k and relaxes to it as exp(-k dt)."""
    process = RandomTelegraph(values=(-0.3, 0.0), rates=(1 / 7200.0, 1 / 3600.0))
    assert process.occupation == pytest.approx(1 / 3)
    rng = np.random.default_rng(2)
    ones = np.ones(200_000)
    after = process.advance(ones, 1800.0, rng)
    expected = process.occupation + (1 - process.occupation) * math.exp(-1800.0 * (1 / 7200.0 + 1 / 3600.0))
    assert abs(after.mean() - expected) < 0.005
    np.testing.assert_allclose(process.value(np.array([0.0, 1.0])), [-0.3, 0.0])
    assert process.std == pytest.approx(0.3 * math.sqrt(2 / 9))


def test_pink_noise_variance_is_sum_of_parts():
    """The variance of pink noise summed over its octaves is sigma**2."""
    process = PinkNoise(sigma=1e-5, f_min=1e-4, f_max=1e-1)
    rng = np.random.default_rng(3)
    values = process.value(process.initial(rng, (100_000,)))
    assert abs(np.std(values) / 1e-5 - 1.0) < 0.02


@pytest.mark.parametrize("dt", [-1.0, math.inf, math.nan])
def test_drift_rejects_bad_steps(dt):
    """Negative, infinite and NaN time steps raise."""
    with pytest.raises(ValueError, match="time step"):
        OrnsteinUhlenbeck(1.0, 1.0).advance(np.zeros(1), dt, np.random.default_rng(0))


def test_drift_offsets_sum_processes_and_share_common_amplitude():
    """Offsets add the processes of a field, and the common amplitude is one value for all lines."""
    drift = Drift(frequency=(OrnsteinUhlenbeck(1.0, 1.0), RandomTelegraph((0.0, 2.0))),
                  common_amplitude=OrnsteinUhlenbeck(0.1, 5.0))
    state = drift.initial(np.random.default_rng(0), qubits=3, lines=3)
    offsets = drift.offsets(state, 3, 3)
    np.testing.assert_allclose(offsets["frequency"], state["frequency"][0] + 2.0 * state["frequency"][1])
    assert offsets["common_amplitude"].shape == (1,)
    np.testing.assert_array_equal(offsets["t1"], np.zeros(3))
    assert not Drift().active


# --------------------------------------------------------------------------- readout
def test_assignment_matrix_is_column_stochastic():
    """Each column of an assignment matrix sums to one, and invalid probabilities raise."""
    matrix = assignment_matrix(p10=0.01, p01=0.03, p12=0.1, p22=0.88)
    np.testing.assert_allclose(matrix.sum(axis=0), 1.0)
    assert matrix[1, 0] == pytest.approx(0.01) and matrix[0, 1] == pytest.approx(0.03)
    with pytest.raises(ValueError):
        assignment_matrix(p12=0.6, p22=0.6)


def test_readout_recorded_applies_each_qubit_matrix():
    """Recorded joint probabilities are the true ones with each qubit's matrix applied on its axis."""
    a = assignment_matrix(p10=0.02, p01=0.05)
    b = assignment_matrix(p10=0.01, p01=0.04, p12=0.1, p22=0.85)
    model = ReadoutModel({"q0": a, "q1": b})
    joint = np.random.default_rng(4).dirichlet(np.ones(9)).reshape(3, 3)
    np.testing.assert_allclose(model.recorded(joint, ["q0", "q1"]), a @ joint @ b.T, atol=1e-15)
    np.testing.assert_array_equal(model.matrix("q9"), np.eye(3))


def test_readout_sample_matches_recorded_distribution():
    """Sampled counts follow the recorded distribution, and zero shots return it exactly."""
    model = ReadoutModel({"q0": assignment_matrix(p10=0.02, p01=0.05, p12=0.1, p22=0.85)})
    probabilities = np.array([0.6, 0.3, 0.1])
    recorded = model.recorded(probabilities, ["q0"])
    counts = model.sample(probabilities, ["q0"], 100_000, np.random.default_rng(5))
    assert counts.sum() == 100_000
    chi2 = float(np.sum((counts - 1e5 * recorded) ** 2 / (1e5 * recorded)))
    assert chi2 < 13.8  # chi-square with 2 degrees of freedom at p = 1e-3
    np.testing.assert_allclose(model.sample(probabilities, ["q0"], 0, np.random.default_rng(0)), recorded)


# --------------------------------------------------------------------------- experiment plans
def test_experiment_plan_counts_and_validation():
    """A plan sorts its ladders, counts its signals and circuits, and rejects invalid fields."""
    plan = ExperimentPlan(amplitude=(4, 0, 1), drag=(0, 2), ramsey=(1000.0, 250.0), victims=True,
                          victim_gates=(4, 1, 2), shots=64)
    assert plan.amplitude == (0, 1, 4) and plan.ramsey == (250.0, 1000.0) and plan.victim_gates == (1, 2, 4)
    # Each victim adds a reference pair and two quadrature pairs per train.
    assert plan.signal_count(victims=2) == 3 + 2 + 2 * 3 + (1 + 2 * 3) * 2
    assert plan.circuit_count(victims=2) == 2 * 3 + 2 * 2 + 4 * 3 + (2 + 4 * 3) * 2
    with pytest.raises(ValueError, match="distinct"):
        ExperimentPlan(amplitude=(1, 1))
    with pytest.raises(ValueError, match="victim_gates"):
        ExperimentPlan(victim_gates=(0, 4))
    with pytest.raises(ValueError, match="positive"):
        ExperimentPlan(ramsey=(0.0,))
    with pytest.raises(ValueError, match="shots"):
        ExperimentPlan(shots=True)


def test_gate_knobs_key_is_hashable_and_order_free():
    """Knobs that differ only in the order of their cancellation lines share a key."""
    a = GateKnobs(0.015, 0.27, 5.0, {"xy1": 0.1j, "xy0": -0.05})
    b = GateKnobs(0.015, 0.27, 5.0, {"xy0": -0.05, "xy1": 0.1j})
    assert a.key() == b.key() and hash(a.key()) == hash(b.key())


# --------------------------------------------------------------------------- estimators
def _probability_one(unitaries, state=None):
    state = np.array([1.0, 0.0], dtype=complex) if state is None else state
    for unitary in unitaries:
        state = unitary @ state
    return abs(state[1]) ** 2


@pytest.mark.parametrize("epsilon", [0.0123, 0.36, -0.35])
def test_fit_amplitude_recovers_rotation_error_from_exact_signals(epsilon):
    """Successive refinement keeps large errors on their branch, where one global fit aliases."""
    gate = _rotation(np.array(epsilon), np.array(0.0))
    ladder = (0, 1, 2, 4, 8, 16)
    signal = np.array([_probability_one([gate] * (4 * n + 1)) - _probability_one([gate] * (4 * n + 3))
                       for n in ladder])
    assert fit_amplitude(signal, ladder) == pytest.approx(epsilon, abs=1e-8)


@pytest.mark.parametrize("epsilon", [1e-3, -0.02])
def test_fit_amplitude_uses_the_measured_scale_and_decay(epsilon):
    """A signal scaled below the readout contrast is fitted with the scale of the two-gate reference."""
    contrast, polarization, decay = 0.95, 0.9, 2e-3
    gate = _rotation(np.array(epsilon), np.array(0.0))
    ladder = (0, 1, 2, 4, 8, 16)
    scale = contrast * polarization
    signal = np.array([scale * math.exp(-decay * (4 * n + 2))
                       * (_probability_one([gate] * (4 * n + 1)) - _probability_one([gate] * (4 * n + 3)))
                       for n in ladder])
    reference = scale * math.exp(-2 * decay) * (_probability_one([gate, gate]) - _probability_one([]))
    fitted = fit_amplitude(signal, ladder, contrast, reference=reference, decay=decay)
    assert fitted == pytest.approx(epsilon, rel=2e-3)
    if abs(epsilon) < 0.01:
        # In the linear regime, without the reference the scale stays at the contrast and the error is
        # underestimated by the polarization.
        assert fit_amplitude(signal, ladder, contrast, decay=decay) == pytest.approx(polarization * epsilon, rel=2e-2)


def test_fit_phase_recovers_phase_error_from_exact_signals():
    """The DRAG ladder recovers a phase error of -0.031 rad from exact signals."""
    delta = -0.031
    gate = _rotation(np.array(0.0), np.array(delta))

    def framed(theta):
        z = np.diag([1.0, np.exp(1j * theta)])
        return z @ gate @ z.conj()

    ladder = (0, 1, 2, 4)
    signal = []
    for n in ladder:
        prefix = [gate] + [gate, framed(math.pi)] * n
        plus = _probability_one(prefix + [framed(math.pi / 2)])
        signal.append(plus - _probability_one(prefix + [framed(-math.pi / 2)]))
    assert fit_phase(np.array(signal), ladder) == pytest.approx(delta, abs=1e-8)


@pytest.mark.parametrize("theta", [0.03, 0.5])
def test_fit_victim_recovers_the_leaked_rotation_from_a_gate_train(theta):
    """The victim fit recovers the leaked angle and axis through contrast, polarization and decay."""
    axis, contrast, polarization, decay, gates = 0.8, 0.9, 0.92, 1e-3, (1, 4)
    scale = contrast * polarization

    def excited(prepared, count):
        n = np.array([math.cos(axis), math.sin(axis)])
        generator = n[0] * np.array([[0, 1], [1, 0]]) + n[1] * np.array([[0, -1j], [1j, 0]])
        rotation = math.cos(count * theta / 2) * np.eye(2) - 1j * math.sin(count * theta / 2) * generator
        state = rotation @ np.array([1.0, np.exp(1j * prepared)]) / math.sqrt(2)
        return abs(state[1]) ** 2

    pairs = [[scale * math.exp(-decay * n) * (excited(0.0, n) - excited(math.pi, n)),
              scale * math.exp(-decay * n) * (excited(math.pi / 2, n) - excited(3 * math.pi / 2, n))] for n in gates]
    signal = np.concatenate([[scale], np.ravel(pairs)])
    fitted = fit_victim(signal, gates, contrast, decay)
    single = fit_victim(signal[:3], gates[:1], contrast, decay)
    assert abs(fitted) == pytest.approx(theta, rel=1e-10)
    assert abs(single) == pytest.approx(theta, rel=1e-10)
    assert np.angle(fitted / single) == pytest.approx(0.0, abs=1e-10)
    assert np.angle(fitted) == pytest.approx(axis - math.pi / 2, abs=1e-10)


def test_fit_detuning_unwraps_long_delays():
    """The Ramsey fit unwraps 5.9 turns at the longest delay."""
    detuning = 3.7e-4  # 370 kHz: 5.9 turns at 16 us
    delays = (250.0, 1000.0, 4000.0, 16000.0)
    phases = 2 * math.pi * detuning * np.array((0.0, *delays)) + 0.4
    signal = np.concatenate([-np.sin(phases), np.cos(phases)])
    assert fit_detuning(signal, delays) == pytest.approx(detuning, rel=1e-12)


def test_frame_error_is_monotone_and_saturates():
    """The frame error grows with the detuning, is even in it and saturates at 2/3."""
    detunings = np.linspace(0.0, 2e-3, 2001)
    values = np.array([frame_error(d, 1000.0) for d in detunings])
    assert np.all(np.diff(values) >= 0)
    assert values[-1] == pytest.approx(2 / 3)
    assert frame_error(-1e-4, 1000.0) == frame_error(1e-4, 1000.0)


@pytest.mark.parametrize("spectators", [1, 2, 3])
def test_spectator_charge_matches_code_space_average_infidelity(spectators):
    """The spectator charge equals the code-space average infidelity of a rotated spectator."""
    # Rotate one spectator by theta on the code space: target in {0, 1}, spectators all 0 or one 1.
    theta = 0.07
    code = [(t, slot) for slot in range(spectators + 1) for t in (0, 1)]
    d = len(code)
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    m = np.zeros((d, d), dtype=complex)
    for column, (t, slot) in enumerate(code):
        for row, (t2, slot2) in enumerate(code):
            if t2 != t:
                continue
            if slot == 0 and slot2 == 0 or slot == 1 and slot2 == 1:
                m[row, column] = c  # the rotated spectator stays
            elif {slot, slot2} == {0, 1}:
                m[row, column] = -1j * s  # the rotated spectator flips
            elif slot == slot2:
                m[row, column] = c  # another spectator excited: the rotated one leaves to 0 or stays
    f_avg = (abs(np.trace(m)) ** 2 + np.real(np.vdot(m, m))) / (d * (d + 1))
    assert 1 - f_avg == pytest.approx(spectator_charge(spectators) * s ** 2, rel=1e-12)


def test_estimated_error_charges_code_space_dimension():
    """The estimated error scales with the code-space dimension and charges leaked rotations."""
    est = Estimate(epsilon=0.01, phase=0.0, detuning=0.0)
    isolated = estimated_error(est, spectators=0)
    assert estimated_error(est, spectators=2) == pytest.approx(isolated * (6 / 7) / (2 / 3), rel=1e-12)
    victim = Estimate(victims={"q0": 0.05 + 0.0j})
    assert estimated_error(victim, spectators=1) == pytest.approx(0.8 * math.sin(0.025) ** 2, rel=1e-12)


# --------------------------------------------------------------------------- processor preconditions
def _pair(approximation=None, **overrides):
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3, label="q0", **overrides)
    q1 = DuffingTransmon(freq=5.1, anharmonicity=-0.3, levels=3, label="q1")
    extra = {} if approximation is None else {"approximation": approximation}
    chip = Chip([q0, q1], [Capacitive(q0, q1, g=0.003, label="c01")], frame="rotating", **extra)
    chip.wire(ChargeDrive(q0, label="xy0"), ChargeDrive(q1, label="xy1"))
    return chip


def test_processor_accepts_a_supported_chip_and_keeps_it_unchanged():
    """A processor leaves the chip it was given unchanged through patches and drift."""
    chip = _pair(T1=50e3, T2=40e3)
    before = dict(chip.parameters)
    processor = Processor(chip)
    processor.patch(("q0", "q1"))
    processor.advance(10.0, np.random.default_rng(0))
    assert dict(chip.parameters) == before
    assert processor.qubits == ("q0", "q1") and processor.lines == {"q0": "xy0", "q1": "xy1"}


def test_processor_rejects_chips_without_excitation_conservation():
    """A chip without the RWA is rejected."""
    chip = _pair(approximation=Exact())
    with pytest.raises(ValueError, match="RWA"):
        Processor(chip)


def test_processor_rejects_a_device_with_two_lines():
    """A device with two drive lines is rejected."""
    chip = _pair()
    chip.wire(ChargeDrive(chip["q0"], label="xy0"), ChargeDrive(chip["q0"], label="xy0b"))
    with pytest.raises(ValueError, match="two ChargeDrive lines"):
        Processor(chip)


def test_processor_rejects_drive_subclasses():
    """Drive subclasses, whose pulses may differ, are rejected."""

    class Shaped(ChargeDrive):
        pass

    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3, label="q0")
    chip = Chip([q0], frame="rotating")
    chip.wire(Shaped(q0, label="xy0"))
    with pytest.raises(ValueError, match="ChargeDrive lines only"):
        Processor(chip)


@pytest.mark.parametrize("delay", [1.3, 20.0, 40.0])
@pytest.mark.parametrize("kind", ["Delay", "CrosstalkMatrix"])
def test_processor_rejects_delays(kind, delay):
    """Delays whose phase repeats at a fixed probe spacing are rejected too."""
    from quchip import Delay

    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.03, anharmonicity=-0.3, levels=3, label="q1")
    chip = Chip([q0, q1], frame="rotating")
    if kind == "Delay":
        chain = [Delay("xy0", delay)]
    else:
        delays = np.array([[0.0, 0.0], [delay, 0.0]])
        chain = [CrosstalkMatrix(("xy0", "xy1"), np.array([[1.0, 0.0], [0.1, 1.0]]), np.zeros((2, 2)), delays)]
    chip.wire(ChargeDrive(q0, label="xy0"), ChargeDrive(q1, label="xy1"), signal_chain=chain)
    with pytest.raises(ValueError, match="delays a line"):
        Processor(chip)


def test_t1_drift_reaches_the_chip_and_keeps_pure_dephasing():
    """A T1 offset scales T1 and the patch's decay rate, and leaves the pure-dephasing rate unchanged."""
    t1, t2 = 50e3, 40e3
    processor = Processor(_pair(T1=t1, T2=t2), drift=Drift(t1=RandomTelegraph((-0.5, 0.0), (1e-9, 1.0))))
    before = {channel: rate for _source, channel, rate in processor.patch(("q0",)).rates}
    processor.reset_drift(np.random.default_rng(0))
    device = processor.chip["q0"]
    assert float(device.T1) == pytest.approx(0.5 * t1)
    assert 1 / float(device.T2) == pytest.approx(1 / t1 + (1 / t2 - 1 / (2 * t1)))
    after = {channel: rate for _source, channel, rate in processor.patch(("q0",)).rates}
    assert after["thermal_emission"] == pytest.approx(2 * before["thermal_emission"])
    assert after["pure_dephasing"] == pytest.approx(before["pure_dephasing"])


def _crosstalk_line() -> Chip:
    """Line of five with weak couplings; q2's line leaks into the lines of q0 and q4, two hops away."""
    frequencies = (5.012, 5.08, 5.0, 5.2, 4.985)
    devices = [DuffingTransmon(freq=f, anharmonicity=-0.3, levels=3, label=f"q{i}") for i, f in enumerate(frequencies)]
    couplings = [Capacitive(devices[i], devices[i + 1], g=1e-4, label=f"c{i}") for i in range(4)]
    chip = Chip(devices, couplings, frame="rotating")
    lines = tuple(f"xy{i}" for i in range(5))
    beta = np.eye(5)
    beta[0, 2], beta[4, 2] = 0.05, 0.02
    chip.wire(*[ChargeDrive(d, label=line) for d, line in zip(devices, lines)],
              signal_chain=[CrosstalkMatrix(lines, beta, np.zeros((5, 5)), np.zeros((5, 5)))])
    return chip


def test_patch_takes_leak_victims_in_order_up_to_the_cap():
    """Devices beyond the neighbourhood join, largest leak first, while above the threshold and under the cap."""
    chip = _crosstalk_line()
    gate = [("q2", GateKnobs(0.0125, 0.0, 5.0))]
    assert Processor(chip, max_devices=3).patch_devices("q2", gate) == ("q1", "q2", "q3")
    assert Processor(chip, max_devices=4).patch_devices("q2", gate) == ("q0", "q1", "q2", "q3")
    assert Processor(chip).patch_devices("q2", gate) == ("q0", "q1", "q2", "q3", "q4")
    assert Processor(chip, victim_threshold=1e-3).patch_devices("q2", gate) == ("q0", "q1", "q2", "q3")
    assert Processor(chip).patch_devices("q2") == ("q1", "q2", "q3")


# --------------------------------------------------------------------------- optional dependency
def test_missing_gymnasium_raises_install_hint(monkeypatch):
    """Without gymnasium, the environments name the extra to install."""
    from quchip.rl import _require_gymnasium

    monkeypatch.setitem(sys.modules, "gymnasium", None)
    with pytest.raises(ImportError, match=r"pip install quchip\[rl\]"):
        _require_gymnasium()
