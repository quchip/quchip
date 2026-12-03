"""Physics of the quchip.rl patch engine against independent quchip solves and analytic limits."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.linalg as sla

from quchip import (
    Capacitive,
    ChargeDrive,
    Chip,
    CrosstalkMatrix,
    DuffingTransmon,
    ExcitationCutoff,
    GaussianDRAG,
    QuantumSequence,
)
from quchip.rl import ExperimentPlan, GateKnobs, Processor, random_chip, run_experiments
from quchip.rl._engine import Idle, Patch, Pulse, Segment, VirtualZ, run
from quchip.rl.estimators import fit_amplitude, fit_victim

TIGHT = {"method": "vern9", "rtol": 1e-10, "atol": 1e-12}


def _trace_distance(a: np.ndarray, b: np.ndarray) -> float:
    delta = 0.5 * (a - b + (a - b).conj().T)
    return 0.5 * float(np.abs(np.linalg.eigvalsh(delta)).sum())


def _pair_chip(noise: bool = True, g: float = 0.004) -> Chip:
    settings = [(5.0, 30e3, 25e3, 0.001), (5.02, 20e3, 15e3, 0.05)]
    devices = []
    for i, (f, t1, t2, n) in enumerate(settings):
        extra = {"T1": t1, "T2": t2, "thermal_occupation": n} if noise else {}
        devices.append(DuffingTransmon(freq=f, anharmonicity=-0.3, levels=3, label=f"q{i}", **extra))
    chip = Chip(devices, [Capacitive(devices[0], devices[1], g=g, label="c01")], frame="rotating")
    chip.wire(*[ChargeDrive(d, label=f"xy{i}") for i, d in enumerate(devices)])
    return chip


def _circuit(patch: Patch):
    """Two carriers with cancellation tones, virtual Z rotations and an idle."""
    f0, f1 = float(patch.chip.freq("q0")), float(patch.chip.freq("q1"))
    segments = {"g": Segment("q1", f1, 40.0, 3.0, 0.25, (("xy1", 0.0128 + 0j), ("xy0", 0.0007 * np.exp(2j)))),
                "h": Segment("q0", f0, 40.0, 3.0, 0.25, (("xy0", 0.0128 + 0j), ("xy1", 0.0005 * np.exp(0.3j))))}
    program = [Pulse("g"), VirtualZ("q1", 0.7), Pulse("h"), Idle(333.0), Pulse("g"), VirtualZ("q0", -1.1),
               Pulse("h"), Pulse("g")]
    return segments, program


def _direct(patch: Patch, segments, program, dissipation: bool) -> np.ndarray:
    """Return the circuit's propagator or superoperator from one quchip solve of the whole schedule."""
    sequence = QuantumSequence(patch.chip)
    now = 0.0
    for step in program:
        if isinstance(step, Pulse):
            segment = segments[step.key]
            for line, amplitude in segment.tones:
                envelope = GaussianDRAG(duration=segment.duration, sigmas=segment.sigmas, amplitude=abs(amplitude),
                                        beta=segment.drag)
                sequence.schedule(line, envelope=envelope, freq=segment.carrier, phase=float(np.angle(amplitude)),
                                  start_time=now, frame=segment.frame)
            now += segment.duration
        elif isinstance(step, VirtualZ):
            sequence.vz(step.frame, step.angle)
        else:
            now += step.duration
    return np.asarray(sequence.propagator([0.0, now], dissipation=dissipation, options=TIGHT).matrix)


@pytest.fixture(scope="module")
def pair_patch() -> Patch:
    return Patch(_pair_chip(), 3, TIGHT)


def test_exact_idle_matches_dense_liouvillian_and_steady_state(pair_patch):
    patch = pair_patch
    size = patch.size
    hamiltonian = (patch.vectors * patch.energies[None, :]) @ patch.vectors.conj().T
    identity = np.eye(size)
    generator = -2j * math.pi * (np.kron(hamiltonian, identity) - np.kron(identity, hamiltonian.T))
    generator = generator + patch.generator.toarray()
    rng = np.random.default_rng(1)
    a = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    for duration in (10.0, 1000.0, 20000.0):
        reference = (sla.expm(generator * duration) @ rho.reshape(-1)).reshape(size, size)
        assert _trace_distance(patch.idle(rho, duration), reference) < 1e-10
    steady = patch.steady_state()
    assert _trace_distance(patch.idle(steady, 1e4), steady) < 1e-10
    result = patch.chip.steadystate(frame="auto")
    full = np.asarray(result.state.full() if hasattr(result.state, "full") else result.state)
    flat = np.ravel_multi_index(patch.levels.T, patch.dims) if full.shape[0] == int(np.prod(patch.dims)) \
        else np.arange(size)
    assert _trace_distance(full[np.ix_(flat, flat)], steady) < 1e-6


def test_closed_circuit_matches_one_quchip_solve(pair_patch):
    patch = pair_patch
    segments, program = _circuit(patch)
    solved = {key: patch.solve(segment, 1) for key, segment in segments.items()}
    reference = _direct(patch, segments, program, dissipation=False)
    computational = [patch.label_index({"q0": a, "q1": b}) for a in (0, 1) for b in (0, 1)]
    psi = patch.vectors[:, computational[1]] + patch.vectors[:, computational[2]]
    rho = np.outer(psi, psi.conj()) / 2
    engine = run(patch, program, rho, solved, dissipation=False)
    assert _trace_distance(engine, reference @ rho @ reference.conj().T) < 1e-8


@pytest.mark.validation
def test_open_circuit_strang_split_converges_to_quchip_superoperator(pair_patch):
    patch = pair_patch
    segments, program = _circuit(patch)
    superoperator = _direct(patch, segments, program, dissipation=True)
    size = patch.size
    rho = patch.steady_state()
    reference = (superoperator @ rho.reshape(-1, order="F")).reshape(size, size, order="F")
    closed = run(patch, program, rho, {k: patch.solve(s, 1) for k, s in segments.items()}, dissipation=False)
    effect = _trace_distance(reference, closed)
    computational = [patch.label_index({"q0": a, "q1": b}) for a in (0, 1) for b in (0, 1)]
    block = patch.vectors[:, computational]
    errors = {}
    for substeps in (2, 4, 8):
        solved = {key: patch.solve(segment, substeps) for key, segment in segments.items()}
        engine = run(patch, program, rho, solved, dissipation=True)
        errors[substeps] = (_trace_distance(engine, reference),
                            _trace_distance(block.conj().T @ engine @ block, block.conj().T @ reference @ block))
    assert effect > 1e-2
    # At the default four substeps the computational block is within 2 % of the decoherence effect.
    assert errors[4][1] < 0.02 * effect and errors[4][0] < 0.1 * effect
    assert errors[8][0] < errors[2][0] / 3


def test_oracle_rotation_error_matches_two_level_limit():
    device = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=2, label="q")
    chip = Chip([device], frame="rotating")
    chip.wire(ChargeDrive(device, label="xy"))
    processor = Processor(chip, substeps=1, options=TIGHT)
    amplitude = float(chip.rotation_amplitude("q", "xy", GaussianDRAG(duration=40.0, sigmas=3.0, amplitude=1.0),
                                              math.pi / 2))
    frequency = processor.frequencies()["q"]
    for epsilon in (0.0, 0.003, -0.02):
        metrics = processor.oracle("q", GateKnobs(amplitude * (1 + epsilon), 0.0, frequency), total=False)
        assert metrics["coherent"] == pytest.approx((2 / 3) * math.sin(math.pi * epsilon / 4) ** 2, abs=1e-10)


def test_amplitude_ladder_recovers_rotation_error_through_the_engine():
    device = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=2, label="q")
    chip = Chip([device], frame="rotating")
    chip.wire(ChargeDrive(device, label="xy"))
    processor = Processor(chip, substeps=1)
    amplitude = float(chip.rotation_amplitude("q", "xy", GaussianDRAG(duration=40.0, sigmas=3.0, amplitude=1.0),
                                              math.pi / 2))
    plan = ExperimentPlan(drag=(), ramsey=(), shots=0)
    knobs = GateKnobs(amplitude * 1.0042, 0.0, processor.frequencies()["q"])
    signals = run_experiments(processor, "q", knobs, plan, np.random.default_rng(0))
    assert fit_amplitude(signals["amplitude"], plan.amplitude) == pytest.approx(0.0042, abs=1e-7)


def test_cancellation_tone_removes_classical_crosstalk_at_zero_coupling():
    devices = [DuffingTransmon(freq=f, anharmonicity=-0.3, levels=3, label=f"q{i}") for i, f in enumerate((5.0, 5.02))]
    chip = Chip(devices, frame="rotating")
    beta = np.array([[1.0, 0.0], [0.08, 1.0]])
    theta = np.array([[0.0, 0.0], [0.9, 0.0]])
    chip.wire(*[ChargeDrive(d, label=f"xy{i}") for i, d in enumerate(devices)],
              signal_chain=[CrosstalkMatrix(("xy0", "xy1"), beta, theta, np.zeros((2, 2)))])
    processor = Processor(chip, substeps=1, options=TIGHT)
    leak = processor.transfer("xy0")["xy1"] / processor.transfer("xy1")["xy1"]
    frequency = processor.frequencies()["q0"]
    devices_ = ("q0", "q1")

    def victim_excitation(cancel):
        knobs = GateKnobs(0.0125, 0.0, frequency, cancel)
        evolution = processor.evolution(devices_, {"sx": ("q0", knobs)}, dissipation=False)
        evolution.apply(Pulse("sx"))
        return float(evolution.patch.populations(evolution.rho, ["q1"])[1])

    assert victim_excitation({}) > 1e-3
    assert victim_excitation({"xy1": -leak}) < 1e-12


def test_victim_train_recovers_the_first_order_leak_at_zero_coupling():
    """The aligned victim train measures the Fourier component of the leaked tone at the neighbour."""
    devices = [DuffingTransmon(freq=f, anharmonicity=-0.3, levels=3, label=f"q{i}") for i, f in enumerate((5.0, 5.025))]
    chip = Chip(devices, frame="rotating")
    beta = np.array([[1.0, 0.0], [0.1, 1.0]])
    theta = np.array([[0.0, 0.0], [0.4, 0.0]])
    chip.wire(*[ChargeDrive(d, label=f"xy{i}") for i, d in enumerate(devices)],
              signal_chain=[CrosstalkMatrix(("xy0", "xy1"), beta, theta, np.zeros((2, 2)))])
    processor = Processor(chip, substeps=1, options=TIGHT)
    f0, f1 = processor.frequencies()["q0"], processor.frequencies()["q1"]
    times = np.linspace(0.0, processor.duration, 8001)
    shape = np.real(GaussianDRAG(duration=processor.duration, sigmas=processor.sigmas, amplitude=1.0).sample(times))
    resonant = np.trapezoid(shape, times)
    offset = abs(np.trapezoid(shape * np.exp(2j * math.pi * (f1 - f0) * times), times))

    # Rotation angle per unit of envelope area, from a weak resonant pulse on q1 alone.
    weak = 2e-4
    evolution = processor.evolution(("q1",), {"sx": ("q1", GateKnobs(weak, 0.0, f1))}, dissipation=False)
    evolution.apply(Pulse("sx"))
    rate = 2 * math.asin(math.sqrt(evolution.patch.populations(evolution.rho, ["q1"])[1])) / (weak * resonant)

    knobs = GateKnobs(0.0125, 0.0, f0)
    leaked = abs(processor.delivered("q0", knobs)["xy1"])
    expected = rate * leaked * offset
    prep = GateKnobs(math.pi / 2 / (rate * resonant), 0.0, f1)
    plan = ExperimentPlan(amplitude=(), drag=(), ramsey=(), victims=True, victim_gates=(1, 4, 8), shots=0)
    signals = run_experiments(processor, "q0", knobs, plan, np.random.default_rng(0), victims=["q1"],
                              victim_knobs={"q1": prep})["victim:q1"]
    assert 0.05 < expected < 0.2
    for count, row in zip(plan.victim_gates, signals):
        assert math.asin(math.hypot(*row)) / count == pytest.approx(expected, rel=3e-3)
    assert abs(fit_victim(signals, plan.victim_gates)) == pytest.approx(expected, rel=3e-3)


def test_patch_renormalization_restores_full_chip_frequencies():
    from quchip.rl.chips import DevicePriors

    priors = DevicePriors(frequencies=(5.0, 5.03, 5.06), neighbour_detuning=(0.015, 0.03), t1=None, readout=False)
    chip, _ = random_chip("line", 5, priors=priors, centres=(2,), rng=4)
    processor = Processor(chip)
    full = chip.with_space(ExcitationCutoff(1))
    patch = processor.patch(processor.neighbours("q2") + ("q2",))
    single = patch.chip.with_space(ExcitationCutoff(1))
    for device in patch.devices:
        assert float(single.freq(device)) == pytest.approx(float(full.freq(device)), abs=1e-9)
    # The boundary devices lose an outer neighbour, so their bare frequencies had to move.
    assert abs(float(patch.chip["q1"].freq) - float(chip["q1"].freq)) > 1e-5


@pytest.mark.validation
def test_excitation_cutoff_three_agrees_with_four():
    from quchip.rl.chips import DevicePriors

    priors = DevicePriors(neighbour_detuning=(0.03, 0.05), crosstalk=(-30.0, -20.0), readout=False)
    chip, nominal = random_chip("line", 3, priors=priors, centres=(1,), rng=7)
    errors = []
    for excitations in (3, 4):
        processor = Processor(chip, excitations=excitations, options=TIGHT)
        knobs = GateKnobs(0.0151, 0.27, processor.frequencies()["q1"], {"xy0": 0.03 + 0.01j})
        errors.append(processor.oracle("q1", knobs, total=False)["coherent"])
    assert errors[0] > 1e-5
    assert abs(errors[0] - errors[1]) < max(1e-6, 0.1 * errors[1])


@pytest.mark.validation
def test_oracle_error_is_converged_in_solver_tolerance():
    chip, _ = random_chip("line", 3, rng=3)
    knobs = None
    values = []
    for options in ({"method": "vern9", "rtol": 1e-8, "atol": 1e-10},
                    {"method": "vern9", "rtol": 5e-9, "atol": 5e-11}):
        processor = Processor(chip, options=options)
        knobs = knobs or GateKnobs(0.0149, 0.25, processor.frequencies()["q1"])
        values.append(processor.oracle("q1", knobs, total=False)["coherent"])
    assert values[0] > 1e-5
    assert abs(values[0] - values[1]) < 0.1 * values[1]


@pytest.mark.validation
def test_estimated_error_ranks_like_the_oracle_on_isolated_qubits():
    pytest.importorskip("gymnasium", minversion="1.0")
    from scipy.stats import spearmanr

    from quchip.rl import CalibrationEnv

    env = CalibrationEnv("SX-Isolated")
    rng = np.random.default_rng(0)
    oracle, estimated = [], []
    for device in range(4):
        env.reset(seed=50 + device, options={"split": "test"})
        processor = env.processor
        line = processor.lines["q0"]
        ideal = np.array([env._reference[0] / abs(processor.transfer(line)[line]), env._reference[1],
                          processor.frequencies()["q0"]])
        for _ in range(15):
            scale = 10 ** rng.uniform(-2.5, 0)
            env._knobs["q0"] = ideal + rng.normal(0, 1, 3) * np.array([0.03 * ideal[0], 0.5, 2e-4 * scale]) * scale
            _, info = env._measure(np.zeros(env.action_space.shape, dtype=bool))
            oracle.append(info["error"][0])
            estimated.append(info["estimated_error"][0])
    assert spearmanr(np.log10(oracle), np.log10(estimated)).correlation > 0.9
