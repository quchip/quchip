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
    Gain,
    GaussianDRAG,
    QuantumSequence,
)
from quchip.rl import DevicePriors, ExperimentPlan, GateKnobs, Processor, random_chip, run_experiments
from quchip.rl import _engine as engine
from quchip.rl._engine import Idle, Patch, Pulse, Segment, SolvedSegment, VirtualZ, run
from quchip.rl._oracle import gate_metrics, rotation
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


def _programmed_gate(chip: Chip, knobs: GateKnobs, line: str, duration: float = 40.0) -> np.ndarray:
    """Return one quchip solve of a gate's programmed tones on the whole chip, through its signal chain."""
    sequence = QuantumSequence(chip)
    tones = {line: complex(knobs.amplitude)}
    for other, ratio in knobs.cancel.items():
        tones[other] = tones.get(other, 0.0) + complex(knobs.amplitude) * ratio
    for name, amplitude in tones.items():
        sequence.schedule(name, envelope=GaussianDRAG(duration=duration, sigmas=3.0, amplitude=abs(amplitude),
                                                      beta=knobs.drag),
                          freq=float(knobs.frequency), phase=float(np.angle(amplitude)), start_time=0.0)
    return np.asarray(sequence.propagator([0.0, duration], dissipation=False, options=TIGHT).matrix)


def _design_amplitude(chip: Chip, qubit: str, line: str) -> float:
    envelope = GaussianDRAG(duration=40.0, sigmas=3.0, amplitude=1.0)
    return float(chip.rotation_amplitude(qubit, line, envelope, math.pi / 2))


@pytest.fixture(scope="module")
def pair_patch() -> Patch:
    return Patch(_pair_chip(), 3, TIGHT)


def test_exact_idle_matches_dense_liouvillian_and_steady_state(pair_patch):
    """Idles equal the dense Liouvillian exponential, and the steady state equals quchip's."""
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
    """Placed gates, virtual Z rotations and idles reproduce one quchip solve of the whole schedule."""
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
    """The open circuit converges to quchip's superoperator as the pulses get more substeps."""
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
    for substeps in (2, 4, 5, 8):
        solved = {key: patch.solve(segment, substeps) for key, segment in segments.items()}
        engine = run(patch, program, rho, solved, dissipation=True)
        errors[substeps] = (_trace_distance(engine, reference),
                            _trace_distance(block.conj().T @ engine @ block, block.conj().T @ reference @ block))
    assert effect > 1e-2
    # At the default five substeps the computational block is within 0.1 % of the decoherence effect.
    assert errors[5][1] < 1e-3 * effect and errors[5][0] < 3e-3 * effect
    assert errors[8][0] < errors[2][0] / 3 and errors[8][1] < errors[2][1] / 10
    # Substeps of 10 ns are three anharmonicity periods: the full state stalls while the block converges.
    assert errors[4][0] > 3 * errors[5][0]


def test_open_pulse_matches_a_quchip_superoperator():
    """At the default five substeps, an open pulse is within 2 % of its decoherence effect of quchip's solve."""
    patch = Patch(_pair_chip(), 3)
    carrier = float(patch.chip.freq("q1"))
    segment = Segment("q1", carrier, 40.0, 3.0, 0.25, (("xy1", 0.0128 + 0j), ("xy0", 0.0007 * np.exp(2j))))
    sequence = QuantumSequence(patch.chip)
    for line, amplitude in segment.tones:
        sequence.schedule(line, envelope=GaussianDRAG(duration=40.0, sigmas=3.0, amplitude=abs(amplitude), beta=0.25),
                          freq=carrier, phase=float(np.angle(amplitude)), start_time=0.0)
    superoperator = np.asarray(sequence.propagator([0.0, 40.0], dissipation=True).matrix)
    size = patch.size
    rho = patch.steady_state()
    reference = (superoperator @ rho.reshape(-1, order="F")).reshape(size, size, order="F")
    effect = _trace_distance(reference, patch.pulse(rho, patch.solve(segment, 1), 0.0, 0.0, dissipation=False))
    assert effect > 5e-4
    assert _trace_distance(patch.pulse(rho, patch.solve(segment, 5), 0.0, 0.0), reference) < 0.02 * effect


def test_oracle_removes_the_static_zz_of_an_ideal_gate():
    """An idle, and an ideal kick between two half idles, have zero coherent error under a 1.4 MHz ZZ."""
    devices = [DuffingTransmon(freq=f, anharmonicity=-0.3, levels=3, label=f"q{i}") for i, f in enumerate((5.0, 5.08))]
    chip = Chip(devices, [Capacitive(devices[0], devices[1], g=0.01, label="c01")], frame="rotating")
    chip.wire(*[ChargeDrive(d, label=f"xy{i}") for i, d in enumerate(devices)])
    processor = Processor(chip, options=TIGHT)
    true = processor.frequencies()
    assert processor.oracle("q0", GateKnobs(0.0, 0.0, true["q0"]), angle=0.0, total=False)["coherent"] < 1e-12
    patch = processor.patch(("q0", "q1"))
    zz = (patch.energies[patch.label_index({"q0": 1, "q1": 1})] - patch.energies[patch.label_index({"q0": 1})]
          - patch.energies[patch.label_index({"q1": 1})] + patch.energies[patch.label_index({})])
    assert abs(zz) > 1e-3
    # Rx(pi/2) on the target in each code slot, applied at mid-gate in the logical frame.
    duration = processor.duration
    nu = patch.levels @ np.array([true[d] for d in patch.devices])
    frame = np.exp(-1j * math.pi * nu * duration)
    kick = np.eye(patch.size, dtype=complex)
    for spectator in ({}, {"q1": 1}):
        pair = [patch.label_index({**spectator, "q0": level}) for level in (0, 1)]
        kick[np.ix_(pair, pair)] = rotation(math.pi / 2)
    kick = patch.vectors @ (frame[:, None] * kick * frame.conj()[None, :]) @ patch.vectors.conj().T
    half = patch.idle_unitary(duration / 2)
    solved = SolvedSegment(Segment("q0", true["q0"], duration, 3.0, 0.0, ()), [half, kick, half])
    assert gate_metrics(patch, solved, "q0", ("q1",), true, total=False)["coherent"] < 1e-12


@pytest.mark.parametrize("levels", [2, 3])
def test_coherence_floor_and_total_match_amplitude_damping_and_dephasing(levels):
    """The floor is the analytic idle infidelity, and the total adds it to the coherent error."""
    t1, t2 = 30e3, 25e3
    device = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=levels, label="q", T1=t1, T2=t2)
    chip = Chip([device], frame="rotating")
    chip.wire(ChargeDrive(device, label="xy"))
    processor = Processor(chip)
    knobs = GateKnobs(_design_amplitude(chip, "q", "xy"), 0.0 if levels == 2 else 0.3, processor.frequencies()["q"])
    metrics = processor.oracle("q", knobs)
    duration = processor.duration
    floor = 1.0 - (0.5 + (2.0 * math.exp(-duration / t2) + math.exp(-duration / t1)) / 6.0)
    assert metrics["coherence_floor"] == pytest.approx(floor, rel=1e-9)
    assert abs(metrics["total"] - metrics["coherent"] - floor) < 1e-6


def test_signal_chain_matches_a_whole_chip_solve_of_the_programmed_tones():
    """Gains, crosstalk and a cancellation tone act on the patch as quchip's signal chain acts on the chip."""
    devices = [DuffingTransmon(freq=f, anharmonicity=-0.3, levels=3, label=f"q{i}") for i, f in enumerate((5.0, 5.02))]
    chip = Chip(devices, frame="rotating")
    beta = np.array([[1.0, 0.08], [0.05, 1.0]])
    theta = np.array([[0.0, -0.4], [0.9, 0.0]])
    chip.wire(*[ChargeDrive(d, label=f"xy{i}") for i, d in enumerate(devices)],
              signal_chain=[Gain("xy0", 0.93), Gain("xy1", 1.07),
                            CrosstalkMatrix(("xy0", "xy1"), beta, theta, np.zeros((2, 2)))])
    processor = Processor(chip, substeps=1, options=TIGHT)
    knobs = GateKnobs(0.0125, 0.2, processor.frequencies()["q0"], {"xy1": 0.03 * np.exp(1.3j)})
    evolution = processor.evolution(("q0", "q1"), {"sx": ("q0", knobs)}, dissipation=False)
    evolution.apply(Pulse("sx"))
    whole = Patch(chip, 3, TIGHT)
    psi = _programmed_gate(whole.chip, knobs, "xy0") @ whole.vectors[:, whole.label_index({})]
    reference = np.outer(psi, psi.conj())
    assert whole.populations(reference, ["q1"])[1] > 1e-3
    assert _trace_distance(evolution.rho, reference) < 1e-8


@pytest.mark.parametrize(("size", "seed", "grows"), [
    (4, 0, True),
    pytest.param(5, 1, True, marks=pytest.mark.validation),
    pytest.param(5, 3, False, marks=pytest.mark.validation),
])
def test_patch_gate_matches_a_whole_chip_solve(size, seed, grows):
    """On fixed-coupling lines, the patch gate's error equals a whole-chip solve's to 1e-6.

    The first two chips have a device three hops from a patch device and within 1 MHz of it, whose mixing the
    gate changes because the coupling path runs through the gate qubit; the patch must take that device in.
    """
    priors = DevicePriors(t1=None, readout=False, crosstalk=(-30.0, -20.0))
    chip, _ = random_chip("line", size, priors=priors, rng=seed)
    qubit = "q1" if size == 4 else "q2"
    processor = Processor(chip, options=TIGHT)
    true = processor.frequencies()
    line = processor.lines[qubit]
    knobs = GateKnobs(_design_amplitude(chip, qubit, line) / abs(processor.transfer(line)[line]), 0.3, true[qubit])
    oracle = processor.oracle(qubit, knobs, total=False)
    assert (len(oracle["patch"]) > 3) == grows
    whole = Patch(chip, 3, TIGHT)
    solved = SolvedSegment(processor.segment(qubit, knobs, whole.devices), [_programmed_gate(whole.chip, knobs, line)])
    reference = gate_metrics(whole, solved, qubit, processor.neighbours(qubit), dict(true), true_frequencies=true,
                             total=False)
    assert oracle["coherent"] > 1e-5
    assert abs(oracle["coherent"] - reference["coherent"]) < 1e-6
    if grows:
        local = Processor(chip, options=TIGHT, max_devices=3).oracle(qubit, knobs, total=False)
        assert local["dropped_leak"] > 1e-5 and abs(local["coherent"] - reference["coherent"]) > 1e-5


def test_large_patches_apply_sparse_channels_like_the_dense_path(monkeypatch):
    """A four-device patch uses the sparse Taylor channel, which equals expm and the dense pulse path."""
    chip, _ = random_chip("line", 4, priors=DevicePriors(readout=False, crosstalk=(-30.0, -20.0)), rng=1)
    processor = Processor(chip)
    patch = processor.patch(("q0", "q1", "q2", "q3"))
    assert patch.size ** 2 > engine._DENSE_CHANNEL_LIMIT
    rng = np.random.default_rng(0)
    a = rng.normal(size=(patch.size, patch.size)) + 1j * rng.normal(size=(patch.size, patch.size))
    rho = a @ a.conj().T / np.trace(a @ a.conj().T)
    reference = (sla.expm(patch.generator.toarray() * 10.0) @ rho.reshape(-1)).reshape(rho.shape)
    assert np.abs(patch.channel(rho, 10.0) - reference).max() < 1e-14
    solved = processor.solve("q1", GateKnobs(0.0125, 0.25, processor.frequencies()["q1"], {"xy0": 0.02 + 0.01j}),
                             patch.devices)
    sparse = patch.pulse(rho, solved, 123.0, 0.7)
    monkeypatch.setattr(engine, "_DENSE_CHANNEL_LIMIT", 10 ** 6)
    assert np.abs(patch.pulse(rho, solved, 123.0, 0.7) - sparse).max() < 1e-14


def test_oracle_rotation_error_matches_two_level_limit():
    """A two-level qubit's coherent error is (2/3) sin^2(pi epsilon / 4) for a relative amplitude error."""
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


def test_coherence_floor_does_not_depend_on_the_settings():
    """The floor is an idle against the static evolution in the true frame; a detuned frame is not decoherence."""
    chip = _pair_chip()
    processor = Processor(chip)
    frequency = processor.frequencies()["q0"]
    design = float(chip.rotation_amplitude("q0", "xy0", GaussianDRAG(duration=40.0, sigmas=3.0, amplitude=1.0),
                                           math.pi / 2))
    floors, totals = [], []
    for offset, amplitude in ((0.0, design), (1e-3, design), (0.0, 1.05 * design)):
        metrics = processor.oracle("q0", GateKnobs(amplitude, 0.25, frequency + offset))
        floors.append(metrics["coherence_floor"])
        totals.append(metrics["total"])
    assert floors[1] == pytest.approx(floors[0], rel=1e-9) and floors[2] == pytest.approx(floors[0], rel=1e-9)
    assert totals[1] > totals[0] + 5e-3 and totals[2] > totals[0] + 1e-3
    # Two lossy transmons idle for 40 ns: about (2/3) T / T2 of the target, plus its spectator's share.
    assert 1e-4 < floors[0] < 5e-3


def test_amplitude_ladder_recovers_rotation_error_through_the_engine():
    """The amplitude ladder, simulated by the engine, recovers a 0.42 % amplitude error."""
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
    """A cancellation tone equal and opposite to the leak leaves an uncoupled neighbour in its ground state."""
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


@pytest.mark.parametrize(("separation", "frame_offset"), [(0.0213, 0.0), (0.025, 0.001)])
def test_victim_train_recovers_the_first_order_leak_at_zero_coupling(separation, frame_offset):
    """The aligned victim train measures the Fourier component of the leaked tone at the neighbour.

    Neither case makes the per-gate alignment ``2 pi (f_frame - f_v) T`` a multiple of ``2 pi``, so a wrong sign
    or a missing alignment rotation spoils the longer trains; the second case also fails an alignment taken
    from the gate qubit's true frequency rather than its frame frequency.
    """
    devices = [DuffingTransmon(freq=f, anharmonicity=-0.3, levels=3, label=f"q{i}")
               for i, f in enumerate((5.0, 5.0 + separation))]
    chip = Chip(devices, frame="rotating")
    beta = np.array([[1.0, 0.0], [0.1, 1.0]])
    theta = np.array([[0.0, 0.0], [0.4, 0.0]])
    chip.wire(*[ChargeDrive(d, label=f"xy{i}") for i, d in enumerate(devices)],
              signal_chain=[CrosstalkMatrix(("xy0", "xy1"), beta, theta, np.zeros((2, 2)))])
    processor = Processor(chip, substeps=1, options=TIGHT)
    f1 = processor.frequencies()["q1"]
    frame = processor.frequencies()["q0"] + frame_offset
    assert abs(math.remainder((frame - f1) * processor.duration, 1.0)) > 0.03
    times = np.linspace(0.0, processor.duration, 8001)
    shape = np.real(GaussianDRAG(duration=processor.duration, sigmas=processor.sigmas, amplitude=1.0).sample(times))
    resonant = np.trapezoid(shape, times)
    offset = abs(np.trapezoid(shape * np.exp(2j * math.pi * (f1 - frame) * times), times))

    # Rotation angle per unit of envelope area, from a weak resonant pulse on q1 alone.
    weak = 2e-4
    evolution = processor.evolution(("q1",), {"sx": ("q1", GateKnobs(weak, 0.0, f1))}, dissipation=False)
    evolution.apply(Pulse("sx"))
    rate = 2 * math.asin(math.sqrt(evolution.patch.populations(evolution.rho, ["q1"])[1])) / (weak * resonant)

    knobs = GateKnobs(0.0125, 0.0, frame)
    leaked = abs(processor.delivered("q0", knobs)["xy1"])
    expected = rate * leaked * offset
    prep = GateKnobs(math.pi / 2 / (rate * resonant), 0.0, f1)
    plan = ExperimentPlan(amplitude=(), drag=(), ramsey=(), victims=True, victim_gates=(1, 4, 8), shots=0)
    signal = run_experiments(processor, "q0", knobs, plan, np.random.default_rng(0), victims=["q1"],
                             victim_knobs={"q1": prep})["victim:q1"]
    assert 0.05 < expected < 0.2
    assert signal[0] == pytest.approx(1.0, abs=2e-3)  # reference pair: two preparations make a pi pulse
    rows = signal[1:].reshape(-1, 2)
    for count, row in zip(plan.victim_gates, rows):
        assert math.asin(math.hypot(*row)) / count == pytest.approx(expected, rel=3e-3)
        # The aligned trains add the leaked rotations about one axis; the leaked tone's Stark shift turns it by
        # about 1 mrad per gate, while a wrong alignment turns it by about 1 rad per gate.
        assert abs(math.remainder(np.angle(complex(*row)) - np.angle(complex(*rows[0])), 2 * math.pi)) < 0.02
    assert abs(fit_victim(signal, plan.victim_gates)) == pytest.approx(expected, rel=3e-3)


@pytest.mark.parametrize(("detuning", "seed", "qubit"), [((0.015, 0.03), 4, "q2"), ((0.012, 0.03), 3, "q0")])
def test_patch_renormalization_restores_full_chip_frequencies(detuning, seed, qubit):
    """The second chip has a pair 3 MHz apart with a 3.2 MHz coupling, which mixes the pair strongly."""
    from quchip.rl.chips import DevicePriors

    priors = DevicePriors(frequencies=(5.0, 5.02, 5.04), neighbour_detuning=detuning, coupling=(0.002, 0.004),
                          t1=None, readout=False)
    chip, nominal = random_chip("line", 5, priors=priors, centres=(2,), rng=seed)
    processor = Processor(chip)
    full = chip.with_space(ExcitationCutoff(1))
    patch = processor.patch(processor.neighbours(qubit) + (qubit,))
    single = patch.chip.with_space(ExcitationCutoff(1))
    for device in patch.devices:
        assert float(single.freq(device)) == pytest.approx(float(full.freq(device)), abs=1e-9)
    # The boundary device loses an outer neighbour, so its bare frequency had to move.
    boundary = patch.devices[-1] if qubit == "q0" else "q1"
    assert abs(float(patch.chip[boundary].freq) - float(chip[boundary].freq)) > 1e-5
    nominal_single = nominal.chip().with_space(ExcitationCutoff(1))
    for label, frequency in nominal.frequencies.items():
        assert float(nominal_single.freq(label)) == pytest.approx(frequency, abs=1e-9)


def test_steady_state_of_an_isolated_lossless_device_is_its_ground_state():
    """A lossless, uncoupled device reached by crosstalk has no unique stationary state of its own."""
    lossy = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3, label="q0", T1=30e3, T2=25e3,
                            thermal_occupation=0.01)
    lossless = DuffingTransmon(freq=5.03, anharmonicity=-0.3, levels=3, label="q1")
    chip = Chip([lossy, lossless], frame="rotating")
    beta = np.array([[1.0, 0.0], [0.05, 1.0]])
    chip.wire(ChargeDrive(lossy, label="xy0"), ChargeDrive(lossless, label="xy1"),
              signal_chain=[CrosstalkMatrix(("xy0", "xy1"), beta, np.zeros((2, 2)), np.zeros((2, 2)))])
    processor = Processor(chip)
    knobs = GateKnobs(0.0125, 0.25, processor.frequencies()["q0"])
    assert processor.patch_devices("q0", [("q0", knobs)]) == ("q0", "q1")
    pair = processor.patch(("q0", "q1"))
    rho = pair.steady_state()
    alone = processor.patch(("q0",))
    assert np.trace(rho).real == pytest.approx(1.0, abs=1e-12)
    assert np.linalg.eigvalsh(rho).min() > -1e-12
    assert pair.populations(rho, ["q1"]) == pytest.approx([1.0, 0.0, 0.0], abs=1e-12)
    assert pair.populations(rho, ["q0"]) == pytest.approx(alone.populations(alone.steady_state(), ["q0"]), abs=1e-10)


@pytest.mark.validation
def test_excitation_cutoff_three_agrees_with_four():
    """Raising the excitation cutoff from three to four changes the coherent error by under 10 %."""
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
    """The default solver tolerance gives the coherent error to 1e-8, far below the reward floor of 1e-6."""
    chip, _ = random_chip("line", 3, rng=3)
    knobs = None
    values = []
    for options in (None, {"method": "vern9", "rtol": 1e-12, "atol": 1e-14}):
        processor = Processor(chip, options=options)
        knobs = knobs or GateKnobs(0.0149, 0.25, processor.frequencies()["q1"])
        values.append(processor.oracle("q1", knobs, total=False)["coherent"])
    assert values[0] > 1e-5
    assert abs(values[0] - values[1]) < 1e-8


@pytest.mark.validation
def test_estimated_error_ranks_like_the_oracle_on_isolated_qubits():
    """Over settings scattered around the optimum, the floored estimated error ranks like the true error."""
    pytest.importorskip("gymnasium", minversion="1.0")
    from scipy.stats import spearmanr

    from quchip.rl import CalibrationEnv, estimate, estimated_error

    env = CalibrationEnv("SX-Isolated", calibrated_start=True, miscalibration=(0.0, 0.0))
    task = env.task
    rng = np.random.default_rng(0)
    oracle, estimated = [], []
    for device in range(4):
        env.reset(seed=50 + device, options={"split": "test"})
        processor, nominal, ideal = env.processor, env.nominal, env.gate_knobs("q0")
        for _ in range(15):
            scale = 10 ** rng.uniform(-2.5, 0)
            offset = rng.normal(0, 1, 3) * np.array([0.03, 0.5, 2e-4 * scale]) * scale
            knobs = GateKnobs(ideal.amplitude * (1 + offset[0]), ideal.drag + offset[1], ideal.frequency + offset[2])
            signals = run_experiments(processor, "q0", knobs, task.plan, rng)
            est = estimate(signals, task.plan, contrast=nominal.contrast("q0"),
                           decay=nominal.decay("q0", task.duration))
            oracle.append(processor.oracle("q0", knobs, total=False, reference_time=task.reference_time)["error"])
            estimated.append(estimated_error(est, reference_time=task.reference_time, spectators=0))
    # Both are floored at the measured floor, as the reward floors them; 256 shots resolve no smaller error.
    floored = [np.maximum(values, task.measured_floor) for values in (oracle, estimated)]
    assert np.mean(np.array(oracle) > task.measured_floor) > 0.3
    assert spearmanr(*floored).correlation > 0.9
