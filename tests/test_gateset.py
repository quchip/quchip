"""Gate sets: ideals and rules, knobs, the calibration residual, the cache, and circuits."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import pickle
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import expm

from quchip import (
    Capacitive,
    ChargeDrive,
    Chip,
    CrossKerr,
    DuffingTransmon,
    Exact,
    FluxDrive,
    Gaussian,
    GaussianDRAG,
    GaussianEdge,
    QuantumSequence,
    Qubit,
    AutoChoiceWarning,
    AccuracyWarning,
    Resonator,
    Square,
    analyze_cr_susceptibility,
)
from quchip.control.signal import SignalTransform
from quchip.declarative import DeviceModel
from quchip.declarative.parameters import parameter, setting
from quchip.gateset import CircuitRun, Knob, NativeGate, PulseGateSet, Seed, cross_resonance, drag_sx
from quchip.gateset.cache import covariance, split_pieces
from quchip.gateset.calibration import _Residual, average_fidelity, error_generator
from quchip.gateset.gateset import _chip_fingerprint
from quchip.gateset.ideals import FALLBACK_RULES, IDEALS, PAULIS, RULES, embed, ideal_unitary
from quchip.gateset.native import ResolvedKnob, bind_pulses, resolve_knob
from quchip.gateset.blocks import project_computational


def two_transmons(df: float = 0.2, approximation=None, g: float = 0.003, **noise):
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q0", **noise)
    q1 = DuffingTransmon(freq=5.0 + df, anharmonicity=-0.33, levels=3, label="q1", **noise)
    extra = {} if approximation is None else {"approximation": approximation}
    chip = Chip([q0, q1], couplings=[Capacitive(q0, q1, g=g, label="J")], **extra)
    chip.wire(ChargeDrive(q0, label="xy0"), ChargeDrive(q1, label="xy1"))
    return chip


def three_transmons(bus: bool = False):
    """Return transmons at 5.0, 5.1, and 5.2 GHz in a chain with g = 3 MHz, or each on a 6.2 GHz bus with g = 60 MHz."""
    qubits = [DuffingTransmon(freq=5.0 + 0.1 * i, anharmonicity=-0.33, levels=3, label=f"q{i}") for i in range(3)]
    if bus:
        resonator = Resonator(freq=6.2, levels=3, label="bus")
        chip = Chip([*qubits, resonator],
                    couplings=[Capacitive(q, resonator, g=0.06, label=f"g{i}") for i, q in enumerate(qubits)])
    else:
        chip = Chip(qubits, couplings=[Capacitive(qubits[0], qubits[1], g=0.003, label="J01"),
                                       Capacitive(qubits[1], qubits[2], g=0.003, label="J12")])
    chip.wire(*(ChargeDrive(q, label=f"xy{i}") for i, q in enumerate(qubits)))
    return chip


def cr_turns(chip, area):
    """Return the IX and ZX turns per half of q0 -> q1 tone amplitudes, and the target line's elements t0 and t1."""
    response = analyze_cr_susceptibility(chip, "q0", "q1", drive="xy0")
    line = next(item for item in chip.control_equipment.lines if item.label == "xy1")
    q0, q1 = chip.device_map["q0"], chip.device_map["q1"]
    t0 = complex(chip.drive_matrix_elements(({}, {q1: 1}), drives=[line])[line])
    t1 = complex(chip.drive_matrix_elements(({q0: 1}, {q0: 1, q1: 1}), drives=[line])[line])

    def turns(values):
        cr = values["cr_amplitude"] * np.exp(1j * values["cr_phase"])
        tone = values["cancel_amplitude"] * np.exp(1j * values["cancel_phase"])
        return ((response.IX_per_amplitude * cr + (t0 + t1) / 2 * tone) * area,
                (response.ZX_per_amplitude * cr + (t0 - t1) / 2 * tone) * area)

    return turns, t0, t1


def one_qubit_set():
    """Return a two-level qubit and a gate set with a square SX that starts 20% short and an X of two SX."""
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=2, label="q")
    chip = Chip([qubit])
    chip.wire(ChargeDrive(qubit, label="xy"))
    element = complex(chip.drive_matrix_elements("q")["xy"])
    seq = QuantumSequence(chip)
    pulse = seq.schedule("xy", envelope=Square(duration=2.0, amplitude=0.1 / abs(element)), freq=chip.freq("q"),
                         phase=-float(np.angle(element)))
    gateset = PulseGateSet(chip, ["q"])
    gateset.add(NativeGate("SX", ("q",), seq, knobs={"amplitude": Knob(pulse, "amplitude")}, free_z=("q",)))

    def build(gateset):
        twice = QuantumSequence(chip)
        twice.extend(gateset.schedule([("SX", "q"), ("SX", "q")]))
        return twice, {}

    gateset.add(NativeGate.composite("X", ("q",), build, free_z=("q",)))
    return qubit, gateset


def same_up_to_phase(left, right):
    overlap = np.trace(np.asarray(right).conj().T @ np.asarray(left))
    return np.abs(left - np.exp(1j * np.angle(overlap)) * right).max()


@pytest.mark.unit
@pytest.mark.parametrize("name, rule", [*sorted(RULES.items()), *sorted(FALLBACK_RULES.items())])
def test_built_in_rules_reproduce_their_ideals(name, rule):
    """Each built-in expansion and fallback multiplies out to its ideal up to a global phase."""
    count, expansion = rule
    params = (0.7,) if name in ("RX", "RY") else ()
    natives = {"SX": IDEALS["SX"], "ZX90": IDEALS["ZX90"]}

    def unitary(body, n):
        result = np.eye(2 ** n, dtype=complex)
        for item in body:
            gate, slots, *rest = item
            slots = slots if isinstance(slots, tuple) else (slots,)
            if gate == "RZ":
                matrix = ideal_unitary("RZ", rest)
            elif gate in natives:
                matrix = natives[gate]
            else:
                sub_count, sub = RULES[gate]
                matrix = unitary(sub(*rest), sub_count)
            result = embed(matrix, list(slots), n) @ result
        return result

    expected = ideal_unitary(name, params)
    assert same_up_to_phase(unitary(expansion(*params), count), expected) < 1e-12


@pytest.mark.unit
def test_embedding_follows_the_first_qubit_most_significant_order():
    """A gate on qubits (2, 0) of three acts like the matching permuted Kronecker product."""
    cx = IDEALS["CX"]
    x = IDEALS["X"]
    projector = [np.diag([1.0, 0.0]), np.diag([0.0, 1.0])]
    expected = np.kron(np.kron(np.eye(2), np.eye(2)), projector[0]) + np.kron(np.kron(x, np.eye(2)), projector[1])
    assert np.allclose(embed(cx, [2, 0], 3), expected)
    with pytest.raises(ValueError, match="not unitary"):
        ideal_unitary(np.array([[1.0, 1.0], [0.0, 1.0]]))
    with pytest.raises(KeyError, match="No registered ideal"):
        ideal_unitary("FOO")


@pytest.mark.unit
def test_residual_norm_is_the_pedersen_infidelity_plus_a_phase_term():
    """|r|² = 1 - F_avg + (d - |Tr M|)² / (d (d + 1)) at γ = arg Tr M, with leakage."""
    rng = np.random.default_rng(7)
    ideal = IDEALS["CX"]
    generator = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    generator = 1e-2 * (generator + generator.conj().T)
    full = expm(-1j * generator)
    embedded = np.zeros((6, 4), dtype=complex)
    embedded[:4, :4] = ideal
    image = full @ embedded
    block, leaked = image[:4], np.vstack([np.zeros((4, 4)), image[4:]])
    knob = ResolvedKnob("x", (("pulse.0.amplitude", 1.0),), (0.0,), 0.0, 1.0, -np.inf, np.inf)
    residual = _Residual(lambda x: (block, leaked, 0.0), ideal, np.zeros((4, 0)), [knob])
    product = ideal.conj().T @ block
    gamma = float(np.angle(np.trace(product)))
    r = residual(np.array([0.0, gamma]))
    expected = 1 - average_fidelity(block, ideal) + (4 - abs(np.trace(product))) ** 2 / 20
    assert abs(float(r @ r) - expected) < 1e-14
    assert np.sum(np.abs(leaked) ** 2) > 1e-5


@pytest.mark.unit
def test_error_generator_and_distance_of_a_known_over_rotation():
    """An SX over-rotated by ε about X has generator coefficient ε/2 on X and distance sin(ε/2)."""
    epsilon = 3e-3
    over = expm(-0.5j * epsilon * IDEALS["X"])
    generator, distance = error_generator(over @ IDEALS["SX"], IDEALS["SX"])
    assert abs(generator["X"] - epsilon / 2) < 1e-12
    assert abs(generator["Y"]) < 1e-12 and abs(generator["Z"]) < 1e-12
    assert abs(distance - np.sin(epsilon / 2)) < 1e-12
    assert abs(1 - average_fidelity(over @ IDEALS["SX"], IDEALS["SX"]) - (2 / 3) * np.sin(epsilon / 2) ** 2) < 1e-15


@pytest.mark.unit
def test_error_generator_puts_the_error_after_the_ideal_gate():
    """A Z error after SX reads as Z, and as Y before the gate; the two readings differ by the ideal."""
    epsilon = 3e-3
    block = expm(-0.5j * epsilon * IDEALS["Z"]) @ IDEALS["SX"]
    after, _ = error_generator(block, IDEALS["SX"])
    before, _ = error_generator(IDEALS["SX"].conj().T @ block, np.eye(2))
    assert after["Z"] == pytest.approx(epsilon / 2, abs=1e-12) and abs(after["Y"]) < 1e-12
    assert before["Y"] == pytest.approx(epsilon / 2, abs=1e-12) and abs(before["Z"]) < 1e-12
    hermitian = np.random.default_rng(3).normal(size=(4, 4, 2)) @ np.array([1.0, 1.0j])
    block = expm(-1e-2j * (hermitian + hermitian.conj().T)) @ IDEALS["CX"]
    after, distance = error_generator(block, IDEALS["CX"])
    before, same = error_generator(IDEALS["CX"].conj().T @ block, np.eye(4))

    def matrix(components):
        return sum(value * np.kron(PAULIS[name[0]], PAULIS[name[1]]) for name, value in components.items())

    assert np.abs(matrix(after) - IDEALS["CX"] @ matrix(before) @ IDEALS["CX"].conj().T).max() < 1e-12
    assert distance == pytest.approx(same, abs=1e-14)


@pytest.mark.unit
def test_zero_idle_adds_nothing():
    """IDLE(0), which qutip-qip allows, adds no delay; a negative IDLE still raises."""
    gateset = PulseGateSet(two_transmons(), ["q0", "q1"])
    assert gateset.schedule([("IDLE", "q0", 0.0), ("RZ", "q0", 0.3)]).total_duration == 0.0
    with pytest.raises(ValueError, match="must be > 0"):
        gateset.schedule([("IDLE", "q0", -1.0)])


@pytest.mark.unit
def test_knobs_resolve_handles_paths_and_ties():
    """Handles after a leading vz resolve to their pulse number; ties move every value by its factor."""
    chip = two_transmons()
    seq = QuantumSequence(chip)
    seq.vz("q0", 0.1)
    first = seq.schedule("xy0", envelope=GaussianDRAG(duration=20.0, sigmas=4.0, amplitude=0.04, beta=0.2),
                         freq=5.0)
    second = seq.schedule("xy0", envelope=Gaussian(duration=20.0, amplitude=0.04), freq=5.0, phase=np.pi)
    amplitude = resolve_knob("amplitude", Knob(first, "amplitude"), seq)
    assert amplitude.targets == (("pulse.0.amplitude", 1.0),)
    assert amplitude.scale == pytest.approx(0.04) and amplitude.lower == -np.inf
    detuning = resolve_knob("detuning", Knob(first, "detuning"), seq)
    assert detuning.initial == 0.0 and detuning.scale == 1e-3
    duration = resolve_knob("duration", Knob("pulse.0.duration"), seq)
    assert duration.lower == 0.0 and duration.scale == 20.0
    tie = resolve_knob("phase", Knob([((first, "phase"), 1.0), ((second, "phase"), -1.0)]), seq)
    bound = bind_pulses(seq, tie.bindings(0.3))
    assert bound._chip is chip
    assert bound.parameters["pulse.0.phase"] == pytest.approx(0.3)
    assert bound.parameters["pulse.1.phase"] == pytest.approx(np.pi - 0.3)
    with pytest.raises(ValueError, match="pulse fields"):
        resolve_knob("g", Knob("J.g"), seq)
    with pytest.raises(KeyError, match="Pulse paths"):
        resolve_knob("x", Knob("pulse.2.amplitude"), seq)
    other = QuantumSequence(chip)
    with pytest.raises(ValueError, match="another sequence"):
        resolve_knob("x", Knob(first, "amplitude"), other)
    seq.schedule("xy0", envelope=Gaussian(duration=10.0, amplitude=0.01), freq=5.0)
    seq._entries.insert(0, seq._entries.pop())
    with pytest.raises(RuntimeError, match="no longer matches"):
        resolve_knob("x", Knob(first, "amplitude"), seq)


@pytest.mark.unit
def test_gate_set_validates_natives_and_instructions():
    """Templates stay on the chip, in the window, and in gate-qubit frames; unknown gates raise."""
    chip = two_transmons()
    gateset = PulseGateSet(chip, ["q0", "q1"])
    gateset.add(drag_sx(chip, "q0"))
    assert set(drag_sx(chip, "q1", detuning=True).knobs) == {"amplitude", "beta", "detuning"}
    with pytest.raises(ValueError, match="already has"):
        gateset.add(drag_sx(chip, "q0"))
    foreign = QuantumSequence(chip)
    foreign.schedule("xy0", envelope=Gaussian(duration=20.0, amplitude=0.04), freq=5.2, frame="q1")
    with pytest.raises(ValueError, match="frame"):
        gateset.add(NativeGate("Y90", ("q0",), foreign, ideal=IDEALS["SX"]))
    late = QuantumSequence(chip)
    late.schedule("xy1", envelope=Gaussian(duration=20.0, amplitude=0.04), freq=5.2)
    with pytest.raises(ValueError, match="outside"):
        gateset.add(NativeGate("SX", ("q1",), late, duration=10.0))
    with pytest.raises(ValueError, match="acts on 2 qubits"):
        NativeGate("CX", ("q0",), late)
    with pytest.raises(ValueError, match="free_z"):
        NativeGate("SX", ("q1",), late, free_z=("q0",))
    with pytest.raises(ValueError, match=r"cr_duration names pairs that are not in pairs: \[\('q1', 'q0'\)\]"):
        PulseGateSet.standard(chip, ["q0", "q1"], pairs=[("q0", "q1")], cr_duration={("q1", "q0"): 400.0})
    with pytest.raises(KeyError, match="No native or rule"):
        gateset._expand([("ZX90", ("q0", "q1"))])
    # Without a ZX90 in either direction, the CX fallback does not loop back to itself.
    with pytest.raises(KeyError, match="No native or rule gives CX"):
        gateset._expand([("CX", ("q1", "q0"))])
    cr = QuantumSequence(chip)
    cr.schedule("xy0", envelope=Gaussian(duration=20.0, amplitude=0.04), freq=chip.freq("q1"), frame="q1")
    gateset.add(NativeGate("ZX90", ("q0", "q1"), cr, ideal="ZX90"))
    gateset.add(drag_sx(chip, "q1"))
    assert ("native", ("ZX90", ("q0", "q1"))) in gateset._expand([("CX", ("q1", "q0"))])
    expanded = gateset._expand([("H", "q0"), ("RZ", "q0", 0.2), ("IDLE", "q0", 5.0)])
    assert [item[0] for item in expanded] == ["RZ", "native", "RZ", "RZ", "IDLE"]
    assert np.allclose(gateset.ideal([("RZ", "q1", 0.4)]), np.kron(np.eye(2), ideal_unitary("RZ", (0.4,))))


@pytest.mark.unit
def test_covariance_check_is_structural():
    """Placement reuse needs one carrier per piece, terms that turn as their charge requires, and RWA statics."""
    from quchip.control.signal import AnalyticSignal, Delay, Gain, SignalTransform
    from quchip.dynamics.problem import build_solve_problem
    from quchip.declarative import signals as sg
    from quchip.gateset.cache import (Delivered, DeliveredTerm, _harmonics, _Phase, _reached, lower_pulse,
                                      model_check, signal_check)

    chip = two_transmons()
    seq = QuantumSequence(chip)
    seq.schedule("xy0", envelope=Gaussian(duration=20.0, amplitude=0.04), freq=chip.freq("q0"), detuning=0.002)
    seq.schedule("xy1", envelope=Gaussian(duration=20.0, amplitude=0.04), freq=chip.freq("q1"))
    ops = list(seq.scheduled_ops)
    delivered = [lower_pulse(chip, op) for op in ops]
    assert [item.support for item in delivered] == [(0.0, 20.0), (0.0, 20.0)]
    assert split_pieces([item.support for item in delivered]) == [(0.0, 20.0, [0, 1])]
    assert covariance(ops, delivered, [0, 1])[0] is False
    assert covariance(ops, delivered, [0]) == (True, "", chip.freq("q0"), "q0")
    assert sorted(next(iter(term.charges)) for term in delivered[0].terms) == [-1, 1]
    assert all(term.follows_phase for term in delivered[0].terms)

    # At zero delivered frequency both sidebands of a flux pulse sit at 0 GHz, and the phase sets the field.
    qubit = DuffingTransmon(freq=0.1, anharmonicity=-0.3, levels=2, label="q")
    flux = Chip([qubit])
    flux.wire(FluxDrive(qubit, label="z"))

    def flux_pulse(chip, phase):
        pulse = QuantumSequence(chip)
        pulse.schedule("z", envelope=Square(duration=2.0, amplitude=0.125), freq=0.1, detuning=-0.1, phase=phase,
                       frame="q")
        return pulse

    fields = [np.asarray(flux_pulse(flux, phase).propagator(frame="lab", dissipation=False).matrix)
              for phase in (0.0, np.pi / 2)]
    assert np.abs(fields[0] - fields[1]).max() > 1.0
    # Its two harmonics fail at every initial phase.
    for phase in (0.0, -0.5, np.pi / 2):
        zero = list(flux_pulse(flux, phase).scheduled_ops)
        covariant, reason, _, _ = covariance(zero, [lower_pulse(flux, zero[0])], [0])
        assert not covariant and "cannot show that a charge-0 term of the pulse on 'z' stays the same" in reason

    # The same field with the phase folded into a scale factor, E(t) cos φ, also fails, including at φ = -π/4099,
    # where cos φ is equal before and after a turn by 2π/4099.
    class FoldedFlux(FluxDrive):
        def signal(self, pulse, target):
            local = sg.Window(sg.EnvelopeRef(pulse.envelope), 0.0, pulse.envelope.duration)
            return AnalyticSignal(program=sg.Scale(sg.Shift(local, pulse.start_time), np.cos(pulse.phase_offset)))

    folded = Chip([qubit])
    folded.wire(FoldedFlux(qubit, label="z"))
    for phase in (0.0, -np.pi / 4099, np.pi / 2):
        assert np.allclose(flux_pulse(folded, phase).propagator(frame="lab", dissipation=False).matrix,
                           flux_pulse(flux, phase).propagator(frame="lab", dissipation=False).matrix, atol=1e-8)
        zero = list(flux_pulse(folded, phase).scheduled_ops)
        result = lower_pulse(folded, zero[0])
        assert not any(term.follows_phase for term in result.terms)
        covariant, reason, _, _ = covariance(zero, [result], [0])
        assert not covariant and "FoldedFlux.signal()" in reason

    # A transform that folds each polar scale into a complex scale factor leaves the field unchanged, but the gate
    # set can no longer follow the phase, so a charge pulse that passes without it fails with it.
    def fold(node):
        node = node.rebuild_children(fold)
        if isinstance(node, sg.PolarScale):
            return sg.Scale(node.child, node.amplitude * np.exp(1j * node.theta))
        return node

    class FoldPhase(SignalTransform):
        linear_time_invariant = True

        def apply(self, signals):
            return {key: type(s)(program=fold(s.program), carrier=s.carrier, phase_reference=s.phase_reference)
                    for key, s in signals.items()}

    for chain, passes in (([], True), ([FoldPhase()], False)):
        single = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q")
        wired = Chip([single])
        wired.wire(ChargeDrive(single, label="xy"), signal_chain=chain)
        pulse = QuantumSequence(wired)
        pulse.schedule("xy", envelope=Gaussian(duration=20.0, amplitude=0.04), freq=5.0, phase=-np.pi / 4099)
        charge = list(pulse.scheduled_ops)
        covariant, reason, _, _ = covariance(charge, [lower_pulse(wired, charge[0])], [0])
        assert covariant is passes and (passes or "cannot show that a charge-" in reason)

    # A transform that doubles the field when the pulse phase is 0 makes the field depend on the phase value, not
    # only on a turn. The check fails already at phase 0.3, where nothing doubles.
    class PhaseBranch(SignalTransform):
        linear_time_invariant = True

        def apply(self, signals):
            return {key: type(s)(program=sg.Scale(s.program, 2.0 if s.program.children[0].theta == 0 else 1.0),
                                 carrier=s.carrier, phase_reference=s.phase_reference)
                    for key, s in signals.items()}

    single = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q")
    branching = Chip([single])
    branching.wire(ChargeDrive(single, label="xy"), signal_chain=[PhaseBranch()])

    def branch_pulse(phase):
        pulse = QuantumSequence(branching)
        pulse.schedule("xy", envelope=Gaussian(duration=20.0, amplitude=0.02), freq=5.0, phase=phase)
        return pulse

    # Conjugation by exp(iθN) keeps every |U_ij|, so no placement maps the gate at 0.3 to the gate at 0.
    magnitudes = [np.abs(np.asarray(branch_pulse(phase).propagator(frame="lab", dissipation=False).matrix))
                  for phase in (0.3, 0.0)]
    assert np.abs(magnitudes[0] - magnitudes[1]).max() > 0.1
    turned = list(branch_pulse(0.3).scheduled_ops)
    covariant, reason, _, _ = covariance(turned, [lower_pulse(branching, turned[0])], [0])
    assert not covariant and "cannot show that a charge-" in reason

    # Harmonics come from structure, not from values: |s|^2 + (|s|^2 - 1) Re s has harmonics -1, 0, 1 at every
    # amplitude, although at unit amplitude it does not change with the phase; |s|^2 alone has only 0.
    def nonlinear(theta, amplitude):
        s = sg.PolarScale(sg.EnvelopeRef(Square(duration=2.0, amplitude=amplitude)), 1.0, theta)
        power = sg.Multiply((s, sg.Conjugate(s)))
        return power, sg.Add((power, sg.Multiply((sg.Add((power, sg.Constant(-1.0 + 0j))), sg.RealPart(s)))))

    stand_in = _Phase()
    for amplitude in (1.0, 0.125):
        (power, mixed), (power_probed, mixed_probed) = nonlinear(0.3, amplitude), nonlinear(stand_in, amplitude)
        assert _harmonics(power, power_probed, 0.3) == {0}
        assert _harmonics(mixed, mixed_probed, 0.3) == {-1, 0, 1}
    square = sg.SignalPower(sg.PolarScale(sg.Constant(1.0 + 0j), 1.0, 0.3), 2)
    assert _harmonics(square, sg.SignalPower(sg.PolarScale(sg.Constant(1.0 + 0j), 1.0, stand_in), 2), 0.3) == {2}
    # The stand-in must sit where the phase sits.
    assert _harmonics(square, sg.SignalPower(sg.PolarScale(sg.Constant(1.0 + 0j), 1.0, stand_in), 2), 0.4) is None

    pulses = QuantumSequence(chip)
    pulses.schedule("xy0", envelope=Gaussian(duration=20.0, amplitude=0.0), freq=5.0)
    pulses.schedule("xy0", envelope=Gaussian(duration=20.0, amplitude=0.0), freq=5.0, detuning=5.0)
    two = list(pulses.scheduled_ops)
    double = Delivered((0.0, 20.0), (DeliveredTerm(frozenset({2}), ""),))
    stray = Delivered((0.0, 20.0), (DeliveredTerm(frozenset({1}), "", follows_phase=False),))
    quiet = Delivered((0.0, 20.0), ())
    assert covariance(two, [double, quiet], [0, 1])[0] is True
    covariant, reason, _, _ = covariance(two, [quiet, stray], [0, 1])
    assert not covariant and "cannot show that a charge-1 term of the pulse on 'xy0' turns by exp(1iθ)" in reason
    absolute = Delivered((0.0, 20.0), (DeliveredTerm(frozenset({0}), "CoefficientRef"),))
    covariant, reason, _, _ = covariance(two, [absolute, quiet], [0, 1])
    assert not covariant and "CoefficientRef" in reason

    # Placement turns every charge-q term at the piece's carrier: a transverse baseband term next to a carrier
    # pulse fails, and a longitudinal one passes.
    mixed = QuantumSequence(chip)
    mixed.schedule("xy0", envelope=Gaussian(duration=20.0, amplitude=0.0), freq=5.0)
    mixed.schedule("xy1", envelope=Gaussian(duration=20.0, amplitude=0.0), freq=None)
    pair = list(mixed.scheduled_ops)
    transverse = Delivered((0.0, 20.0), (DeliveredTerm(frozenset({1}), ""),))
    longitudinal = Delivered((0.0, 20.0), (DeliveredTerm(frozenset({0}), ""),))
    covariant, reason, _, _ = covariance(pair, [quiet, transverse], [0, 1])
    assert not covariant and "baseband term of the pulse on 'xy1' has charge 1" in reason
    assert covariance(pair, [quiet, longitudinal], [0, 1])[0] is True

    # A term reaches a device unless it acts there as the identity: X on q0 times Z on q2 reaches q2.
    levels = np.array([[a, b] for a in range(2) for b in range(2)])
    x, z = np.array([[0.0, 1.0], [1.0, 0.0]]), np.diag([1.0, -1.0])
    assert _reached(np.kron(x, z), levels).tolist() == [True, True]
    assert _reached(np.kron(x, np.eye(2)), levels).tolist() == [True, False]
    assert _reached(np.kron(np.eye(2), z), levels).tolist() == [False, True]

    # Only transforms that declare themselves linear and time-invariant keep reuse.
    class Clip(SignalTransform):
        def apply(self, signals):
            return signals

    for chain, expected in (([Delay("xy", delta_t=1.0), Gain("xy", factor=0.9)], ""), ([Clip()], "Clip")):
        qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q")
        wired = Chip([qubit])
        wired.wire(ChargeDrive(qubit, label="xy"), signal_chain=chain)
        assert (expected in signal_check(wired)) and (bool(signal_check(wired)) == bool(expected))

    exact = two_transmons(approximation=Exact())
    problem = build_solve_problem(exact, [], np.array([0.0, 1.0]), frame="lab", states="final",
                                  dissipation=False, _product_space=True)
    assert "excitation number" in model_check(problem)
    covariant, reason, _, _ = covariance(ops, delivered, [0], model_check(problem))
    assert not covariant and "excitation number" in reason

@pytest.mark.unit
def test_model_check_reads_the_stored_entries_of_each_term(monkeypatch):
    """The charge check of a gate placement builds no dense matrix, and its charges equal those of the dense matrix."""
    import scipy.sparse as sp

    from quchip.algebra.canonical import CanonicalOperator
    from quchip.cutoff import ExcitationCutoff
    from quchip.gateset.cache import _charges, _entries, model_check
    from quchip.gateset.gateset import _static_problem

    # Two two-level devices: a spectator-dependent diagonal, a mixed charge, the identity, a lowering operator.
    total = np.array([0, 1, 1, 2])
    lower = np.array([[0.0, 1.0], [0.0, 0.0]])
    matrices = [np.diag([0.0, 1.0, 2.0, 5.0]), np.kron(lower, np.eye(2)) + np.kron(np.eye(2), np.diag([0.0, 1.0])),
                np.eye(4), np.kron(np.eye(2), lower) * 1e-13 + np.kron(lower, np.eye(2))]
    for matrix in matrices:
        tolerance = 1e-12 * max(1.0, np.abs(matrix).max())
        rows, cols = np.nonzero(np.abs(matrix) > tolerance)
        expected = frozenset((total[rows] - total[cols]).tolist())
        csr, dia = sp.csr_array(matrix.astype(complex)), sp.dia_array(matrix.astype(complex))
        meta = {"dims": (2, 2), "subsystem_labels": ("a", "b")}
        for operator in (CanonicalOperator.from_dense(matrix.astype(complex), **meta),
                         CanonicalOperator.from_csr(csr.data, csr.indices, csr.indptr, shape=(4, 4), **meta),
                         CanonicalOperator.from_dia(dia.data, dia.offsets, shape=(4, 4), **meta)):
            assert _charges(*_entries(operator), total) == expected
    # |00><01| has charge −1. An exact cancellation removes the transition before the charge check.
    for second, expected in [(1e-20, {-1}), (-1., set())]:
        repeated = CanonicalOperator.from_csr(np.array([1., second]), np.array([1, 1]),
                                              np.array([0, 2, 2, 2, 2]), shape=(4, 4), **meta)
        assert _charges(*_entries(repeated), total) == expected
        assert repeated.to_dense()[0, 1] == 1. + second
    absent = CanonicalOperator.from_dia(np.array([[0., 1., 0., 0.]]), np.array([1]), shape=(4, 4),
                                        support=np.array([[True, False, True, True]]), **meta)
    assert _charges(*_entries(absent), total) == frozenset()

    densified = []
    to_dense = CanonicalOperator.to_dense
    monkeypatch.setattr(CanonicalOperator, "to_dense",
                        lambda self: densified.append(int(np.prod(self.shape))) or to_dense(self))
    resonator = Resonator(freq=7.0, levels=4, label="r")
    for approximation, verdict in ((None, ""), (Exact(), "excitation number")):
        chip = two_transmons(approximation=approximation, T1=20e3)
        chip = Chip([*chip.devices, resonator], couplings=[*chip.couplings, Capacitive(chip.devices[0], resonator,
                                                                                         g=0.05, label="gr")],
                    **({} if approximation is None else {"approximation": approximation}))
        problem = _static_problem(chip.with_space(ExcitationCutoff(max_total=2)), dissipation=True)
        assert (verdict in model_check(problem)) and (bool(model_check(problem)) == bool(verdict))
    assert densified == []


@pytest.mark.unit
@pytest.mark.parametrize("count", [1, 2, 3])
def test_computational_states_look_up_each_clock_frequency_once(monkeypatch, count):
    """The clock frequencies of the computational states call chip.freq once for each qubit and background label."""
    from quchip.gateset.blocks import computational_states
    from quchip.gateset.gateset import _static_problem
    from quchip.results.propagator import solver_levels

    devices = [DuffingTransmon(freq=5.0 + 0.1 * i, anharmonicity=-0.33, levels=2, label=f"q{i}")
               for i in range(count + 1)]
    chip = Chip(devices, couplings=[Capacitive(a, b, g=0.003, label=f"J{i}")
                                    for i, (a, b) in enumerate(zip(devices, devices[1:]))])
    problem = _static_problem(chip)
    levels = solver_levels(problem.engine_result)
    qubits = [f"q{i}" for i in range(count)]
    calls = []
    freq = Chip.freq
    monkeypatch.setattr(Chip, "freq", lambda self, label, *args, **kwargs: calls.append(label) or freq(
        self, label, *args, **kwargs))
    computational_states(problem, qubits, levels, {f"q{count}": 1})
    assert sorted(calls) == [*qubits, f"q{count}"]

@pytest.mark.unit
def test_rotary_seeds_turn_the_target_where_its_zz_with_a_spectator_averages_out():
    """Each rotary seed keeps ZX at π/4 per half and turns the target by N turns, with ∫cos(θ - θ_T/2) dt = 0."""
    from scipy.integrate import cumulative_trapezoid, trapezoid

    from quchip.gateset.builtins import _rotary_turns

    # On a square tone the rotary angle grows linearly, so the integral vanishes at whole turns, also at the limit.
    square = Square(duration=200.0, amplitude=1.0)
    for most, zeros in ((4.5, [1, 2, 3, 4]), (1.02, [1]), (2.01, [1, 2]), (0.9, [])):
        np.testing.assert_allclose(_rotary_turns(square, most), zeros, atol=1e-6)
    chip = three_transmons()
    native = cross_resonance(chip, "q0", "q1", duration=400.0, edge=50.0, rotary=True)
    assert len(native.seeds) >= 6 and all(seed.screen for seed in native.seeds)
    times = np.linspace(0.0, 200.0, 40001)
    shape = np.real(GaussianEdge(duration=200.0, edge_duration=50.0, sigmas=2.5, amplitude=1.0).sample(times))
    running = cumulative_trapezoid(shape, times, initial=0.0)
    area = running[-1]
    turns_of, t0, t1 = cr_turns(chip, area)
    rate = abs(chip.dressed_anharmonicity("q1")) / 8
    for seed in native.seeds:
        turns, zx = turns_of(seed.values)
        assert abs(zx - 1 / 8) < 1e-9
        assert abs(turns.imag) < 1e-9 and (turns.real > 0) == ("along" in seed.provenance)
        n = abs(turns.real)
        assert abs(n - round(n)) > 0.05
        assert abs(trapezoid(np.cos(2 * np.pi * n * (running / area - 0.5)), times)) < 1e-6 * 200.0
        assert seed.values["cancel_amplitude"] * max(abs(t0), abs(t1)) < rate
        assert (n + 1 / 8) / area <= rate * (1 + 1e-6)
    # The search keeps every turn count whose joint solution keeps the target tone below |α|/8 and the target's
    # peak rate from both tones, N/A + 1/(8A) in one of the control states, at most |α|/8.
    from quchip.gateset.builtins import _unit_area

    unit = _unit_area(GaussianEdge(duration=200.0, edge_duration=50.0, sigmas=2.5, amplitude=1.0))
    response = analyze_cr_susceptibility(chip, "q0", "q1", drive="xy0")
    coefficients = np.array([[response.ZX_per_amplitude, (t0 - t1) / 2], [response.IX_per_amplitude, (t0 + t1) / 2]])
    kept = sum(abs(np.linalg.solve(coefficients, [1 / (8 * unit), sign * n / unit])[1]) * max(abs(t0), abs(t1)) < rate
               and (n + 1 / 8) / unit <= rate
               for n in _rotary_turns(GaussianEdge(duration=200.0, edge_duration=50.0, sigmas=2.5, amplitude=1.0), 50.0)
               for sign in (1, -1))
    assert len(native.seeds) == kept


@pytest.mark.unit
def test_standard_adds_rotary_seeds_when_the_target_has_a_spectator():
    """On a chain, q0 -> q1 gets rotary seeds and q1 -> q2 does not; a bus is a coupling path."""
    chip = three_transmons()
    qubits = ["q0", "q1", "q2"]
    gateset = PulseGateSet.standard(chip, qubits, pairs=[("q0", "q1"), ("q1", "q2")], cr_duration=400.0)
    assert gateset.native("ZX90", ("q0", "q1")).seeds and not gateset.native("ZX90", ("q1", "q2")).seeds
    forced = PulseGateSet.standard(chip, qubits, pairs=[("q1", "q2")], cr_duration=400.0, rotary=True)
    assert forced.native("ZX90", ("q1", "q2")).seeds
    for options in ({"spectators": "none"}, {"echo": False}):
        assert not PulseGateSet.standard(chip, qubits, pairs=[("q0", "q1")], cr_duration=400.0,
                                    **options).native("ZX90", ("q0", "q1")).seeds
    on_bus = PulseGateSet.standard(three_transmons(bus=True), qubits, pairs=[("q0", "q1")], cr_duration=400.0)
    assert on_bus.native("ZX90", ("q0", "q1")).seeds
    with pytest.raises(ValueError, match="echo"):
        cross_resonance(chip, "q0", "q1", duration=400.0, echo=False, rotary=True)


@pytest.mark.unit
def test_rotary_cr_builds_without_seeds_when_its_cancellation_tone_exceeds_the_bound():
    """Full crosstalk onto a target with |α| = 150 MHz needs a cancellation tone above |α|/8 before any rotary turn."""
    from quchip.control.signal import Crosstalk

    control = DuffingTransmon(freq=5.06, anharmonicity=-0.33, levels=3, label="c")
    target = DuffingTransmon(freq=5.0, anharmonicity=-0.15, levels=3, label="t")
    chip = Chip([control, target], couplings=[Capacitive(control, target, g=0.003)])
    chip.wire(ChargeDrive(control, label="xc"), ChargeDrive(target, label="xt"),
              signal_chain=[Crosstalk("xc", "xt", beta=1.0)])
    with pytest.warns(AccuracyWarning, match="without rotary seeds"):
        gateset = PulseGateSet.standard(chip, ["c", "t"], pairs=[("c", "t")], cr_duration=400.0, rotary=True)
    native = gateset.native("ZX90", ("c", "t"))
    assert not native.seeds
    # As calibrate() does: build the echoed template, whose start must lie inside its knob bounds.
    sequence, knobs = native._build(gateset)
    native.sequence, native.knobs = sequence, dict(knobs)
    gateset._check_template(native)


@pytest.mark.unit
def test_screened_seeds_cost_one_solve_each_and_the_two_best_are_fitted():
    """A screen solves each seed once. Without a knob search the best start wins; with one, the two best are fitted."""
    from quchip.gateset.calibration import fit_block

    x = np.array([[0, 1], [1, 0]], dtype=complex)

    def rotation(values):
        # X turned by an error b(k), with a local minimum b = 0.2 at k = 1 and b = 0 near k = 3.
        k = values[0]
        error = 0.2 + 0.5 * (k - 1) ** 2 * (k - 3) ** 2 - 0.2 * np.exp(-((k - 3) ** 2) / 0.1)
        angle = np.pi + error
        return np.cos(angle / 2) * np.eye(2) - 1j * np.sin(angle / 2) * x, np.zeros((1, 2)), 0.0

    knob = ResolvedKnob("k", (("pulse.0.amplitude", 1.0),), (0.0,), 0.0, 1.0, -np.inf, np.inf)
    # Screened errors b: 0.7, 0.27, 0.47 (on the wall of the deeper minimum), and 0.22.
    screened = [(np.array([k]), f"k = {k}") for k in (2.0, 1.2, 2.5, 0.9)]
    common = dict(starts=[(np.array([0.6]), "template")], explore=False, phase_names=(), screened=screened)
    seeded = fit_block(rotation, x, np.zeros((2, 0)), [knob], max_nfev=0, **common)
    # The template, four screened seeds, and the two Jacobians of the report.
    assert seeded.seed == "k = 0.9" and seeded.solves == 7
    two = fit_block(rotation, x, np.zeros((2, 0)), [knob], max_nfev=100, **common)
    three = fit_block(rotation, x, np.zeros((2, 0)), [knob], max_nfev=100, keep=3, **common)
    assert abs(two.values[0] - 1.0) < 1e-4 and two.cost > 1e-3
    assert three.seed == "k = 2.5" and three.cost < 1e-12


@pytest.mark.unit
def test_coupled_spectators_include_qubits_that_line_crosstalk_reaches():
    """q2 has no coupling to q0, but crosstalk from q0's line drives it, so it joins the SX block."""
    from quchip.control.signal import Crosstalk

    devices = [DuffingTransmon(freq=f, anharmonicity=-0.33, levels=3, label=f"q{i}")
               for i, f in enumerate((5.0, 5.2, 5.4))]
    for chain, expected in (([], ("q1",)), ([Crosstalk("xy0", "xy2", beta=0.03)], ("q1", "q2"))):
        chip = Chip(devices, couplings=[Capacitive(devices[0], devices[1], g=0.003, label="J")])
        chip.wire(*(ChargeDrive(d, label=f"xy{i}") for i, d in enumerate(devices)), signal_chain=chain)
        gateset = PulseGateSet(chip, ["q0", "q1", "q2"])
        assert gateset.spectators_of(gateset.add(drag_sx(chip, "q0"))) == expected


def calibrated_sx(df=0.2, duration=30.0, spectators="coupled", **noise):
    chip = two_transmons(df, **noise)
    gateset = PulseGateSet(chip, ["q0", "q1"], spectators=spectators)
    gateset.add(drag_sx(chip, "q0", duration=duration, sigmas=4.0))
    gateset.add(drag_sx(chip, "q1", duration=duration, sigmas=4.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate()
    return chip, gateset


@pytest.fixture(scope="module")
def coupled_sx():
    """The SX calibration with the coupled spectator, built once for the tests that only read it."""
    return calibrated_sx()


@pytest.fixture(scope="module")
def ground_sx():
    """The SX calibration with the spectator held in |0>, built once for the tests that only read it."""
    return calibrated_sx(spectators="none")


def test_drag_sx_calibrates_to_the_leakage_floor(ground_sx):
    """With q1 in |0>, a 30 ns ±4σ DRAG SX reaches 1 - F_avg < 1e-8, with β near 1/(4π|α|)."""
    _, gateset = ground_sx
    calibration = gateset.calibration("SX", "q0")
    assert calibration.block_qubits == ("q0",)
    assert calibration.infidelity < 1e-8
    assert calibration.status in ("ok", "solver_floor")
    assert calibration.knobs["beta"].value == pytest.approx(1 / (4 * np.pi * 0.33), rel=0.05)
    assert set(calibration.knobs) == {"amplitude", "beta"}
    assert calibration.solves < 120
    low, high = calibration.placement_infidelity
    assert set(calibration.spectators) == {"q1"} and high - low < 1e-12
    assert calibration.repetitions[1] == pytest.approx(calibration.infidelity, rel=0.2, abs=1e-9)
    text = gateset.describe()
    assert "SX" in text and "q0" in text


def test_spectator_block_carries_the_static_zz_of_the_gate(coupled_sx, ground_sx):
    """The joint-block SX error is the static ZZ phase, between the ZZ angle with and without the half-turn echo."""
    chip, gateset = coupled_sx
    calibration = gateset.calibration("SX", "q0")
    assert calibration.block_qubits == ("q0", "q1") and set(calibration.free_z) == {"q0", "q1"}
    assert calibration.ideal.shape == (4, 4)
    zeta = abs(float(chip.kerr_matrix().values[0, 1]))
    angle = np.pi * zeta * 30.0 / 2
    assert 0.2 * 0.8 * angle**2 < calibration.infidelity < 0.8 * angle**2
    assert calibration.repetitions[1] == pytest.approx(calibration.infidelity, rel=0.05)
    # The knobs stay at their physical values; only the error budget changes.
    assert calibration.status == "ok"
    assert calibration.knobs["beta"].value == pytest.approx(1 / (4 * np.pi * 0.33), rel=0.6)
    # The ground-spectator fit, scored on the same joint block, is worse.
    _, restricted = ground_sx
    block, _ = gateset._block(restricted.calibration("SX", "q0").sequence, ("q0", "q1"), 30.0)
    assert 1 - average_fidelity(np.asarray(block.matrix), calibration.ideal) > calibration.infidelity


def test_cached_circuit_matches_the_direct_schedule_solve(coupled_sx):
    """unitary() composes placed, frame-shifted gates and idles to the direct propagator of schedule()."""
    _, gateset = coupled_sx
    circuit = [("SX", "q0"), ("RZ", "q1", 0.3), ("IDLE", "q0", 7.3), ("H", "q1"), ("RX", "q0", 0.5),
               ("SX", "q1"), ("RZ", "q0", -1.1), ("SX", "q0")]
    composed = gateset.unitary(circuit, policy="serial")
    direct = gateset.schedule(circuit, policy="serial").propagator(frame="rotating", options=gateset.options,
                                                                 dissipation=False)
    assert composed.solves == 0
    assert np.abs(composed.full - np.asarray(direct.matrix)).max() < 2e-5
    # Static ZZ acts for the whole 250 ns circuit, so the circuit is not ideal.
    assert composed.fidelity() > 0.99
    overlapping = gateset.unitary(circuit)
    assert overlapping.solves > 0
    direct = gateset.schedule(circuit).propagator(frame="rotating", options=gateset.options, dissipation=False)
    assert np.abs(overlapping.full - np.asarray(direct.matrix)).max() < 2e-5


def test_cached_cross_resonance_matches_direct_solves_at_later_starts():
    """A CR tone drives q0 at q1's frequency; the cache turns it with that carrier, not with q0's frame."""
    chip = two_transmons(df=0.1)
    gateset = PulseGateSet(chip, ["q0", "q1"])
    gateset.add(cross_resonance(chip, "q0", "q1", duration=120.0, echo=False))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate(max_nfev=0)
    idles = [("IDLE", "q0", 7.1), ("IDLE", "q1", 7.1)]
    circuit = [("RZ", "q0", 0.4), ("RZ", "q1", -1.1), *idles, ("ZX90", ("q0", "q1")), *idles[:1],
               ("ZX90", ("q0", "q1"))]
    composed = gateset.unitary(circuit, policy="serial")
    direct = gateset.schedule(circuit, policy="serial").propagator(frame="rotating", options=gateset.options,
                                                                 dissipation=False)
    assert composed.solves == 0
    assert np.abs(composed.full - np.asarray(direct.matrix)).max() < 2e-5


def test_rotary_target_tone_turns_a_two_level_target_by_its_dressed_element():
    """Alone for one half, a rotary seed's target tone turns the target by 2π t_0 c ∫E dt with the control in 0."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.1, anharmonicity=-0.33, levels=2, label="q1")
    chip = Chip([q0, q1], couplings=[Capacitive(q0, q1, g=0.003, label="J")])
    line = ChargeDrive(q1, label="xy1")
    chip.wire(ChargeDrive(q0, label="xy0"), line)
    t0 = complex(chip.drive_matrix_elements(({}, {q1: 1}), drives=[line])[line])
    x, y = np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]])
    seeds = cross_resonance(chip, "q0", "q1", duration=400.0, edge=50.0, rotary=True).seeds[:2]
    tones = [(seed.values["cancel_amplitude"], seed.values["cancel_phase"]) for seed in seeds]
    # The seeds turn the target about ±X. A third tone turns it about the axis at π/4, so the sign of Y counts.
    tones.append((tones[0][0], np.pi / 4 - np.angle(t0)))
    for amplitude, phase in tones:
        shape = GaussianEdge(duration=200.0, edge_duration=50.0, sigmas=2.5, amplitude=amplitude)
        sequence = QuantumSequence(chip)
        sequence.schedule("xy1", envelope=shape, freq=chip.freq("q1"), frame="q1", phase=phase)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            block = np.asarray(sequence.subspace_propagator(["q0", "q1"], tlist=[0.0, 200.0],
                                                            options={"atol": 1e-12, "rtol": 1e-10}).matrix)
        rotation = block[:2, :2] / np.sqrt(np.linalg.det(block[:2, :2]))
        # The control stays in 0 and the target is resonant there, so the rotation is exact up to the dressing.
        angle = 2 * np.pi * abs(t0) * float(np.real(shape.area()))
        axis = np.angle(t0 * np.exp(1j * phase))
        expected = np.cos(angle / 2) * np.eye(2) - 1j * np.sin(angle / 2) * (np.cos(axis) * x + np.sin(axis) * y)
        assert min(np.abs(rotation - expected).max(), np.abs(rotation + expected).max()) < 1e-4


def test_rotary_cross_resonance_starts_at_a_rotary_seed_and_caches_like_a_direct_solve():
    """The screen picks a rotary start, and its strong target tone composes like a direct solve at other starts."""
    chip = two_transmons(df=0.1, g=0.006)
    gateset = PulseGateSet.standard(chip, ["q0", "q1"], pairs=[("q0", "q1")], cr_duration=200.0, rotary=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calibration = gateset.calibrate(("ZX90", ("q0", "q1")), max_nfev=0)[("ZX90", ("q0", "q1"))]
    assert calibration.seed.startswith("rotary")
    # Idles without a common period with the carriers place the gates at unrelated start times.
    circuit = [("IDLE", "q0", 7.1), ("IDLE", "q1", 7.1), ("ZX90", ("q0", "q1")), ("IDLE", "q0", 13.3),
               ("IDLE", "q1", 13.3), ("ZX90", ("q0", "q1"))]
    composed = gateset.unitary(circuit, policy="serial")
    direct = gateset.schedule(circuit, policy="serial").propagator(frame="rotating", options=gateset.options,
                                                                 dissipation=False)
    assert composed.solves == 0
    assert np.abs(composed.full - np.asarray(direct.matrix)).max() < 2e-5


def test_run_maps_the_final_state_into_the_computational_frame():
    """The simulated state equals the composed unitary on |00>, and T1 and T2 lower the fidelity."""
    _, gateset = calibrated_sx(T1=5000.0, T2=4000.0)
    circuit = [("H", "q0"), ("RZ", "q0", 0.4), ("SX", "q1")]
    run = gateset.run(circuit, "00", dissipation=False)
    composed = gateset.unitary(circuit)
    assert np.abs(run.state - composed.computational[:, 0]).max() < 1e-6
    assert sum(run.probabilities.values()) == pytest.approx(1.0 - run.leakage, abs=1e-12)
    pure = np.outer(np.eye(4)[0], np.eye(4)[0])
    closed = gateset.run(circuit, pure, dissipation=False)
    assert np.abs(closed.state - np.outer(run.state, run.state.conj())).max() < 1e-6
    ideal = gateset.ideal(circuit)[:, 0]
    lossy = gateset.run(circuit, "00")
    loss = abs(ideal.conj() @ run.state) ** 2 - np.real(ideal.conj() @ lossy.state @ ideal)
    duration = gateset.schedule(circuit).total_duration
    assert 0.2 * duration / 5000.0 < loss < duration / 4000.0
    virtual = [("RZ", "q0", 0.4), ("RZ", "q1", -1.1)]
    plus = np.full(4, 0.5)
    assert np.abs(gateset.run(virtual, plus).state - gateset.ideal(virtual) @ plus).max() < 1e-12



@pytest.mark.unit
def test_a_chip_runs_circuits_with_its_gate_set_and_its_copies_have_none():
    """chip.run() uses the gate set from set_pulse_gateset(), pulse_gateset is read-only, and chip copies have none."""
    chip = two_transmons()
    gateset = PulseGateSet(chip, ["q0", "q1"])
    gateset.add(drag_sx(chip, "q0"))
    circuit, plus = [("RZ", "q0", 0.4), ("RZ", "q1", -1.1)], np.full(4, 0.5)
    with pytest.raises(ValueError, match="no gate set"):
        chip.run(circuit)
    chip.set_pulse_gateset(gateset)
    assert chip.pulse_gateset is gateset
    assert np.abs(chip.run(circuit, plus).state - gateset.run(circuit, plus).state).max() == 0.0
    with pytest.raises(AttributeError):
        chip.pulse_gateset = PulseGateSet(chip, ["q1", "q0"])
    with pytest.raises(ValueError, match="another chip"):
        chip.set_pulse_gateset(PulseGateSet(two_transmons(), ["q0"]))
    with pytest.raises(TypeError, match="PulseGateSet or None"):
        chip.set_pulse_gateset("gateset")
    copies = (chip.clone(), chip.with_params({"q0.freq": 5.01}), chip.with_space(None), Chip.from_dict(chip.to_dict()),
              copy.deepcopy(chip), pickle.loads(pickle.dumps(chip)))
    assert all(other.pulse_gateset is None for other in copies) and chip.pulse_gateset is gateset
    chip.set_pulse_gateset(None)
    assert chip.pulse_gateset is None


@pytest.mark.e2e
def test_chip_calibrate_keeps_the_standard_gate_set_and_calibrates_it_again():
    """chip.calibrate() keeps PulseGateSet.standard(), calibrates the kept set again, and rebuilds when given qubits."""
    chip = two_transmons()
    with pytest.warns(AutoChoiceWarning, match=r"pairs=\[\('q1', 'q0'\)\], cr_duration=390\.0\."):
        gateset = chip.calibrate(("SX", "q0"), max_nfev=0, progress=False)
    assert chip.pulse_gateset is gateset and gateset.calibration("SX", "q0").status != "stale"
    chip.device_map["q0"].anharmonicity = -0.331
    with pytest.warns(UserWarning, match="stale: SX on q0"):
        assert gateset.calibration("SX", "q0").status == "stale"
    assert chip.calibrate(("SX", "q0"), max_nfev=0, progress=False) is gateset
    assert gateset.calibration("SX", "q0").status != "stale"
    single = chip.calibrate(("SX", "q0"), qubits=["q0"], max_nfev=0, progress=False)
    assert chip.pulse_gateset is single and single.qubits == ("q0",)


@pytest.mark.unit
def test_an_instruction_that_no_native_or_rule_gives_raises_a_key_error_with_a_plain_message():
    """A gate that no native or rule gives raises a KeyError whose message prints without quotes."""
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q")
    chip = Chip([qubit])
    chip.wire(ChargeDrive(qubit, label="xy"))
    gateset = PulseGateSet(chip, ["q"])
    for method, message in ((gateset.unitary, "No native or rule gives"), (gateset.ideal, "No ideal for")):
        with pytest.raises(KeyError) as raised:
            method([("CZ_NOPE", "q")])
        assert str(raised.value) == raised.value.args[0] == f"{message} CZ_NOPE on ('q',)."


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [float, object])
def test_a_transform_tracks_the_whole_array_and_the_selected_tap_regardless_of_display_precision(dtype):
    """Changing a tap or the index that selects it can change the tone even when the printed array is the same."""

    class DelayTap(SignalTransform):
        linear_time_invariant = True
        taps: np.ndarray = parameter()
        index: int = setting(serialize=False)

        def apply(self, signals):
            return {k: s.shifted(self.taps[self.index]) for k, s in signals.items()}

        def referenced_lines(self):
            return ("xy",)

    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q")
    chip = Chip([qubit])
    chip.wire(ChargeDrive(qubit, label="xy"))
    saved = json.dumps(chip.to_dict(), sort_keys=True, default=repr).encode()
    assert _chip_fingerprint(chip) == hashlib.sha256(saved).hexdigest()
    delay = DelayTap(taps=np.arange(2000, dtype=dtype) * 1e-10, index=999)
    chip.wire(signal_chain=[delay])
    start = _chip_fingerprint(chip)
    with np.printoptions(precision=1, suppress=True, threshold=3, linewidth=1000):
        assert _chip_fingerprint(chip) == start
        delay.taps[999] += 1e-13
        changed = _chip_fingerprint(chip)
        assert changed != start
    assert _chip_fingerprint(chip) == changed
    delay.index = 0
    assert _chip_fingerprint(chip) != changed


@pytest.mark.e2e
def test_a_gate_set_takes_a_signal_transform_without_a_saved_form_and_notices_its_change():
    """A chip with a signal transform that cannot be saved gets a gate set, which notices a change of the transform."""

    class Lag(SignalTransform):
        linear_time_invariant = True
        line: str = setting()
        lag: float = parameter(serialize=False)

        def __init__(self, line, lag):
            object.__setattr__(self, "line", line)
            object.__setattr__(self, "lag", lag)

        def apply(self, signals):
            return {k: s.shifted(self.lag) if k[0] == self.line else s for k, s in signals.items()}

        def referenced_lines(self):
            return (self.line,)

    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q")
    chip = Chip([qubit])
    lag = Lag("xy", 0.0)
    chip.wire(ChargeDrive(qubit, label="xy"), signal_chain=[lag])
    gateset = PulseGateSet(chip, ["q"])
    gateset.add(drag_sx(chip, "q", duration=20.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate(max_nfev=0, progress=False)
    assert gateset.calibration("SX", "q").status != "stale"
    lag.lag = 0.5
    with pytest.warns(UserWarning, match="chip changed"):
        assert gateset.calibration("SX", "q").status == "stale"


@pytest.mark.unit
def test_ideal_of_a_circuit_takes_the_matrix_of_the_native_before_the_gate_table():
    """A native named X with the matrix of Z gives Z as the ideal of a circuit, as its own ideal_matrix() does."""
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=2, label="q")
    chip = Chip([qubit])
    chip.wire(ChargeDrive(qubit, label="xy"))
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=Square(duration=2.0, amplitude=0.1), freq=chip.freq("q"))
    gateset = PulseGateSet(chip, ["q"])
    gateset.add(NativeGate("X", ("q",), sequence, ideal=np.diag([1.0, -1.0])))
    assert np.array_equal(gateset.ideal([("X", "q")]), np.diag([1.0, -1.0]))


@pytest.mark.e2e
def test_a_calibrated_gate_set_runs_a_circuit_after_pickle():
    """A calibrated standard gate set goes through pickle and runs a circuit with the result of the original."""
    chip = two_transmons()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset = PulseGateSet.standard(chip, pairs=[("q1", "q0")], cr_duration=390.0)
        gateset.calibrate(("SX", "q0"), progress=False)
        loaded = pickle.loads(pickle.dumps(gateset))
        circuit = [("SX", "q0"), ("CX", ("q1", "q0")), ("X", "q1")]
        assert np.abs(loaded.run(circuit).state - gateset.run(circuit).state).max() < 1e-12
    assert loaded.calibration("SX", "q0").knobs == gateset.calibration("SX", "q0").knobs


@pytest.mark.e2e
def test_a_stale_echo_keeps_the_calibrated_pulses_until_recalibration():
    """Changing a line gain uses the previous echo at the new gain, just like a binding of that gain."""
    from quchip import Gain

    chip = two_transmons()
    chip.wire(signal_chain=[Gain("xy1", 1.0)])
    pair = ("q1", "q0")
    echo = ("ZX90", pair)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gates = PulseGateSet.standard(chip, pairs=[pair], cr_duration=390.0, rotary=False)
        gates.calibrate(echo, max_nfev=0, progress=False)
        loaded = pickle.loads(pickle.dumps(gates))
        duration = loaded.native(*echo).duration
        expected = gates.with_params({"control.0.factor": 1.02}).run([echo]).state
        loaded.chip.control_equipment.signal_chain[0].factor = 1.02
        with pytest.warns(UserWarning, match="chip changed"):
            actual = loaded.run([echo]).state
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        assert loaded.calibration(*echo).status == "stale"
        assert loaded.native(*echo).duration == duration
        assert loaded.native(*echo).resolved_knobs()
        loaded.calibrate(echo, max_nfev=0, progress=False)
    assert loaded.calibration(*echo).status != "stale"
    assert loaded.native(*echo).duration == duration


def test_auto_cutoff_keeps_the_gate_and_warns():
    """With two readout resonators (225 states), the gate set picks ExcitationCutoff(3) and warns."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.33, levels=3, label="q1")
    r0 = Resonator(freq=7.0, levels=5, label="r0")
    r1 = Resonator(freq=7.2, levels=5, label="r1")
    chip = Chip([q0, q1, r0, r1], couplings=[Capacitive(q0, q1, g=0.003, label="J"),
                                             Capacitive(q0, r0, g=0.08, label="g0"),
                                             Capacitive(q1, r1, g=0.08, label="g1")])
    chip.wire(ChargeDrive(q0, label="xy0"), ChargeDrive(q1, label="xy1"))
    gateset = PulseGateSet(chip, ["q0", "q1"], spectators="none")
    gateset.add(drag_sx(chip, "q0", duration=30.0))
    with pytest.warns(UserWarning, match=r"ExcitationCutoff\(max_total=3\)"):
        gateset.calibrate()
    assert gateset.cutoff == 3
    calibration = gateset.calibration("SX", "q0")
    assert calibration.infidelity < 1e-6
    assert getattr(calibration, "cutoff_difference") < 1e-6
    reference, _ = PulseGateSet(chip, ["q0", "q1"], space=None)._block(calibration.sequence, ("q0",), 30.0)
    cut, _ = gateset._block(calibration.sequence, ("q0",), 30.0)
    assert np.abs(np.asarray(reference.matrix) - np.asarray(cut.matrix)).max() < 1e-6


def test_exact_chip_places_gates_by_direct_solves():
    """Without RWA, the cache flags its pieces and solves each placement, which keeps circuits exact."""
    chip = two_transmons(approximation=Exact())
    gateset = PulseGateSet(chip, ["q0", "q1"], frame="lab", options={"atol": 1e-10, "rtol": 1e-8, "nsteps": 10**7})
    seq = QuantumSequence(chip)
    m = chip.drive_matrix_elements("q0")["xy0"]
    pulse = seq.schedule("xy0", envelope=GaussianDRAG(duration=20.0, sigmas=4.0, amplitude=0.04, beta=0.24),
                         freq=chip.freq("q0"), phase=-np.angle(m))
    gateset.add(NativeGate("SX", ("q0",), seq, knobs={"amplitude": Knob(pulse, "amplitude")}, free_z=("q0",)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate(max_nfev=3)
    entry = gateset.entry("SX", "q0")
    assert not entry.covariant and "excitation number" in entry.pieces[0].reason
    circuit = [("SX", "q0"), ("RZ", "q0", 0.3), ("SX", "q0")]
    composed = gateset.unitary(circuit)
    assert composed.solves in (1, 2)  # the gate at t = 0 may already be placed by the calibration report
    direct = gateset.schedule(circuit).propagator(frame="lab", options=gateset.options, dissipation=False)
    columns, energies = gateset._states(gateset.qubits)
    block = project_computational(np.asarray(direct.matrix) @ columns, columns, energies, 0.0, composed.duration,
                                  gateset.qubits)
    correction = gateset._frame_correction(gateset.qubits, composed.frame_offsets)
    # Lab-frame solves at rtol 1e-8 set the agreement.
    assert np.abs(composed.computational - correction[:, None] * np.asarray(block.matrix)).max() < 2e-5


def test_cached_circuits_follow_delivered_fields():
    """With a 5 ns line delay, cached and jointly solved q0 gates match a direct solve."""
    from quchip.control.signal import Delay

    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.33, levels=3, label="q1")
    chip = Chip([q0, q1], couplings=[Capacitive(q0, q1, g=0.003, label="J")])
    chip.wire(ChargeDrive(q0, label="xy0"), ChargeDrive(q1, label="xy1"), signal_chain=[Delay("xy0", delta_t=5.0)])
    gateset = PulseGateSet(chip, ["q0", "q1"])
    gateset.add(drag_sx(chip, "q0", duration=20.0))
    gateset.add(drag_sx(chip, "q1", duration=20.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate(max_nfev=30)
    assert gateset.entry("SX", "q0").duration == pytest.approx(25.0)
    assert gateset.entry("SX", "q1").duration == pytest.approx(20.0)
    # The idles exceed the delay, so no delivered field crosses into the next gate.
    separated = [("SX", "q0"), ("RZ", "q0", 0.4), ("IDLE", "q0", 10.0), ("SX", "q0"), ("IDLE", "q0", 10.0),
                 ("RZ", "q1", -0.7), ("SX", "q1")]
    back_to_back = [("SX", "q0"), ("RZ", "q0", 0.4), ("SX", "q0")]
    for circuit, overlapping in ((separated, False), (back_to_back, True)):
        composed = gateset.unitary(circuit, policy="serial")
        assert (composed.solves > 0) is overlapping
        direct = gateset.schedule(circuit, policy="serial").propagator(
            tlist=[0.0, composed.duration], frame="rotating", options=gateset.options, dissipation=False)
        assert np.abs(composed.full - np.asarray(direct.matrix)).max() < 2e-6
    assert gateset.unitary(back_to_back, policy="serial").duration == pytest.approx(45.0)


def test_calibration_leaves_a_zero_amplitude_start():
    """A fit that starts at zero amplitude reaches the exact SX of a 2 ns square pulse on a two-level qubit."""
    from quchip import Square

    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=2, label="q")
    chip = Chip([qubit])
    chip.wire(ChargeDrive(qubit, label="xy"))
    element = complex(chip.drive_matrix_elements("q")["xy"])
    seq = QuantumSequence(chip)
    pulse = seq.schedule("xy", envelope=Square(duration=2.0, amplitude=0.0), freq=chip.freq("q"),
                         phase=-float(np.angle(element)))
    gateset = PulseGateSet(chip, ["q"])
    gateset.add(NativeGate("SX", ("q",), seq, knobs={"amplitude": Knob(pulse, "amplitude", scale=0.1)}, ideal="SX",
                         free_z=("q",)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calibration = gateset.calibrate()[("SX", ("q",))]
    assert calibration.infidelity < 1e-8
    assert calibration.knobs["amplitude"].value == pytest.approx(0.125 / abs(element), rel=1e-5)
    assert calibration.identifiability["jacobian_step_change"] < 1e-3
    # Bounds closer than the step on both sides shorten it, so the difference stays a valid pulse.
    narrow = QuantumSequence(chip)
    short = narrow.schedule("xy", envelope=Square(duration=1.5e-6, amplitude=0.1), freq=chip.freq("q"))
    tight = PulseGateSet(chip, ["q"])
    tight.add(NativeGate("SX", ("q",), narrow, knobs={"duration": Knob(short, "duration", bounds=(1e-6, 2e-6),
                                                                       scale=0.1)}, ideal="SX", free_z=("q",)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = tight.calibrate(max_nfev=5)[("SX", ("q",))].knobs["duration"].value
    assert 1e-6 <= value <= 2e-6


def test_calibration_status_flags():
    """Seeds, cut-off fits, inner refits, other start times, and states of the other qubits each set a status."""
    qubit, gateset = one_qubit_set()
    chip = gateset.chip
    element = complex(chip.drive_matrix_elements("q")["xy"])
    with pytest.warns(UserWarning, match="poor_fit"):
        seeded = gateset.calibrate("SX", max_nfev=0)[("SX", ("q",))]
    assert seeded.knobs["amplitude"].value == seeded.knobs["amplitude"].initial
    with pytest.warns(UserWarning, match="unconverged"):
        assert gateset.calibrate("SX", max_nfev=1)[("SX", ("q",))].status == "unconverged"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate()
        assert gateset.calibration("X", "q").status != "stale"
        gateset.calibrate("SX")
    assert gateset.calibration("X", "q").status == "stale"
    assert "stale" in gateset.describe()
    with pytest.warns(UserWarning, match="calibrated again"):
        gateset.unitary([("X", "q")])
    # A second pulse 10 MHz off the qubit turns its axis with the start time: good at 0, poor elsewhere.
    seq = QuantumSequence(chip)
    pulse = seq.schedule("xy", envelope=Square(duration=2.0, amplitude=0.125 / abs(element)), freq=chip.freq("q"),
                         phase=-float(np.angle(element)))
    seq.schedule("xy", envelope=Square(duration=2.0, amplitude=0.01 / abs(element)), freq=chip.freq("q") + 0.01,
                 phase=-float(np.angle(element)))
    gateset = PulseGateSet(chip, ["q"])
    gateset.add(NativeGate("SX", ("q",), seq, knobs={"amplitude": Knob(pulse, "amplitude")}, free_z=("q",)))
    with pytest.warns(UserWarning, match="poor_fit"):
        calibration = gateset.calibrate()[("SX", ("q",))]
    assert calibration.infidelity < 1e-3 < calibration.placement_infidelity[1]
    # |101> meets |020> (f0 + f2 = 2 f1 + α): the middle SX is good unless both neighbors are excited.
    qubits = [DuffingTransmon(freq=f, anharmonicity=-0.33, levels=3, label=f"q{i}")
              for i, f in enumerate((4.95, 5.10, 4.92))]
    chip = Chip(qubits, couplings=[Capacitive(qubits[0], qubits[1], g=0.003, label="J01"),
                                   Capacitive(qubits[1], qubits[2], g=0.003, label="J12")])
    chip.wire(*(ChargeDrive(q, label=f"xy{i}") for i, q in enumerate(qubits)))
    gateset = PulseGateSet(chip, ["q0", "q1", "q2"], spectators="none")
    gateset.add(drag_sx(chip, "q1"))
    with pytest.warns(UserWarning, match="poor_fit"):
        calibration = gateset.calibrate()[("SX", ("q1",))]
    assert calibration.infidelity < 1e-3 and max(1 - f for f in calibration.spectators.values()) < 1e-3
    state, fidelity = calibration.worst_spectators
    assert state == {"q0": 1, "q2": 1} and 1 - fidelity > 0.05


@pytest.mark.unit
def test_uncalibrated_gates_run_at_their_seeds_with_a_notice():
    """A circuit calibrates its uncalibrated gates, and the natives inside them, at their seeds, and says so."""
    _, gateset = one_qubit_set()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        implicit = gateset.unitary([("X", "q")])
    notices = [w for w in caught if issubclass(w.category, AutoChoiceWarning)]
    assert len(notices) == 1 and "X on q" in str(notices[0].message) and notices[0].filename == __file__
    amplitude = gateset.calibration("SX", "q").knobs["amplitude"]
    assert amplitude.value == amplitude.initial
    _, explicit = one_qubit_set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explicit.calibrate(max_nfev=0)
    assert abs(implicit.fidelity() - explicit.unitary([("X", "q")]).fidelity()) < 1e-12


@pytest.mark.unit
def test_an_edited_chip_makes_its_gates_stale_until_they_are_calibrated_again():
    """An in-place change of the chip marks every calibration stale. Calibrating again keeps a fit from the old
    knobs only while its error at most doubles; after a seed-only calibration, every start competes."""
    qubit, gateset = one_qubit_set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate(max_nfev=0)
        first = gateset.calibrate()[("SX", ("q",))]
        again = gateset.calibrate()[("SX", ("q",))]
    # The seed-only knobs are the template's, which comes first among equal fits.
    assert first.seed == "template" and again.seed == "previous calibration"
    # A start of five quarter turns: with a detuned carrier, its stronger drive leaves less error.
    gateset.native("SX", "q").seeds = (Seed({"amplitude": 5 * again.knobs["amplitude"].value}, "five quarter turns"),)
    qubit.freq = 5.001
    with pytest.warns(UserWarning, match="chip changed"):
        gateset.unitary([("SX", "q")])
    assert {gateset.calibration(name, "q").status for name in ("SX", "X")} == {"stale"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calibrated = gateset.calibrate()
    # The SX keeps its carrier, so a fit from the old knobs gives 1e-5, far above the previous error. Every start
    # competes, and the longer one wins at 4e-7.
    assert calibrated[("SX", ("q",))].seed == "five quarter turns"
    assert all(calibration.status != "stale" for calibration in calibrated.values())


def test_an_edited_chip_declares_the_built_in_natives_again():
    """After a frequency edit, the built-in SX takes its carrier from the chip and calibrates as a new gate set does."""

    def one_transmon(freq):
        qubit = DuffingTransmon(freq=freq, anharmonicity=-0.33, levels=3, label="q")
        chip = Chip([qubit])
        chip.wire(ChargeDrive(qubit, label="xy"))
        gateset = PulseGateSet(chip, ["q"])
        gateset.add(drag_sx(chip, "q"))
        return qubit, gateset

    qubit, gateset = one_transmon(5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate()
        qubit.freq = 5.0003
        edited = gateset.calibrate()[("SX", ("q",))]
        fresh = one_transmon(5.0003)[1].calibrate()[("SX", ("q",))]
    low, high = edited.placement_infidelity
    assert edited.status == "ok" and edited.seed == "previous calibration"
    assert high - low < 1e-9
    assert edited.knobs["beta"].value == pytest.approx(fresh.knobs["beta"].value, rel=1e-3)


@pytest.mark.unit
def test_report_channel_and_eigenvalue_infidelity():
    """The report's channel maps rho to B rho B^dag, and its eigenvalue infidelity leaves out a fixed basis tilt."""
    _, gateset = one_qubit_set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calibration = gateset.calibrate("SX")[("SX", ("q",))]
    block, rho = calibration.block, np.array([[0.7, 0.2 - 0.1j], [0.2 + 0.1j, 0.3]])
    mapped = calibration.channel.superoperator @ rho.reshape(-1, order="F")
    assert np.allclose(mapped.reshape(2, 2, order="F"), block @ rho @ block.conj().T, atol=1e-12)
    tilt = expm(-0.05j * PAULIS["Z"])
    tilted = replace(calibration, block=tilt @ calibration.ideal @ tilt.conj().T)
    assert 1 - average_fidelity(tilted.block, tilted.ideal) > 1e-4 and tilted.eigenvalue_infidelity < 1e-12


def test_automatic_cutoff_recalibrates_until_the_gate_converges():
    """When a gate changes at the next excitation cutoff, the gate set raises the cutoff and calibrates again."""
    from quchip import Square
    from quchip.gateset import Seed

    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.01, levels=4, label="q")
    cavity = Resonator(freq=7.0, levels=17, label="r")
    chip = Chip([qubit, cavity])
    chip.wire(ChargeDrive(qubit, label="xy"))
    element = complex(chip.drive_matrix_elements("q")["xy"])
    seq = QuantumSequence(chip)
    pulse = seq.schedule("xy", envelope=Square(duration=2.0, amplitude=0.0), freq=chip.freq("q"),
                         phase=-float(np.angle(element)))
    gateset = PulseGateSet(chip, ["q"])
    gateset.add(NativeGate("SX", ("q",), seq, knobs={"amplitude": Knob(pulse, "amplitude", scale=0.1)}, ideal="SX",
                         free_z=("q",), seeds=(Seed({"amplitude": 0.1}, "test"),)))
    with pytest.warns(UserWarning, match="recalibrating"):
        calibration = gateset.calibrate(max_nfev=40)[("SX", ("q",))]
    assert gateset.cutoff is None or gateset.cutoff >= 3
    assert calibration.cutoff_difference is None or calibration.cutoff_difference <= gateset.cutoff_tolerance


@pytest.mark.unit
def test_cutoff_trials_reuse_the_block_at_the_larger_cutoff(monkeypatch):
    """m cutoff comparisons propagate a block m + 1 times for each background, and keep the accepted cutoff."""
    from quchip import Square

    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.01, levels=4, label="q")
    spectator = DuffingTransmon(freq=5.2, anharmonicity=-0.3, levels=2, label="s")
    chip = Chip([qubit, spectator, Resonator(freq=7.0, levels=9, label="r")])
    chip.wire(ChargeDrive(qubit, label="xy"))
    element = complex(chip.drive_matrix_elements("q")["xy"])
    seq = QuantumSequence(chip)
    pulse = seq.schedule("xy", envelope=Square(duration=2.0, amplitude=1.0), freq=chip.freq("q"),
                         phase=-float(np.angle(element)))
    gateset = PulseGateSet(chip, ["q", "s"], spectators="none")
    gateset.add(NativeGate("SX", ("q",), seq, knobs={"amplitude": Knob(pulse, "amplitude", scale=0.1)}, ideal="SX",
                           free_z=("q",)))
    cutoffs = []
    block = PulseGateSet._block
    monkeypatch.setattr(PulseGateSet, "_block", lambda self, *args, chip=None, **kwargs: cutoffs.append(
        chip.space.max_total) or block(self, *args, chip=chip, **kwargs))
    start = gateset.cutoff
    with pytest.warns(UserWarning, match=r"ExcitationCutoff\(max_total=4\)"):
        gateset._check_cutoff([("SX", ("q",))])
    comparisons = gateset.cutoff - start + 1
    assert comparisons == 2 and sorted(cutoffs) == [3, 3, 4, 4, 5, 5]

@pytest.mark.parametrize("spectators", ["all", "none"])
def test_cutoff_checks_include_excited_spectators(spectators):
    """The cutoff rises until the gate with the other qubit excited matches the full space, in or out of the block."""
    from quchip import Square
    from quchip.gateset import Seed

    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.01, levels=4, label="q")
    spectator = DuffingTransmon(freq=5.2, anharmonicity=-0.3, levels=2, label="s")
    chip = Chip([qubit, spectator, Resonator(freq=7.0, levels=9, label="r")])
    chip.wire(ChargeDrive(qubit, label="xy"))
    element = complex(chip.drive_matrix_elements("q")["xy"])
    seq = QuantumSequence(chip)
    pulse = seq.schedule("xy", envelope=Square(duration=2.0, amplitude=0.0), freq=chip.freq("q"),
                         phase=-float(np.angle(element)))
    gateset = PulseGateSet(chip, ["q", "s"], spectators=spectators)
    gateset.add(NativeGate("SX", ("q",), seq, knobs={"amplitude": Knob(pulse, "amplitude", scale=0.1)}, ideal="SX",
                         free_z=("q",), seeds=(Seed({"amplitude": 0.1}, "test"),)))
    with pytest.warns(UserWarning, match="recalibrating"):
        calibration = gateset.calibrate(max_nfev=40)[("SX", ("q",))]
    assert gateset.cutoff is None or gateset.cutoff >= 4
    cut, _ = gateset._block(calibration.sequence, ("q", "s"), 2.0)
    full, _ = PulseGateSet(chip, ["q", "s"], space=None)._block(calibration.sequence, ("q", "s"), 2.0)
    assert np.abs(np.asarray(cut.matrix) - np.asarray(full.matrix)).max() < 1e-6


class _TiltedAtom(DeviceModel):
    g: float = parameter(default=.125)

    def local_hamiltonian(self, op, p):
        return p.g * op.sigma_x + .18 * op.sigma_y + .23 * op.n

    def charge_coupling_operator(self):
        return self.lowering_operator() + self.raising_operator()


@pytest.mark.parametrize("frame", ["lab", {"q": 1.}])
def test_native_register_idle_keeps_dressed_coherences(frame):
    """Removing the dressed precession of an isolated atom leaves every register state unchanged."""
    q = _TiltedAtom(label="q", levels=2)
    chip = Chip([q], basis="native", approximation=Exact())
    chip.wire(ChargeDrive(q))
    gates = PulseGateSet(chip, ["q"], frame=frame, options={"rtol": 1e-10, "atol": 1e-12})
    circuit = [("IDLE", "q", .25)]
    ket = np.array([1., 2j]) / np.sqrt(5)
    rho = np.outer(ket, ket.conj())
    unitary = gates.unitary(circuit).computational
    np.testing.assert_allclose(unitary @ rho @ unitary.conj().T, rho, rtol=0, atol=2e-14)
    np.testing.assert_allclose(gates.run(circuit, "0").probabilities["1"], 0., rtol=0, atol=1e-12)
    state = gates.run(circuit, ket).state
    # Two amplitudes enter each density element, with an integration tolerance of 1e−10.
    np.testing.assert_allclose(np.outer(state, state.conj()), rho, rtol=0, atol=3e-9)
    np.testing.assert_allclose(gates.run(circuit, rho).state, rho, rtol=0, atol=3e-9)


@pytest.mark.validation
@pytest.mark.optional_backend
def test_a_nonconserving_native_register_traces_its_dressed_ground_state():
    """A ground-state idle has phase −2π E₀ t, with dE₀/dg given by the ground-state mean of X₀."""
    dq = pytest.importorskip("dynamiqs")
    jax = pytest.importorskip("jax")
    q0 = _TiltedAtom(label="q0", levels=2)
    q1 = _TiltedAtom(label="q1", levels=2, g=.15)
    chip = Chip([q0, q1], [Capacitive(q0, q1, g=.003)], basis="native", frame="lab",
                approximation=Exact(), backend="dynamiqs")
    chip.wire(ChargeDrive(q0))
    gates = PulseGateSet(chip, ["q0", "q1"], frame="lab", options={"method": dq.method.Expm()})

    def amplitude(g):
        bound = gates.with_params({"q0.g": g})
        return bound.run([("IDLE", "q0", .25)], "00", dissipation=False).state[0].imag

    energies, vectors = np.linalg.eigh(chip.hamiltonian().matrix())
    x = np.kron([[0., 1.], [1., 0.]], np.eye(2))
    phase = -2 * np.pi * .25 * energies[0]
    slope = -2 * np.pi * .25 * np.vdot(vectors[:, 0], x @ vectors[:, 0]).real
    actual = jax.jit(jax.value_and_grad(amplitude))(.125)
    np.testing.assert_allclose(actual, (np.sin(phase), slope * np.cos(phase)), rtol=0, atol=2e-12)


def test_parallel_gates_enter_the_full_native_basis(monkeypatch):
    """The product-space solve embeds compact energy kets and projects back with the adjoint."""
    # At the smaller automatic crossover two qutrits reach the product space with two simultaneous gates.
    monkeypatch.setattr("quchip.gateset.gateset.AUTO_CUTOFF_DIMENSION", 1)
    q0 = _TiltedAtom(label="q0", levels=3)
    q1 = _TiltedAtom(label="q1", levels=3, g=.15)
    chip = Chip([q0, q1], basis="native")
    chip.wire(ChargeDrive(q0, label="xy0"), ChargeDrive(q1, label="xy1"))
    gates = PulseGateSet(chip, ["q0", "q1"], cutoff_tolerance=1., spectators="none",
                         options={"method": "dop853", "rtol": 1e-10, "atol": 1e-12})
    for q, line in (("q0", "xy0"), ("q1", "xy1")):
        seq = QuantumSequence(chip)
        pulse = seq.schedule(line, envelope=Square(duration=.126, amplitude=.035), freq=chip.freq(q))
        gates.add(NativeGate("SX", (q,), seq, knobs={"amplitude": Knob(pulse, "amplitude")}, ideal="SX"))
    circuit = [("SX", "q0"), ("SX", "q1")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gates.calibrate(max_nfev=0, progress=False)
        assert gates.cutoff == 3
        for model in (gates, gates.with_params({"q0.g": .17})):
            full = model.schedule(circuit).propagator(frame=model.frame, options=model.options, dissipation=False)
            composed = model.unitary(circuit)
            rows = model._lab_problem().engine_result.excitation_space.levels
            kets = [model.chip.bare_state(q0=int(i), q1=int(j)) for i, j in rows]
            embedding = np.column_stack([np.asarray(ket).reshape(-1) for ket in kets])
            # The whole 9 × 9 operator and the eight retained columns have independent step controls.
            expected = embedding.conj().T @ full.matrix @ embedding
            np.testing.assert_allclose(composed.full, expected, rtol=0, atol=2e-9)
            # A changed chip has new dressed states but keeps the original gate set's clocks.
            bits = list(itertools.product((0, 1), repeat=2))
            states = np.column_stack([np.asarray(model.initial_state(pair)).reshape(-1) for pair in bits])
            clocks = np.array(bits) @ np.array([chip.freq("q0"), chip.freq("q1")])
            phase = np.exp(2j * np.pi * clocks * composed.duration)
            block = phase[:, None] * (states.conj().T @ full.matrix @ states)
            np.testing.assert_allclose(composed.computational, block, rtol=0, atol=2e-9)


def test_gates_at_once_solve_with_one_more_excitation_each():
    """Two short SX at once from |11> reach |22>, above the cutoff that holds each gate; the layer solves above it."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.3, anharmonicity=-0.2, levels=3, label="q1")
    chip = Chip([q0, q1, Resonator(freq=7.0, levels=8, label="r")])
    chip.wire(ChargeDrive(q0, label="xy0"), ChargeDrive(q1, label="xy1"))
    gateset = PulseGateSet(chip, ["q0", "q1"])
    gateset.add(drag_sx(chip, "q0", duration=4.0))
    gateset.add(drag_sx(chip, "q1", duration=4.0))
    with pytest.warns(UserWarning, match=r"ExcitationCutoff\(max_total=3\)"):
        gateset.calibrate(max_nfev=0)
    assert gateset.cutoff == 3
    # The qubits do not interact, so the layer is the product of the two gates alone.
    alone = gateset.unitary([("SX", "q0")]).computational @ gateset.unitary([("SX", "q1")]).computational
    layer = [("SX", "q0"), ("SX", "q1")]
    with pytest.warns(UserWarning, match=r"2 gates at once solve with ExcitationCutoff\(max_total=4\)"):
        together = gateset.unitary(layer)
    assert np.abs(together.computational - alone).max() < 1e-6
    run = gateset.run(layer, "11", dissipation=False)
    assert np.abs(run.state - alone[:, 3]).max() < 1e-6
    # The population that ends in |22>, above the cutoff, still counts as leakage.
    assert together.leakage[3] == pytest.approx(run.leakage, abs=1e-6)


def test_circuits_with_gates_at_once_solve_in_one_piece_above_the_cutoff():
    """Gates at once that pass through |22>, above the cutoff, solve in one piece, and unitary() matches run()."""
    # Quarter turns and their inverses go through |22> between two layers. Twenty layers of weak pulses each put
    # little in |22>, but the amplitudes add up, so composing the layers on the cutoff space would miss it.
    q0 = DuffingTransmon(freq=5.0, anharmonicity=0.0, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.2, anharmonicity=0.0, levels=3, label="q1")
    chip = Chip([q0, q1, Resonator(freq=7.0, levels=9, label="r")], frame="rotating")
    chip.wire(ChargeDrive(q0, label="xy0"), ChargeDrive(q1, label="xy1"))
    gateset = PulseGateSet(chip, ["q0", "q1"])
    for qubit, line in (("q0", "xy0"), ("q1", "xy1")):
        element = complex(chip.drive_matrix_elements(qubit)[line])
        for name, duration, amplitude, ideal in (("A", 2.0, 0.125, expm(-0.25j * np.pi * PAULIS["X"])),
                                                 ("B", 2.0, -0.125, expm(0.25j * np.pi * PAULIS["X"])),
                                                 ("W", 1.0, 6.6247321714e-4, np.eye(2))):
            seq = QuantumSequence(chip)
            pulse = seq.schedule(line, envelope=Square(duration=duration, amplitude=amplitude / abs(element)),
                                 freq=chip.freq(qubit), phase=-float(np.angle(element)))
            gateset.add(NativeGate(name, (qubit,), seq, knobs={"amplitude": Knob(pulse, "amplitude")}, ideal=ideal,
                                 free_z=()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate(max_nfev=0)
        assert gateset.cutoff == 3
        for circuit in ([("A", "q0"), ("A", "q1"), ("B", "q0"), ("B", "q1")], [("W", "q0"), ("W", "q1")] * 20):
            composed = gateset.unitary(circuit)
            run = gateset.run(circuit, "11", dissipation=False)
            assert np.abs(composed.computational[:, 3] - run.state).max() < 1e-7
            assert composed.leakage[3] == pytest.approx(run.leakage, abs=1e-7)


def test_unitary_and_run_count_gates_at_once_by_their_delivered_fields():
    """A 3 ns delay on q0's line makes serial gates on q0 and q1 overlap in their fields; both solves see it."""
    from quchip.control.signal import Delay

    q0 = DuffingTransmon(freq=5.0, anharmonicity=0.0, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.2, anharmonicity=0.0, levels=3, label="q1")
    chip = Chip([q0, q1, Resonator(freq=7.0, levels=9, label="r")], frame="rotating")
    chip.wire(ChargeDrive(q0, label="xy0"), ChargeDrive(q1, label="xy1"), signal_chain=[Delay("xy0", delta_t=3.0)])
    gateset = PulseGateSet(chip, ["q0", "q1"])
    for qubit, line in (("q0", "xy0"), ("q1", "xy1")):
        element = complex(chip.drive_matrix_elements(qubit)[line])
        seq = QuantumSequence(chip)
        pulse = seq.schedule(line, envelope=Square(duration=2.0, amplitude=0.125 / abs(element)),
                             freq=chip.freq(qubit), phase=-float(np.angle(element)))
        gateset.add(NativeGate("A", (qubit,), seq, knobs={"amplitude": Knob(pulse, "amplitude")},
                             ideal=expm(-0.25j * np.pi * PAULIS["X"]), free_z=()))
    circuit = [("A", "q0"), ("A", "q1")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate(max_nfev=0)
        composed = gateset.unitary(circuit, policy="serial")
        run = gateset.run(circuit, "11", policy="serial", dissipation=False)
    assert np.abs(composed.computational[:, 3] - run.state).max() < 1e-7
    assert composed.leakage[3] == pytest.approx(run.leakage, abs=1e-7)


@pytest.mark.validation
def test_echoed_cross_resonance_calibrates_a_cx():
    """The echoed ZX90 gives a CX with 1 - F < 1e-3; its error changes with start time, and the SX error does not."""
    chip = two_transmons(df=0.1)
    gateset = PulseGateSet.standard(chip, ["q0", "q1"], pairs=[("q0", "q1")], sx_duration=40.0, cr_duration=400.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate()
    calibration = gateset.calibration("ZX90", ("q0", "q1"))
    assert calibration.infidelity < 1e-3
    assert calibration.dependencies and gateset.entry("ZX90", ("q0", "q1")).covariant
    assert gateset.unitary([("CX", ("q0", "q1"))]).fidelity() > 1 - 2e-3
    low, high = calibration.placement_infidelity
    assert low <= calibration.infidelity + 1e-9 and high > 1.5 * calibration.infidelity
    # The cached range matches a gate placed after an idle and composed like any circuit.
    idle = gateset.unitary([("IDLE", "q0", 37.1), ("IDLE", "q1", 37.1)]).computational
    placed = gateset.unitary([("IDLE", "q0", 37.1), ("IDLE", "q1", 37.1), ("ZX90", ("q0", "q1"))]).computational
    assert low <= 1 - average_fidelity(placed @ idle.conj().T, calibration.ideal) <= high
    sx = gateset.calibration("SX", "q0").placement_infidelity
    assert sx[1] - sx[0] < 1e-12 and sx[0] == pytest.approx(gateset.calibration("SX", "q0").infidelity, abs=1e-9)


@pytest.mark.validation
def test_default_tolerances_follow_the_backend():
    """On dynamiqs the default tolerances become a Dopri8 method, and the gate block matches the QuTiP solve."""
    dq = pytest.importorskip("dynamiqs")
    chip = two_transmons()
    sequence = drag_sx(chip, "q0").sequence
    on_qutip = PulseGateSet(chip, ["q0", "q1"])
    on_dynamiqs = PulseGateSet(chip, ["q0", "q1"], backend="dynamiqs")
    method = on_dynamiqs.options["method"]
    assert isinstance(method, dq.method.Dopri8) and (method.atol, method.rtol) == (1e-12, 1e-10)
    assert on_dynamiqs.options is on_dynamiqs.options
    left, _ = on_qutip._block(sequence, ("q0", "q1"), 40.0)
    right, _ = on_dynamiqs._block(sequence, ("q0", "q1"), 40.0)
    assert np.abs(np.asarray(left.matrix) - np.asarray(right.matrix)).max() < 1e-7


def rotary_model(shape, ix, zx, zeta, window=0.0):
    """Return the propagator on (control, target, spectator) of an IX/ZX/ZZ model of the echoed CR, solved exactly.

    In each half the target turns by ``ix`` turns about X and by ``zx`` with the sign of Z_c, and the second half
    reverses both. The control flips at once after each half, and ``ζ n_t n_s`` acts throughout, alone for
    ``window`` ns after each half. For the control in c, the target thus turns by ``ix + s zx`` and then by
    ``-ix + s zx`` turns, with ``s = (-1)^c``.
    """
    from scipy.integrate import solve_ivp

    area = float(np.real(shape.area()))
    number = np.diag([0.0, 1.0])
    static = 2 * np.pi * zeta * np.kron(number, number)
    idle = expm(-1j * static * window)
    blocks = []
    for sign in (1, -1):
        u = np.eye(4, dtype=complex)
        for turns in (ix + sign * zx, -ix + sign * zx):
            def rhs(t, y, turns=turns):
                drive = np.pi * turns / area * float(np.real(shape.sample(np.array([t]))[0]))
                return (-1j * (drive * np.kron(PAULIS["X"], np.eye(2)) + static) @ y.reshape(4, 4)).ravel()

            solved = solve_ivp(rhs, (0.0, shape.duration), u.ravel(), method="DOP853", rtol=1e-12, atol=1e-13)
            u = idle @ solved.y[:, -1].reshape(4, 4)
        blocks.append(u)
    return np.block([[blocks[0], np.zeros((4, 4))], [np.zeros((4, 4)), blocks[1]]])


THREE_QUBIT_PAULIS = ["".join(p) for p in itertools.product("IXYZ", repeat=3)][1:]
# The terms that act on both the target and the spectator.
TARGET_SPECTATOR = [i for i, label in enumerate(THREE_QUBIT_PAULIS) if label[1] != "I" and label[2] != "I"]


@pytest.mark.validation
def test_rotary_seeds_leave_six_percent_of_the_first_order_zz_in_an_ix_zx_zz_model():
    """quchip solves the IX/ZX/ZZ model of the echoed CR at the seeds' exact turns to 1e-6 rad in each signed
    error term. The error beyond first order in ζ falls as ζ², and at the 2.59-turn seeds the first-order
    target-spectator part is 6% of the template's.

    With instant echoes the control enters only as Z_c, so each control state is one run of a two-level target
    with a cross-Kerr ``ζ n_t n_s`` to a two-level spectator.
    """
    from scipy.integrate import cumulative_trapezoid
    from scipy.linalg import logm

    chip = three_transmons()
    shape = GaussianEdge(duration=200.0, edge_duration=50.0, sigmas=2.5, amplitude=1.0)
    area = float(np.real(shape.area()))
    turns_of, _, _ = cr_turns(chip, area)
    # The template, and the seeds at 2.59 turns along ZX and against it.
    seeds = cross_resonance(chip, "q0", "q1", duration=400.0, edge=50.0, rotary=True).seeds[4:6]
    starts = [(0.0, 0.125), *((float(np.real(ix)), float(np.real(zx))) for ix, zx in map(turns_of, (
        seed.values for seed in seeds)))]
    assert abs(abs(starts[1][0]) - 2.59) < 0.01 and starts[1][0] * starts[2][0] < 0
    ideal = np.kron(ideal_unitary("ZX90"), np.eye(2))
    zeta = float(chip.dispersive_shift("q1", "q2"))

    def coefficients(k):
        return np.array([np.real(np.trace(np.kron(np.kron(PAULIS[a], PAULIS[b]), PAULIS[c]) @ k)) / 8
                         for a, b, c in THREE_QUBIT_PAULIS])

    def exact(ix, zx, zeta):
        k = 1j * logm(rotary_model(shape, ix, zx, zeta) @ ideal.conj().T)
        return coefficients((k + k.conj().T) / 2)

    # The first-order generator after the gate, 2π ζ ∫ U0(T, t) n_t n_s U0(T, t)† dt, with U0 the target's turn.
    times = np.linspace(0.0, 200.0, 20001)
    weights = np.full(times.size, times[1])
    weights[[0, -1]] /= 2
    running = cumulative_trapezoid(np.real(shape.sample(times)), times, initial=0.0) / area
    number = np.diag([0.0, 1.0])

    def first_order(ix, zx, zeta):
        k = np.zeros((8, 8), dtype=complex)
        for c, sign in enumerate((1, -1)):
            first, second = ix + sign * zx, -ix + sign * zx
            left = 2 * np.pi * np.concatenate([first * (1 - running) + second, second * (1 - running)])
            turn = np.cos(left / 2)[:, None, None] * np.eye(2) - 1j * np.sin(left / 2)[:, None, None] * PAULIS["X"]
            inner = np.einsum("t,tij,jk,tlk->il", np.concatenate([weights, weights]), turn, number, turn.conj())
            k[4 * c:4 * c + 4, 4 * c:4 * c + 4] = 2 * np.pi * zeta * np.kron(inner, number)
        return coefficients(k)

    for ix, zx in starts:
        blocks = []
        for sign in (1, -1):
            target, spectator = Qubit(freq=5.1, label="t"), Qubit(freq=5.2, label="s")
            model = Chip([target, spectator], couplings=[CrossKerr(target, spectator, chi=zeta, label="zz")],
                         frame="rotating")
            line = ChargeDrive(target, label="xy")
            model.wire(line)
            element = complex(model.drive_matrix_elements(({}, {target: 1}), drives=[line])[line])
            sequence = QuantumSequence(model)
            for turns in (ix + sign * zx, -ix + sign * zx):
                sequence.schedule("xy", envelope=shape.with_params({"amplitude": abs(turns) / (abs(element) * area)}),
                                  freq=model.freq("t"), frame="t", phase=float(np.angle(np.sign(turns) / element)))
            blocks.append(np.asarray(sequence.subspace_propagator(["t", "s"], tlist=[0.0, 400.0],
                                                                  options={"atol": 1e-11, "rtol": 1e-9}).matrix))
        generator, _ = error_generator(np.block([[blocks[0], np.zeros((4, 4))], [np.zeros((4, 4)), blocks[1]]]),
                                       ideal)
        reference = exact(ix, zx, zeta)
        assert np.abs(np.array([generator.get(label, 0.0) for label in THREE_QUBIT_PAULIS]) - reference).max() < 1e-6
        beyond = np.linalg.norm(reference - first_order(ix, zx, zeta))
        assert beyond / np.linalg.norm(exact(ix, zx, zeta / 2) - first_order(ix, zx, zeta / 2)) == pytest.approx(
            4.0, abs=0.1)
    template, *seeded = (np.linalg.norm(first_order(ix, zx, zeta)[TARGET_SPECTATOR]) for ix, zx in starts)
    assert all(0.05 < norm / template < 0.07 for norm in seeded)


@pytest.mark.validation
def test_rotary_seeds_cut_the_zz_error_on_the_chain_as_the_ix_zx_zz_model_predicts():
    """On the chain, the ZX90's target-spectator error at the template and at the 2.59-turn seeds is within 5% of
    the IX/ZX/ZZ model with the 40 ns echoes as windows of ZZ alone, and the seeds cut it to about 11%."""
    chip = three_transmons()
    gateset = PulseGateSet.standard(chip, ["q0", "q1", "q2"], pairs=[("q0", "q1")], cr_duration=400.0, rotary=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate(("ZX90", ("q0", "q1")), max_nfev=0)
    native = gateset.native("ZX90", ("q0", "q1"))
    knobs = native.resolved_knobs()
    seeds = cross_resonance(chip, "q0", "q1", duration=400.0, rotary=True).seeds[4:6]
    assert all("2.59" in seed.provenance for seed in seeds)
    # The native's envelope, with the default edge from the dressed detuning.
    edge = 2 * 2.5 * 6.0 / (2 * np.pi * abs(chip.freq("q0") - chip.freq("q1")))
    shape = GaussianEdge(duration=200.0, edge_duration=edge, sigmas=2.5, amplitude=1.0)
    turns_of, _, _ = cr_turns(chip, float(np.real(shape.area())))
    ideal = np.kron(native.ideal_matrix(), np.eye(2))
    z_bits = np.array(list(itertools.product((0, 1), repeat=3)), dtype=float)
    zeta = float(chip.dispersive_shift("q1", "q2"))
    window = gateset.native("X", "q0").duration
    full, model = [], []
    for values in ({knob.name: knob.initial for knob in knobs}, *(seed.values for seed in seeds)):
        bindings = {}
        for knob in knobs:
            bindings.update(knob.bindings(float(values[knob.name])))
        block, _ = gateset._block(bind_pulses(native.sequence, bindings), ("q0", "q1", "q2"), native.duration)
        matrix, leaked = np.asarray(block.matrix), np.asarray(block.leaked)
        phases = _Residual(None, ideal, z_bits, knobs).phase_start(matrix, leaked)[:-1]
        generator, _ = error_generator(np.exp(1j * (z_bits @ phases))[:, None] * matrix, ideal)
        full.append(np.linalg.norm([generator.get(THREE_QUBIT_PAULIS[i], 0.0) for i in TARGET_SPECTATOR]))
        ix, zx = turns_of(values)
        generator, _ = error_generator(rotary_model(shape, float(np.real(ix)), float(np.real(zx)), zeta, window), ideal)
        model.append(np.linalg.norm([generator.get(THREE_QUBIT_PAULIS[i], 0.0) for i in TARGET_SPECTATOR]))
    assert np.allclose(full, model, rtol=0.05, atol=0.0)
    assert np.allclose(np.array(full[1:]) / full[0], np.array(model[1:]) / model[0], rtol=0.1, atol=0.0)


@pytest.mark.unit
def test_standard_takes_the_computational_devices_with_one_charge_line():
    """Without qubits, standard() takes each computational device with one charge line and names the rest."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q0")
    coupler = DuffingTransmon(freq=6.0, anharmonicity=-0.3, levels=3, label="c")
    q1 = DuffingTransmon(freq=5.1, anharmonicity=-0.33, levels=3, label="q1")
    readout = Resonator(freq=7.0, levels=3, label="r")
    chip = Chip([q0, coupler, q1, readout],
                couplings=[Capacitive(q0, coupler, g=0.05), Capacitive(coupler, q1, g=0.05)])
    chip.wire(ChargeDrive(q0), ChargeDrive(q1), ChargeDrive(readout))
    with pytest.warns(AutoChoiceWarning, match=r"qubits=\['q0', 'q1'\].*skipped c \(0 charge lines\)"):
        gateset = PulseGateSet.standard(chip)
    assert gateset.qubits == ("q0", "q1")


def cr_pair(delta: float, *, two_level: bool = False, g: float = 0.003, signal_chain=None) -> Chip:
    """Control 5.0 + delta GHz and target 5.0 GHz, 3-level transmons with α = -330 MHz unless the control is a qubit."""
    control = (Qubit(freq=5.0 + delta, label="c") if two_level
               else DuffingTransmon(freq=5.0 + delta, anharmonicity=-0.33, levels=3, label="c"))
    target = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="t")
    chip = Chip([control, target], couplings=[Capacitive(control, target, g=g)])
    chip.wire(ChargeDrive(control, label="xc"), ChargeDrive(target, label="xt"), signal_chain=signal_chain)
    return chip


@pytest.mark.unit
def test_cross_resonance_chooses_the_shortest_duration_that_keeps_the_control_drive_weak():
    """The automatic CR duration: control below the target, control above, and the edge limit (referee values)."""
    for delta, duration, reason in ((-0.1, 420.0, "control's 0-1 transition at 0.4 of its 100.2 MHz"),
                                    (0.15, 640.0, r"4 edges of 15\d\.\d ns for the control's two-photon 0-2"),
                                    (0.2, 390.0, r"control's 1-2 transition at 0.4 of its 13\d\.\d MHz")):
        with pytest.warns(AutoChoiceWarning, match=rf"duration={duration!r} for c->t, set by .*{reason}"):
            native = cross_resonance(cr_pair(delta), "c", "t")
        assert native.name == "ZX90"
    # A two-level control has its 0-1 transition only.
    with pytest.warns(AutoChoiceWarning, match="0-1 transition"):
        cross_resonance(cr_pair(-0.1, two_level=True), "c", "t")
    # PulseGateSet.standard() prints one notice with values to pass.
    with pytest.warns(AutoChoiceWarning, match=r"chose qubits=\['c', 't'\], cr_duration=420.0\. Pass them"):
        PulseGateSet.standard(cr_pair(-0.1), pairs=[("c", "t")])
    with pytest.warns(AutoChoiceWarning, match=r"cr_duration=\{\('c', 't'\): 420.0, \('t', 'c'\): \d+\.0\}"):
        PulseGateSet.standard(cr_pair(-0.1), ["c", "t"], pairs=[("c", "t"), ("t", "c")])


@pytest.mark.unit
def test_standard_takes_each_coupled_pair_with_the_control_that_gives_the_shorter_cr():
    """Without pairs, standard() takes each coupled pair once, with the control whose automatic CR is shorter."""
    # A chain gives two pairs and a bus three. Each control here sits 100 MHz above its target: 290 ns, not 420 ns.
    with pytest.warns(AutoChoiceWarning, match=r"pairs=\[\('q1', 'q0'\), \('q2', 'q1'\)\], cr_duration=290\.0\."):
        chain = PulseGateSet.standard(three_transmons())
    with pytest.warns(AutoChoiceWarning, match=r"pairs=\[\('q1', 'q0'\), \('q0', 'q2'\), \('q2', 'q1'\)\]"):
        PulseGateSet.standard(three_transmons(bus=True))
    # 150 MHz apart, the CR from the upper qubit takes 640 ns, set by its two-photon 0-2 transition, and the CR from
    # the lower qubit 400 ns. 196 MHz apart, both take 410 ns, and the upper qubit controls.
    for delta, (control, target) in ((0.15, ("t", "c")), (0.196, ("c", "t"))):
        with pytest.warns(AutoChoiceWarning, match=rf"pairs=\[\('{control}', '{target}'\)\]"):
            PulseGateSet.standard(cr_pair(delta))
    # The arguments in the notice build the same gate set without a notice.
    with warnings.catch_warnings():
        warnings.simplefilter("error", AutoChoiceWarning)
        given = PulseGateSet.standard(chain.chip, ["q0", "q1", "q2"], pairs=[("q1", "q0"), ("q2", "q1")],
                                      cr_duration=290.0)
    assert list(given.natives) == list(chain.natives)
    # A pair without an automatic CR in either direction stays out, and the notice gives both reasons.
    with pytest.warns(AutoChoiceWarning, match=r"pairs=\[\]\. .* It left out c and t\. No automatic CR duration for "
                                               r"c->t: .* No automatic CR duration for t->c: .* No pair gets a ZX90\."):
        refused = PulseGateSet.standard(cr_pair(0.001, g=0.001))
    with pytest.raises(KeyError, match="pairs="):
        refused.schedule([("CX", ("c", "t"))])
    for none in ((), []):
        assert all(name != "ZX90" for name, _ in PulseGateSet.standard(cr_pair(0.1), ["c", "t"], pairs=none).natives)


class FixedCapacitive(Capacitive):
    """A 60 MHz capacitive coupling that its parameter g does not set."""

    def interaction(self, a, b, p):
        return super().interaction(a, b, SimpleNamespace(g=0.06))


@pytest.mark.e2e
def test_standard_needs_a_cr_within_5000_ns_on_the_chip_and_without_the_other_qubits():
    """Without pairs, standard() leaves out a pair without a CR within 5000 ns, on the chip or without other qubits."""

    def coupler_chain(*strays, middle=Capacitive):
        qubits = [DuffingTransmon(freq=5.0 + 0.1 * i, anharmonicity=-0.33, levels=3, label=f"q{i}") for i in range(3)]
        couplers = [DuffingTransmon(freq=6.0, anharmonicity=-0.2, levels=3, label=label) for label in ("c01", "c12")]
        devices = {device.label: device for device in (*qubits, *couplers)}
        links = [(Capacitive, "q0", "c01", 0.06), (middle, "c01", "q1", 0.06), (middle, "q1", "c12", 0.06),
                 (Capacitive, "c12", "q2", 0.06), *((Capacitive, *stray) for stray in strays)]
        chip = Chip([*qubits, *couplers], couplings=[kind(devices[a], devices[b], g=g) for kind, a, b, g in links])
        chip.wire(*(ChargeDrive(q) for q in qubits))
        return chip

    # A 1 kHz stray opens a path from q0 to q2 around q1, but their 4250 ns CR runs through q1. Without the couplings
    # of q1 it takes milliseconds, so either stray keeps the pairs, durations, spectators and seeds of the clean chain.
    chosen = r"pairs=\[\('q1', 'q0'\), \('q2', 'q1'\)\], cr_duration=\{\('q1', 'q0'\): 280\.0, \('q2', 'q1'\): 250\.0\}"
    with pytest.warns(AutoChoiceWarning, match=chosen):
        clean = PulseGateSet.standard(coupler_chain())
    for stray in (("q0", "c12", 1e-6), ("c01", "c12", 1e-6)):
        with pytest.warns(AutoChoiceWarning, match=chosen + r".* It left out q0 and q2, since without the couplings of "
                                                   r"the other gate-set qubits .* q2->q0, takes \d\.\d+e\+0[68] ns"):
            automatic = PulseGateSet.standard(coupler_chain(stray))
        with pytest.warns(AutoChoiceWarning):
            explicit = PulseGateSet.standard(coupler_chain(stray), pairs=[("q1", "q0"), ("q2", "q1")])
        for pair in (("q1", "q0"), ("q2", "q1")):
            native = automatic.natives[("ZX90", pair)]
            assert automatic.spectators_of(native) == clean.spectators_of(clean.natives[("ZX90", pair)])
            assert native.seeds == explicit.natives[("ZX90", pair)].seeds
    # The copy leaves out the coupling objects of q1, so q1 carries no CR there even when a coupling's parameters do
    # not set its strength.
    with pytest.warns(AutoChoiceWarning, match=chosen + r".* It left out q0 and q2, since without the couplings"):
        PulseGateSet.standard(coupler_chain(("q0", "c12", 1e-6), middle=FixedCapacitive))
    # A 1 MHz stray gives q2->q0 a 2970 ns CR on the chip but one of 9230 ns without q1, so only pairs= adds it.
    strong = coupler_chain(("q0", "c12", 1e-3))
    with pytest.warns(AutoChoiceWarning, match=r"It left out q0 and q2, since without .* q2->q0, takes 9230 ns"):
        PulseGateSet.standard(strong)
    with pytest.warns(AutoChoiceWarning, match=r"cr_duration=2970\.0"):
        assert ("ZX90", ("q2", "q0")) in PulseGateSet.standard(strong, pairs=[("q2", "q0")]).natives
    # Two qubits that only their readout resonators join get a CR of about 154 us, so the pair stays out.
    q0, q1 = (DuffingTransmon(freq=f, anharmonicity=-0.33, levels=3, label=f"q{i}") for i, f in enumerate((5.0, 5.1)))
    r0, r1 = Resonator(freq=7.0, levels=3, label="r0"), Resonator(freq=7.2, levels=3, label="r1")
    chip = Chip([q0, r0, r1, q1], couplings=[Capacitive(q0, r0, g=0.05), Capacitive(r0, r1, g=0.005),
                                             Capacitive(r1, q1, g=0.05)])
    chip.wire(ChargeDrive(q0), ChargeDrive(q1))
    with pytest.warns(AutoChoiceWarning, match=r"It left out q0 and q1, since the shorter automatic CR, q1->q0, takes "
                                               r"\d+ ns, more than 5000 ns\. Pass pairs= to add it\. No pair gets"):
        PulseGateSet.standard(chip)
    # The limit keeps a CR of 5000 ns and leaves out one of 5010 ns, whatever a faster pair elsewhere on the chip gives.
    for g, match in ((8.978e-5, r"pairs=\[\('c', 't'\), \('a', 'b'\)\], cr_duration=\{\('c', 't'\): 5000\.0"),
                     (8.96e-5, r"pairs=\[\('a', 'b'\)\].* c->t, takes 5010 ns, more than 5000 ns")):
        c, t, a, b = (DuffingTransmon(freq=f, anharmonicity=-0.33, levels=3, label=label)
                      for f, label in ((5.1, "c"), (5.0, "t"), (5.6, "a"), (5.5, "b")))
        chip = Chip([c, t, a, b], couplings=[Capacitive(c, t, g=g), Capacitive(a, b, g=0.003)])
        chip.wire(*(ChargeDrive(device) for device in (c, t, a, b)))
        with pytest.warns(AutoChoiceWarning, match=match):
            PulseGateSet.standard(chip)


@pytest.mark.unit
def test_pair_check_copy_keeps_the_crosstalk_between_the_lines_that_stay():
    """The copy without q2's couplings drops its pump line and keeps xy0 -> xy1, as a matrix entry or a Crosstalk."""
    from quchip.chip.couplings import TunableCapacitive
    from quchip.control.drive import ParametricDrive
    from quchip.control.equipment import CrosstalkMatrix
    from quchip.control.signal import Crosstalk
    from quchip.gateset.gateset import _without_couplings

    def pumped(chain):
        qubits = [DuffingTransmon(freq=5.0 + 0.1 * i, anharmonicity=-0.33, levels=3, label=f"q{i}") for i in range(3)]
        pump = TunableCapacitive(qubits[1], qubits[2], g_0=0.003, label="g12")
        chip = Chip(qubits, couplings=[Capacitive(qubits[0], qubits[1], g=0.003), pump])
        chip.wire(*(ChargeDrive(q, label=f"xy{i}") for i, q in enumerate(qubits)), ParametricDrive(pump, label="pump"),
                  signal_chain=chain)
        return chip

    beta = np.eye(4)
    beta[1, 0] = 0.3
    matrix = CrosstalkMatrix(("xy0", "xy1", "xy2", "pump"), beta=beta, theta=np.zeros((4, 4)), delay=np.zeros((4, 4)))
    for chain in ([matrix], [Crosstalk("xy0", "xy1", beta=0.3)]):
        copy = _without_couplings(pumped(chain), {"q2"})
        assert [line.label for line in copy.control_equipment.lines] == ["xy0", "xy1", "xy2"]
        assert [(edge.source, edge.victim, float(edge.beta)) for edge in copy.crosstalks if edge.beta] == [
            ("xy0", "xy1", 0.3)]


@pytest.mark.unit
def test_cross_resonance_refuses_a_tone_on_a_control_transition_and_warns_near_an_avoided_crossing():
    """On a two-photon resonance the choice refuses and a given duration warns; near |11>-|20> both warn."""
    crossing = r"40.\d MHz from the control's 1-2 transition, near the avoided crossing of \|11> and \|20>"
    with pytest.warns(AccuracyWarning, match=crossing):
        cross_resonance(cr_pair(0.29), "c", "t")
    with pytest.raises(ValueError, match=r"MHz from the control's two-photon 0-2 transition"):
        cross_resonance(cr_pair(0.1665), "c", "t")
    with pytest.warns(AccuracyWarning, match=r"two-photon 0-2 transition, closer than the automatic choice allows"):
        cross_resonance(cr_pair(0.167), "c", "t", duration=4900.0)
    with pytest.warns(AccuracyWarning, match=r"near the avoided crossing of \|11> and \|20>"):
        cross_resonance(cr_pair(0.29), "c", "t", duration=620.0)
    with pytest.raises(ValueError, match=r"A 100 ns CR on c->t is too short for 31.8 ns edges.*at least 130 ns"):
        cross_resonance(cr_pair(0.15), "c", "t", duration=100.0)
    # A given duration too short for the slow edges keeps the edges for |Δ| and says which duration fits.
    with pytest.warns(AccuracyWarning, match=r"A 210 ns CR on c->t is too short .* 640 ns fits the slower edges"):
        cross_resonance(cr_pair(0.15), "c", "t", duration=210.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cross_resonance(cr_pair(0.15), "c", "t", duration=640.0)



@pytest.mark.unit
def test_cross_resonance_seeds_take_the_elements_that_the_signal_chain_delivers():
    """A weak CR tone turns the target as the delivered elements predict, and SX takes its phase from them."""
    # A tone's element sums the lines that the signal chain feeds, H_c m_c + H_t m_t at the carrier, with the
    # β1 β2 path of chained crosstalk.
    from quchip.control.signal import Crosstalk
    from quchip.gateset.builtins import _conditional_elements, _cr_plan

    plain = cr_pair(-0.1)
    plan = _cr_plan(plain, "c", "t", "xc", "xt", echo=True, edge=None, sigmas=2.5, duration=400.0)
    response = analyze_cr_susceptibility(plain, "c", "t", drive="xc")
    assert plan.zx == response.ZX_per_amplitude and plan.ix == response.IX_per_amplitude
    # xc leaks into xt, and xt leaks back into xc, so a tone on xc also returns to xc. A delay τ turns the
    # carrier by exp(2πifτ).
    b1, th1, d1, b2, th2, d2 = 0.2, 0.7, 0.13, 0.3, -0.4, 0.07
    chained = cr_pair(-0.1, signal_chain=[Crosstalk("xc", "xt", beta=b1, theta=th1, delay=d1),
                                          Crosstalk("xt", "xc", beta=b2, theta=th2, delay=d2)])
    f = float(chained.freq("t"))
    h_t = b1 * np.exp(1j * th1 + 2j * np.pi * f * d1)
    h_c = 1 + h_t * b2 * np.exp(1j * th2 + 2j * np.pi * f * d2)
    m_c, m_t = (np.array(_conditional_elements(plain, "c", "t", line)) for line in ("xc", "xt"))
    delivered = np.array(_conditional_elements(chained, "c", "t", "xc"))
    np.testing.assert_allclose(delivered, h_c * m_c + h_t * m_t, rtol=1e-12)

    def first_order(chip):
        sequence = QuantumSequence(chip)
        sequence.schedule("xc", envelope=GaussianEdge(duration=100.0, edge_duration=20.0, sigmas=2.5, amplitude=2e-4),
                          freq=chip.freq("t"), frame="t")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AutoChoiceWarning)
            matrix = np.asarray(sequence.subspace_propagator(["c", "t"], tlist=[0.0, 101.0]).matrix)
        return np.array([matrix[1, 0], matrix[3, 2]])

    # Both chips have the same Hamiltonian, so the ratio of the target's first-order amplitudes is the ratio of the
    # elements, in each control state.
    ratio = first_order(chained) / first_order(plain)
    np.testing.assert_allclose(ratio, delivered / m_c, rtol=1e-3)
    conjugated = (np.conj(h_c) * m_c + np.conj(h_t) * m_t) / m_c
    assert np.all(np.abs(ratio / conjugated - 1) > 1)
    transfer = chained.control_equipment.tone_transfer("xt", f)
    elements = chained.drive_matrix_elements("t")
    expected = sum(complex(transfer[line]) * complex(elements[line]) for line in transfer)
    phase = drag_sx(chained, "t").sequence.parameters["pulse.0.phase"]
    assert abs(np.exp(1j * phase) - np.exp(-1j * np.angle(expected))) < 1e-12


@pytest.mark.optional_backend
def test_circuit_angles_trace_through_unitary_and_run_under_jit_and_grad():
    """Under jax.jit, RZ angles match eager values and differences, and fixed gates solve once outside the trace."""
    jax = pytest.importorskip("jax")
    pytest.importorskip("dynamiqs")
    import jax.numpy as jnp

    chip = dynamiqs_pair()
    gateset = PulseGateSet(chip, ["q0", "q1"], backend="dynamiqs")
    gateset.add(drag_sx(chip, "q0", duration=20.0))
    gateset.add(drag_sx(chip, "q1", duration=20.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate(max_nfev=0, progress=False)

    def circuit(theta):
        return [("SX", "q0"), ("RZ", "q0", theta), ("SX", "q0")]

    # A first copy made inside a trace, with a traced DRAG value, solves SX inside the trace and leaves no tracer in
    # the gate set's caches.
    beta = gateset.parameters["SX[q0].beta"]
    assert "while" in str(jax.make_jaxpr(lambda value: gateset.with_params({"SX[q0].beta": value}).unitary(
        circuit(0.7)).computational)(beta))
    # A copy that binds the DRAG value of SX to itself has not solved its SX yet.
    fresh = gateset.with_params({"SX[q0].beta": beta})

    def unitary_population(theta):
        return jnp.abs(fresh.unitary(circuit(theta)).computational[0, 0]) ** 2

    def run_population(theta):
        return fresh.run(circuit(theta), dissipation=False).probabilities["00"]

    # The first traced call solves SX outside the trace, so the compiled unitary holds no solver loop and no tracer
    # stays in the cache.
    assert "while" not in str(jax.make_jaxpr(unitary_population)(0.7))
    assert all(isinstance(piece.matrix, np.ndarray) for piece in fresh.entry("SX", "q0").pieces)
    theta, step = 0.7, 1e-5
    for population in (unitary_population, run_population):
        compiled = jax.jit(population)
        np.testing.assert_allclose(compiled(theta), population(theta), atol=1e-10)
        slope = (compiled(theta + step) - compiled(theta - step)) / (2 * step)
        np.testing.assert_allclose(jax.jit(jax.grad(population))(theta), slope, rtol=1e-6)

    def layered(angle):
        return [("SX", "q0"), ("SX", "q1"), ("RZ", "q0", angle), ("SX", "q0")]

    # A copy without bindings has placed no gates, so its first traced call solves the two SX at once, outside the
    # trace, and its second call reuses them.
    expected = np.asarray(gateset.with_params({}).unitary(layered(theta)).computational)
    traced = gateset.with_params({})
    solves = []

    def layered_population(angle):
        unitary = traced.unitary(layered(angle))
        solves.append(unitary.solves)
        return jnp.abs(unitary.computational[0, 0]) ** 2

    assert "while" not in str(jax.make_jaxpr(layered_population)(theta))
    jax.grad(layered_population)(theta)
    assert solves == [1, 0]
    np.testing.assert_allclose(jax.jit(lambda angle: traced.unitary(layered(angle)).computational)(theta), expected,
                               atol=1e-10)


@pytest.mark.unit
def test_with_params_binds_knobs_and_pulse_values_and_keeps_the_timing():
    """with_params binds knobs and pulse values but not timing, and a carrier binding solves its gate per placement."""
    _, gateset = one_qubit_set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate(progress=False)
    parameters = gateset.parameters
    assert {"q.freq", "SX[q].amplitude", "SX[q].pulse.0.amplitude", "X[q].pulse.1.amplitude"} <= set(parameters)
    amplitude = parameters["SX[q].amplitude"]
    assert parameters["SX[q].pulse.0.amplitude"] == amplitude
    bound = gateset.with_params({"SX[q].amplitude": 1.1 * amplitude})
    assert bound.parameters["SX[q].pulse.0.amplitude"] == pytest.approx(1.1 * amplitude)
    assert bound.parameters["SX[q].amplitude"] == pytest.approx(1.1 * amplitude)
    assert gateset.parameters["SX[q].amplitude"] == amplitude
    assert bound.unitary([("SX", "q")]).fidelity() < gateset.unitary([("SX", "q")]).fidelity() - 1e-3
    # X, a composite, holds its own copy of the SX pulses, so the binding does not reach it.
    assert same_up_to_phase(bound.unitary([("X", "q")]).computational,
                            gateset.unitary([("X", "q")]).computational) < 1e-12
    # Unknown paths, timing, signal-chain delays and calibrating a copy raise.
    with pytest.raises(KeyError, match="Unknown gate-set parameter paths"):
        gateset.with_params({"SX[q].nothing": 1.0})
    with pytest.raises(ValueError, match="sets the schedule's timing"):
        gateset.with_params({"SX[q].pulse.0.duration": 3.0})
    with pytest.raises(ValueError, match="cannot calibrate"):
        bound.calibrate()
    from quchip.control.signal import Delay

    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=2, label="d")
    delayed = Chip([qubit])
    delayed.wire(ChargeDrive(qubit, label="xd"), signal_chain=[Delay("xd", 0.0)])
    with pytest.raises(ValueError, match="delays pulses in the signal chain"):
        PulseGateSet(delayed, ["d"]).with_params({"control.0.delta_t": 20.0})
    # A binding of the carrier to its calibrated value solves SX at each placement and gives the same circuit.
    carrier = gateset.with_params({"SX[q].pulse.0.freq": parameters["SX[q].pulse.0.freq"]})
    assert gateset.entry("SX", "q").covariant and not carrier.entry("SX", "q").covariant
    circuit = [("SX", "q"), ("RZ", "q", 0.3), ("SX", "q")]
    # The second SX is a new vern9 solve at rtol 1e-8 on one side and a reused one on the other.
    assert same_up_to_phase(carrier.unitary(circuit).computational, gateset.unitary(circuit).computational) < 1e-7


def dynamiqs_pair(g: float = 0.003) -> Chip:
    """Transmons at 5.0 and 5.2 GHz with α = -330 MHz and the given coupling, on the dynamiqs backend."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.33, levels=3, label="q1")
    chip = Chip([q0, q1], couplings=[Capacitive(q0, q1, g=g, label="J")], backend="dynamiqs")
    chip.wire(ChargeDrive(q0, label="xy0"), ChargeDrive(q1, label="xy1"))
    return chip


class Lag(SignalTransform, serializable=True):
    """A delay of one line that the user writes, so with_params() does not know its parameter by name."""

    linear_time_invariant = True

    line: str = setting()
    lag: float = parameter()

    def __init__(self, line: str, lag: float) -> None:
        object.__setattr__(self, "line", line)
        object.__setattr__(self, "lag", lag)

    def apply(self, signals):
        return {key: signal.shifted(self.lag) if key[0] == self.line else signal for key, signal in signals.items()}

    def referenced_lines(self):
        return (self.line,)


@pytest.mark.unit
def test_with_params_refuses_chip_values_that_move_a_calibrated_time_window():
    """Chip values that can move a calibrated window raise: concrete ones at first use, traced ones in with_params()."""
    jax = pytest.importorskip("jax")
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.33, levels=3, label="q1")
    chip = Chip([q0, q1], couplings=[Capacitive(q0, q1, g=0.0, label="J")])
    chip.wire(ChargeDrive(q0, label="xy0"), ChargeDrive(q1, label="xy1"), signal_chain=[Lag("xy0", 0.0)])
    gateset = PulseGateSet(chip, ["q0", "q1"])
    gateset.add(drag_sx(chip, "q0", duration=20.0))
    gateset.add(drag_sx(chip, "q1", duration=20.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate(max_nfev=0, progress=False)
    # A coupling bound from zero keeps the SX pieces, while a lag of the user's own transform moves the SX pulse.
    assert gateset.with_params({"J.g": 0.003}).unitary([("SX", "q0")]).fidelity() > 0.9
    for circuit in ([("SX", "q0")], [("SX", "q0"), ("SX", "q1")]):
        with pytest.raises(ValueError, match="time window of the pulse on 'xy0' moves"):
            gateset.with_params({"control.0.lag": 5.0}).unitary(circuit)
    with pytest.raises(ValueError, match="time window of the pulse on 'xy0' moves"):
        gateset.with_params({"control.0.lag": 5.0}).run([("SX", "q0"), ("SX", "q1")])
    # A traced value has no number to check, so a traced chip value refuses a lag bound with it or before it.
    lagged = gateset.with_params({"control.0.lag": 5.0})
    for bind in (lambda value: gateset.with_params({"control.0.lag": value}),
                 lambda value: gateset.with_params({"control.0.lag": 5.0, "q0.freq": value}),
                 lambda value: lagged.with_params({"q0.freq": value})):
        with pytest.raises(ValueError, match="cannot check when chip values are traced"):
            jax.grad(lambda value, bind=bind: bind(value).parameters["J.g"])(5.0)


@pytest.mark.optional_backend
def test_with_params_keeps_the_calibrated_clocks_and_follows_the_dressed_states():
    """A bound chip idles against the calibrated clocks and on the dressed states of the bound values."""
    jax = pytest.importorskip("jax")
    pytest.importorskip("dynamiqs")
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q")
    single = Chip([qubit], backend="dynamiqs")
    single.wire(ChargeDrive(qubit, label="xy"))
    idle = PulseGateSet(single, ["q"], backend="dynamiqs")

    def error(delta):
        return 1 - idle.with_params({"q.freq": 5.0 + delta}).unitary([("IDLE", "q", 40.0)]).fidelity(np.eye(2))

    # A qubit moved by δ turns against its calibrated clock: 1 - F = (2/3) sin²(πδT), with slope (2/3) πT sin(2πδT).
    delta, time = 0.003, 40.0
    assert error(delta) == pytest.approx(2 / 3 * np.sin(np.pi * delta * time) ** 2, rel=1e-10)
    slope = 2 / 3 * np.pi * time * np.sin(2 * np.pi * delta * time)
    assert jax.grad(error)(delta) == pytest.approx(slope, rel=1e-9)
    assert jax.jit(jax.grad(error))(delta) == pytest.approx(slope, rel=1e-9)

    # With g doubled, an idle is diagonal on the new dressed states, and each state k turns by
    # exp(-2πi (E'_k - E'_00 - e_k) t) against the calibrated clocks e_k = Σ f_q n_q.
    chip = dynamiqs_pair()
    gateset = PulseGateSet(chip, ["q0", "q1"], backend="dynamiqs")
    changed = chip.with_params({"J.g": 0.006})
    block = np.asarray(gateset.with_params({"J.g": 0.006}).unitary([("IDLE", "q0", 50.0)]).computational)
    labels = [(0, 0), (0, 1), (1, 0), (1, 1)]
    clocks = [n0 * float(chip.freq("q0")) + n1 * float(chip.freq("q1")) for n0, n1 in labels]
    turns = np.array([float(changed.energy(q0=n0, q1=n1) - changed.energy(q0=0, q1=0)) - clock
                      for (n0, n1), clock in zip(labels, clocks)])
    np.testing.assert_allclose(block / block[0, 0], np.diag(np.exp(-2j * np.pi * turns * 50.0)), atol=1e-9)

    # A copy keeps the gate set as it was: a later change of the source chip reaches new copies only.
    drifted = idle.with_params({"q.freq": 5.003})
    before = error(delta)
    qubit.freq = 5.001
    idle.unitary([("IDLE", "q", time)])
    assert 1 - drifted.unitary([("IDLE", "q", time)]).fidelity(np.eye(2)) == pytest.approx(before, rel=1e-12)
    # A new copy at 5.004 GHz idles 3 MHz away from the moved source, so its error is the one above.
    assert error(0.004) == pytest.approx(before, rel=1e-10)


@pytest.mark.validation
def test_with_params_gradients_match_central_differences():
    """jax.grad through with_params of chip, knob and pulse values, and through run(), matches central differences."""
    jax = pytest.importorskip("jax")
    pytest.importorskip("dynamiqs")
    chip = dynamiqs_pair()
    gateset = PulseGateSet(chip, ["q0", "q1"], backend="dynamiqs")
    gateset.add(drag_sx(chip, "q0", duration=20.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate(max_nfev=0, progress=False)
    paths = ("q0.freq", "SX[q0].beta", "SX[q0].pulse.0.amplitude")
    # 2 MHz away from its calibrated frequency, the seeded SX is away from its optimum.
    start = np.array([float(gateset.parameters[path]) for path in paths]) + [0.002, 0.0, 0.0]

    def error(values):
        return 1 - gateset.with_params(dict(zip(paths, values))).unitary([("SX", "q0")]).fidelity()

    # One compiled function gives the gradient and the values that the differences take, and it gives the value of
    # an ordinary copy, here with all three values moved.
    value_and_grad = jax.jit(jax.value_and_grad(error))
    slope = np.asarray(value_and_grad(start)[1])
    moved = start + [0.0, 0.02, 0.01 * start[2]]
    np.testing.assert_allclose(value_and_grad(moved)[0], error(moved), rtol=0, atol=1e-10)
    for index, step in enumerate((1e-5, 1e-4, 1e-6)):
        shift = np.eye(3)[index]
        coarse, fine = ((value_and_grad(start + h * shift)[0] - value_and_grad(start - h * shift)[0]) / (2 * h)
                        for h in (step, step / 2))
        np.testing.assert_allclose(fine, slope[index], rtol=1e-6)
        if index == 0:
            # The frequency's difference converges as h².
            assert 3.0 < abs(coarse - slope[0]) / abs(fine - slope[0]) < 5.0

    circuit = [("SX", "q0"), ("RZ", "q0", 0.3), ("SX", "q0")]

    def flipped(frequency):
        return gateset.with_params({"q0.freq": frequency}).run(circuit, dissipation=False).probabilities["10"]

    run_value_and_grad = jax.jit(jax.value_and_grad(flipped))
    value, slope = run_value_and_grad(5.002)
    difference = (run_value_and_grad(5.002 + 5e-6)[0] - run_value_and_grad(5.002 - 5e-6)[0]) / 1e-5
    np.testing.assert_allclose(difference, slope, rtol=1e-5)
    # A concrete copy reuses the first SX at the second placement, while the traced run solves each placement.
    reused = gateset.with_params({"q0.freq": 5.002}).unitary(circuit)
    assert reused.solves == 0
    np.testing.assert_allclose(value, abs(reused.computational[2, 0]) ** 2, atol=1e-9)


@pytest.mark.unit
def test_cross_resonance_refuses_a_pair_without_zx():
    """A pair without ZX has no CR seed, unless the target tone of the joint solve supplies the ZX."""
    # Without coupling, or with a cross-Kerr that cancels the response, no seed makes a ZX90.
    with pytest.raises(ValueError, match="gives c->t no ZX"):
        cross_resonance(cr_pair(0.1, g=0.0), "c", "t", cancel=False)
    with pytest.raises(ValueError, match="joint response is singular"):
        cross_resonance(cr_pair(0.1, g=0.0), "c", "t")

    def pair(alpha_t, g, chi):
        c = DuffingTransmon(freq=5.1, anharmonicity=-0.33, levels=3, label="c")
        t = DuffingTransmon(freq=5.0, anharmonicity=alpha_t, levels=3, label="t")
        chip = Chip([c, t], couplings=[Capacitive(c, t, g=g), CrossKerr(c, t, chi=chi)])
        chip.wire(ChargeDrive(c), ChargeDrive(t))
        return chip

    with pytest.raises(ValueError, match="joint response is singular"):
        cross_resonance(pair(-0.33, 0.003, -0.33), "c", "t")
    # Here the CR line's own ZX is 1e-11 of its IX, and the joint solve with the target tone is well conditioned.
    with pytest.warns(AutoChoiceWarning, match=r"chose duration=\d+\.0 for c->t"):
        assert cross_resonance(pair(-0.15, 0.03, -0.2859343523), "c", "t").name == "ZX90"


@pytest.mark.unit
def test_an_automatic_cr_duration_stays_after_an_in_place_chip_change():
    """standard() keeps its chosen CR duration after an in-place chip change and warns with the new choice."""
    # Near a control transition the kept duration builds with a warning. A change that it cannot build raises on every
    # call and leaves every native as it was. A duration given by hand stays without a notice.
    chip = cr_pair(0.1)
    with pytest.warns(AutoChoiceWarning, match=r"cr_duration=290\.0"):
        gateset = PulseGateSet.standard(chip, pairs=[("c", "t")])
    control = chip.device_map["c"]
    # The tone is 3 MHz from the control's two-photon 0-2 transition, where the automatic choice refuses.
    control.freq = 5.1665
    with pytest.warns(AccuracyWarning, match="closer than the automatic choice allows"):
        gateset._sync_chip()
    # With the qubits 50 MHz apart, 290 ns is too short for the edges of the control's 0-1 transition.
    control.freq = 5.05
    for _ in range(2):
        with pytest.raises(ValueError, match="A 290 ns CR on c->t is too short") as refused:
            gateset._sync_chip()
        assert "keeps the 290 ns" in refused.value.__notes__[0]
    # A refused change leaves every native as it was, so undoing it restores the gate set.
    control.freq = 5.1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fresh = PulseGateSet.standard(chip, pairs=[("c", "t")])
        errors = [each.calibrate(("SX", "c"), max_nfev=0, progress=False)[("SX", ("c",))].infidelity
                  for each in (gateset, fresh)]
    assert errors[0] == pytest.approx(errors[1], rel=1e-9) and errors[1] < 1e-3
    control.freq = 5.2
    with pytest.warns(AccuracyWarning, match=r"keeps duration=290\.0 .* would choose 390\.0"):
        gateset._sync_chip()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        given = PulseGateSet.standard(chip, pairs=[("c", "t")], cr_duration=290.0)
    control.freq = 5.1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        given._sync_chip()
    assert not [warning for warning in caught if "would choose" in str(warning.message)]


@pytest.mark.unit
def test_circuit_run_fidelity_takes_column_kets_qubit_subsets_and_mixed_states():
    """A (d, 1) ket reads as a ket, a run on some qubits keeps the others in |0>, and equal mixed states score 1."""
    gateset = PulseGateSet(two_transmons(), ["q0", "q1"])
    run = gateset.run([("RZ", "q1", 0.3), ("RZ", "q0", 0.2)], np.array([[0.0], [1.0]]), qubits=["q0"])
    assert run.fidelity() == pytest.approx(1.0, abs=1e-12)
    # Read on q0 alone, H on q1 leaves half the population with q1 in |1>; the ideal output keeps its normalized
    # part with q1 in |0>, so the fidelity is 1/2. After X on q1 that part is empty and a target is needed.
    gateset.add(drag_sx(gateset.chip, "q1"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        half = gateset.run([("H", "q1")], "0", qubits=["q0"], dissipation=False)
        flipped = gateset.run([("X", "q1")], "0", qubits=["q0"], dissipation=False)
        mixed = gateset.run([("RZ", "q0", 0.2), ("H", "q1"), ("IDLE", ("q0", "q1"), 0.0)], np.diag([0.75, 0.25]),
                            qubits=["q0"], dissipation=False)
    assert half.fidelity() == pytest.approx(0.5, abs=5e-3)
    with pytest.raises(ValueError, match="no ideal output"):
        flipped.fidelity()
    assert flipped.fidelity("0") < 1e-2
    # A mixed input gives the same: the ideal output is the input, and the run keeps half of it.
    assert np.abs(mixed.ideal - np.diag([0.75, 0.25])).max() < 1e-12
    assert mixed.fidelity() == pytest.approx(0.5, abs=5e-3)
    plus_i = np.array([1.0, 1.0j]) / np.sqrt(2)
    rho = np.outer(plus_i, plus_i.conj())
    assert abs(CircuitRun(state=rho, probabilities={}, leakage=0.0, ideal=rho).fidelity() - 1.0) < 1e-12


@pytest.mark.unit
def test_the_ideal_output_keeps_small_populations_that_postselection_leaves():
    """Keeping the unread t in |0> after CX(a, t) keeps a = 0, here a population near 1e-12, so 8e-15 in |01> counts."""
    devices = [DuffingTransmon(freq=5.0 + 0.1 * k, anharmonicity=-0.3, levels=3, label=label)
               for k, label in enumerate("abt")]
    chip = Chip(devices)
    chip.wire(*[ChargeDrive(device) for device in devices])
    gateset = PulseGateSet(chip, ["a", "b", "t"])
    for first in (2e-12, 9.96e-13):
        rho = np.diag([first, 8e-15, 1 - first - 8e-15, 0.0]).astype(complex)
        ideal = gateset._ideal_output([("CX", ("a", "t"))], ("a", "b"), rho)
        assert ideal is not None and ideal[1, 1].real == pytest.approx(8e-15 / (first + 8e-15), rel=1e-9)


@pytest.mark.unit
def test_a_chip_edit_before_the_first_solve_declares_the_natives_again():
    """Natives declared before an in-place chip edit follow it, as a gate set built after the edit does."""
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    chip = Chip([qubit])
    chip.wire(ChargeDrive(qubit))
    edited = PulseGateSet.standard(chip, ["q"])
    qubit.freq = 5.1
    fresh = PulseGateSet.standard(chip, ["q"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        errors = [gateset.calibrate(("SX", "q"), max_nfev=0, progress=False)[("SX", ("q",))].infidelity
                  for gateset in (edited, fresh)]
    assert errors[0] == pytest.approx(errors[1], rel=1e-9) and errors[1] < 1e-2


@pytest.mark.unit
def test_calibrate_prints_one_line_per_native_by_default(capsys):
    """calibrate() reports each native as it finishes unless progress=False."""
    _, gateset = one_qubit_set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gateset.calibrate(max_nfev=0)
        assert [line.split(":")[0] for line in capsys.readouterr().out.splitlines()] == ["SX on q", "X on q"]
        gateset.calibrate(max_nfev=0, progress=False)
    assert capsys.readouterr().out == ""


@pytest.mark.validation
def test_the_automatic_cr_edge_keeps_a_control_above_its_target_from_leaking():
    """A control 200 MHz above its target gets a ZX90 below 1e-4 from its automatic edges, while |Δ| edges leak."""
    from quchip.gateset.builtins import _cr_edge

    # The control's two-photon 0-2 transition is 70 MHz from the CR tone, and the automatic 390 ns ZX90 takes its
    # edges from that detuning. The edges for |Δ| leak 3e-4 already at the seed, which the fit does not remove.
    chip = cr_pair(0.2)
    calibrations = []
    for edge, options in ((None, {}), (_cr_edge(abs(float(chip.freq("c")) - float(chip.freq("t"))), 2.5),
                                       {"max_nfev": 0})):
        gateset = PulseGateSet(chip, ["c", "t"])
        gateset.add(drag_sx(chip, "c", angle=np.pi, name="X"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gateset.add(cross_resonance(chip, "c", "t", duration=390.0, edge=edge))
            calibration = gateset.calibrate(("ZX90", ("c", "t")), progress=False, **options)
        calibrations.append(calibration[("ZX90", ("c", "t"))])
    slow, fast = calibrations
    assert slow.infidelity < 1e-4 and slow.leakage < 1e-4
    assert fast.leakage > 2e-4
