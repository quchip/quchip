"""Native scheduling, calibration intervals and delivered fields."""

import pickle
import warnings
from dataclasses import fields, replace

import numpy as np
import pytest

from quchip import ChargeDrive, Chip, Delay, DuffingTransmon, NativeGate, PulseGateSet, QuantumSequence, Square
from quchip.control import SignalTransform
from quchip.declarative import parameter
from quchip.gateset import GateCalibration, Knob


def _qubit(label="q", freq=5.107, **noise):
    return DuffingTransmon(label=label, freq=freq, anharmonicity=-.3, levels=2, **noise)


def _pulse(chip, duration, amplitude=.05, detuning=0.):
    seq = QuantumSequence(chip)
    pulse = seq.schedule("x", envelope=Square(duration=duration, amplitude=amplitude),
                         freq=5.107 - detuning, phase=-np.pi / 2)
    return seq, pulse


def _calibrate(gates):
    # Timing checks use the specified pulses even when they miss the ideal.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*calibration status")
        return gates.calibrate(max_nfev=0, progress=False)


def _public_fields(fit):
    return {f.name: getattr(fit, f.name) for f in fields(fit) if f.init and not f.name.startswith("_")}


def test_public_calibration_fields_distinguish_a_padded_fit_from_an_unknown_interval():
    """An idle extending the program to 1.625 ns remains in the channel reconstructed from the public fields."""
    chip = Chip([_qubit()])
    sequence = QuantumSequence(chip)
    sequence.delay("q", .5)
    gates = PulseGateSet(chip, ["q"])
    key = ("REST", ("q",))
    gates.add(NativeGate(*key, sequence, duration=1.625, ideal=np.eye(2)))
    fit = _calibrate(gates)[key]
    public = _public_fields(fit)
    assert fit.sequence.total_duration == .5
    assert public["fit_duration"] == 1.625
    restored = GateCalibration(**public)
    assert restored.channel.times == (0., 1.625)
    np.testing.assert_array_equal(restored.channel.superoperator, fit.channel.superoperator)
    del public["fit_duration"]
    unknown = GateCalibration(**public)
    assert unknown.fit_duration is None
    assert unknown.summary() == fit.summary()
    assert unknown.eigenvalue_infidelity == fit.channel.eigenvalue_infidelity(fit.ideal)
    with pytest.raises(ValueError, match="fit_duration"):
        _ = unknown.channel
    for invalid in (-.1, np.inf, -np.inf, np.nan, True, "1"):
        with pytest.raises(ValueError, match="fit_duration"):
            replace(fit, fit_duration=invalid)
    restored.fit_duration = -.1
    with pytest.raises(ValueError, match="fit_duration"):
        _ = restored.channel


@pytest.mark.unit
def test_declared_gate_duration_must_cover_the_whole_template():
    q = _qubit()
    chip = Chip([q])
    chip.wire(ChargeDrive(q, label="x"))
    gates = PulseGateSet(chip, ["q"])
    seq, _ = _pulse(chip, 1.)
    seq.delay("q", 2.)
    for duration in (-1., np.inf, np.nan, .5, 1.7):
        with pytest.raises(ValueError, match="finite and nonnegative|outside"):
            gates.add(NativeGate("P", ("q",), seq, duration=duration, ideal="X"))
    gates.add(NativeGate("P", ("q",), seq, duration=3., ideal="X"))


@pytest.mark.unit
def test_delay_on_an_unwired_qubit_reaches_the_next_barrier_and_the_sampling_grid():
    q = _qubit()
    chip = Chip([q, _qubit("r", 4.9)])
    chip.wire(ChargeDrive(q, label="x"))
    seq = QuantumSequence(chip)
    seq.delay("r", 3.1)
    assert seq.total_duration == 3.1
    with pytest.raises(ValueError, match="reach the schedule end"):
        seq.build_problem(duration=3.0)
    seq.barrier("q", "r")
    assert seq.channel_cursors == {("q", "x"): 3.1}


def test_a_native_reserves_all_its_qubits_and_each_line_until_its_end():
    q = _qubit()
    chip = Chip([q, _qubit("r", 4.9)])
    chip.wire(ChargeDrive(q, label="x"), ChargeDrive(q, label="y"))
    gates = PulseGateSet(chip, ["q", "r"])
    seq, _ = _pulse(chip, 10.)
    seq.schedule("y", envelope=Square(duration=6., amplitude=.01), freq=5.107)
    a, b, pair = ("A", "q"), ("B", "r"), ("PAIR", ("q", "r"))
    gates.add(NativeGate("A", ("q",), seq, duration=20., ideal="X"))
    gates.add(NativeGate("B", ("r",), QuantumSequence(chip), duration=7., ideal=np.eye(2)))
    gates.add(NativeGate(*pair, seq, duration=20., ideal=np.eye(4)))
    _calibrate(gates)
    for policy, second in (("serial", 27.), ("asap", 20.)):
        scheduled = gates.schedule([a, b, a], policy=policy)
        assert [op.start_time for op in scheduled.scheduled_ops] == [0., 0., second, second]
        assert scheduled.channel_cursors == {("q", line): second + 20. for line in ("x", "y")}
        assert gates.schedule([a, ("IDLE", "r", 3.1)], policy=policy).total_duration == (
            23.1 if policy == "serial" else 20.)
        assert gates.schedule([b, pair, b], policy=policy).total_duration == 34.
    group = ("IDLE", ("q", "r"), 3.1)
    assert gates.schedule([a, group, a], policy="serial").total_duration == pytest.approx(43.1)


def test_calibrated_timing_survives_template_edits_and_line_changes():
    q = _qubit()
    chip = Chip([q])
    chip.wire(ChargeDrive(q, label="x"), signal_chain=[Delay("x", 3.137)])
    gates = PulseGateSet(chip, ["q"])
    seq, _ = _pulse(chip, 2.4)
    gates.add(NativeGate("P", ("q",), seq, ideal="X"))
    key = ("P", ("q",))
    fit = _calibrate(gates)[key]
    assert fit.fit_duration == pytest.approx(2.4 + 3.137)
    assert GateCalibration(**_public_fields(fit)).channel.times == pytest.approx((0., 5.537))
    frozen = gates.with_params({})
    seq.delay("q", 4.)
    for model in (gates, frozen):
        assert model.schedule([key, key]).total_duration == 4.8
        assert model.entry(*key).duration == pytest.approx(5.537)
        assert model.unitary([key, key]).duration == pytest.approx(7.937)
    chip.wire(signal_chain=[Delay("x", 5.)])
    with pytest.warns(UserWarning, match="chip changed"):
        assert gates.calibration(*key).status == "stale"
    loaded = pickle.loads(pickle.dumps(gates))
    assert loaded.calibration(*key).channel.times == pytest.approx((0., 5.537))
    assert replace(loaded.calibration(*key)).channel.times == pytest.approx((0., 5.537))
    assert _calibrate(loaded)[key].channel.times == pytest.approx((0., 7.4))
    assert loaded.schedule([key]).total_duration == pytest.approx(6.4)
    fit.sequence.delay("q", 8.)
    assert fit.channel.times == pytest.approx((0., 5.537))


@pytest.mark.parametrize("width, declared, end", [(1.2, None, 4.), (5.4, 4.6, 6.4)])
def test_a_fitted_pulse_can_shorten_or_extend_the_program(width, declared, end):
    q = _qubit()
    chip = Chip([q])
    chip.wire(ChargeDrive(q, label="x"))
    gates = PulseGateSet(chip, ["q"])
    seq, pulse = _pulse(chip, 3.)
    seq.delay("q", 1.)
    angle = np.pi * .05 * width
    ideal = np.cos(angle) * np.eye(2) - 1j * np.sin(angle) * np.array([[0, 1], [1, 0]])
    key = ("P", ("q",))
    gates.add(NativeGate(*key, seq, knobs={"width": Knob(pulse, "duration")}, seeds=[{"width": width}],
                         ideal=ideal, duration=declared))
    fit = _calibrate(gates)[key]
    assert fit.knobs["width"].value == pytest.approx(width)
    np.testing.assert_allclose(fit.block, ideal, rtol=0, atol=2e-7)
    assert fit.channel.times == pytest.approx((0., end))
    assert gates.entry(*key).duration == pytest.approx(end)
    assert gates.schedule([key, key]).scheduled_ops[1].start_time == pytest.approx(end)
    assert gates.unitary([key, key]).duration == pytest.approx(2 * end)


@pytest.mark.parametrize("suppress", [False, True])
def test_a_switch_can_deliver_a_field_later_than_the_shifted_template(suppress):
    class Switch(SignalTransform):
        def apply(self, signals):
            out = {}
            for key, signal in signals.items():
                if abs(signal.evaluate(.5)) < 1e-12:
                    out[key] = signal.shifted(2.25)
                elif not suppress:
                    out[key] = signal
            return out

    q = _qubit()
    chip = Chip([q])
    chip.wire(ChargeDrive(q, label="x"), signal_chain=[Switch()])
    gates = PulseGateSet(chip, ["q"])
    seq, _ = _pulse(chip, 2., .125)
    key = ("P", ("q",))
    gates.add(NativeGate(*key, seq, duration=3., ideal="SX"))
    assert _calibrate(gates)[key].channel.times == (0., 3.)
    assert not gates.entry(*key).covariant
    circuit = [("IDLE", "q", 4.), key]
    assert gates.schedule(circuit).total_duration == 7.
    unitary = gates.unitary(circuit)
    run = gates.run(circuit, dissipation=False)
    assert unitary.duration == run.result.t1 == 8.25
    # A resonant quarter turn gives sin²(π × 0.125 × 2), independent of the carrier's delayed phase.
    assert abs(unitary.computational[1, 0]) ** 2 == pytest.approx(.5, abs=2e-7)
    assert run.probabilities["1"] == pytest.approx(.5, abs=2e-7)


@pytest.mark.validation
@pytest.mark.parametrize("invert", [False, True])
def test_a_second_line_can_change_the_first_pulse_even_in_a_different_gate(invert):
    class Route(SignalTransform):
        def apply(self, signals):
            delay = any(line == "y" for line, _ in signals) != invert
            return {k: v.shifted(4.8125) if k[0] == "x" and delay else v for k, v in signals.items()}

    q, r = _qubit(), _qubit("r", 4.9)
    chip = Chip([q, r])
    chip.wire(ChargeDrive(q, label="x"), ChargeDrive(r, label="y"), signal_chain=[Route()])
    gates = PulseGateSet(chip, ["q", "r"])
    a, b, pair = ("A", ("q",)), ("B", ("r",)), ("PAIR", ("q", "r"))
    first, _ = _pulse(chip, 3.125, .16)
    both, _ = _pulse(chip, 3.125, .16)
    second = QuantumSequence(chip)
    for seq in (second, both):
        seq.schedule("y", envelope=Square(duration=2., amplitude=.25), freq=4.9, phase=-np.pi / 2)
    x = np.array([[0, 1], [1, 0]])
    gates.add(NativeGate(*a, first, duration=4.5, ideal=x))
    gates.add(NativeGate(*b, second, duration=2.25, ideal=x))
    gates.add(NativeGate(*pair, both, duration=4.5, ideal=np.kron(x, x)))
    fit = _calibrate(gates)[pair]
    # A resonant square with amplitude × duration = 1/2 gives −iX. Delaying the carrier
    # by L turns the raising element by exp(2πifL), even on a pulse in an earlier gate.
    for circuit in ([a], [a, ("IDLE", "r", 9.), b], [a, b], [b, a], [pair], [a]):
        active = circuit != [a]
        delay = 4.8125 if active != invert else 0.
        phase = np.exp(2j * np.pi * 5.107 * delay)
        expected = np.kron(-1j * np.array([[0, phase.conjugate()], [phase, 0]]), -1j * x if active else np.eye(2))
        end = 11.25 if len(circuit) > 2 else max(4.5, 3.125 + delay)
        if circuit == [pair]:
            assert fit.channel.times == (0., end)
            assert gates.entry(*pair).duration == end
            np.testing.assert_allclose(fit.block, expected, rtol=0, atol=2e-7)
        unitary = gates.unitary(circuit)
        run = gates.run(circuit, dissipation=False)
        assert unitary.duration == run.result.t1 == end
        assert unitary.solves == 1
        np.testing.assert_allclose(unitary.computational, expected, rtol=0, atol=2e-7)
        np.testing.assert_allclose(run.state, expected[:, 0], rtol=0, atol=2e-7)


@pytest.mark.unit
def test_a_switch_can_reach_a_spectator_only_when_two_lines_are_present(monkeypatch):
    from quchip.algebra.canonical import CanonicalOperator

    class Route(SignalTransform):
        def apply(self, signals):
            return {**signals, ("z", 0): signals["x", 0]} if ("y", 1) in signals else signals

    q, r, s = _qubit(), _qubit("r", 4.9), _qubit("s", 4.8)
    chip = Chip([q, r, s])
    chip.wire(ChargeDrive(q, label="x"), ChargeDrive(r, label="y"), ChargeDrive(s, label="z"),
              signal_chain=[Route()])
    gates = PulseGateSet(chip, ["q", "r", "s"])
    seq, _ = _pulse(chip, 1.)
    seq.schedule("y", envelope=Square(duration=1., amplitude=.025), freq=4.9)
    native = NativeGate("P", ("q", "r"), seq, ideal=np.eye(4))
    to_dense = CanonicalOperator.to_dense

    def local_only(operator):
        # Local band decomposition reads the dense 2 × 2 charge matrix.
        assert operator.shape == (2, 2) and operator.layout == "dense"
        return to_dense(operator)

    monkeypatch.setattr(CanonicalOperator, "to_dense", local_only)
    assert gates.spectators_of(native) == ("s",)


def test_binding_a_switch_checks_timing_again_at_each_placement():
    class Switch(SignalTransform):
        latency: float = parameter(default=0.)

        def apply(self, signals):
            return {k: v.shifted(self.latency) if abs(v.evaluate(.5)) < 1e-12 else v for k, v in signals.items()}

    q = _qubit()
    chip = Chip([q])
    chip.wire(ChargeDrive(q, label="x"), signal_chain=[Switch()])
    gates = PulseGateSet(chip, ["q"])
    key = ("P", ("q",))
    gates.add(NativeGate(*key, _pulse(chip, 2., .125)[0], duration=3., ideal="SX"))
    _calibrate(gates)
    bound = gates.with_params({"control.0.latency": 2.25})
    assert bound.unitary([key]).duration == 3.
    circuit = [("IDLE", "q", 4.), key]
    for evaluate in (bound.run, bound.unitary):
        with pytest.raises(ValueError, match="time window.*moves"):
            evaluate(circuit)
    assert gates.with_params({}).unitary(circuit).duration == 7.


@pytest.mark.parametrize("original,bound,delay", [(0., 2.25, 0.), (0., .25, .125), (2.25, 0., .125)])
def test_a_drive_override_must_keep_its_window_at_later_placements(original, bound, delay):
    class RoutedDrive(ChargeDrive):
        latency: float = parameter(default=0., kw_only=True)

        def signal(self, pulse, target):
            signal = super().signal(pulse, target)
            return signal.shifted(self.latency if pulse.start_time > 0. else 0.)

    q = _qubit()
    chip = Chip([q])
    chip.wire(RoutedDrive(q, label="x", latency=original), signal_chain=[Delay("x", delay)] if delay else [])
    gates = PulseGateSet(chip, ["q"])
    key = ("P", ("q",))
    gates.add(NativeGate(*key, _pulse(chip, 2., .125)[0], duration=3., ideal="SX"))
    assert _calibrate(gates)[key].channel.times == (0., 3.)
    circuit = [("IDLE", "q", 4.), key]
    for model in (gates, gates.with_params({"drive.x.latency": original})):
        unitary = model.unitary(circuit)
        result = model.run(circuit, dissipation=False)
        assert unitary.duration == result.result.t1 == max(7., 6. + delay + original)
        assert unitary.solves == 1 and model.unitary(circuit).solves == 0
        # A full quarter turn gives sin²(π/4) for any fixed line delay.
        assert abs(unitary.computational[1, 0]) ** 2 == pytest.approx(.5, abs=2e-7)
        assert result.probabilities["1"] == pytest.approx(.5, abs=2e-7)

    changed = gates.with_params({"drive.x.latency": bound})
    assert changed.unitary([key]).duration == 3.
    for evaluate in (changed.unitary, changed.run):
        with pytest.raises(ValueError, match="time window.*moves"):
            evaluate(circuit)
    assert changed.unitary([key]).duration == 3.


def test_a_pulse_binding_must_leave_the_delivery_window_fixed_even_inside_a_longer_gate():
    import jax

    class Lag(SignalTransform):
        def apply(self, signals):
            return {k: v.shifted(abs(v.evaluate(.5, xp=jax.numpy))) for k, v in signals.items()}

    q = _qubit()
    chip = Chip([q])
    chip.wire(ChargeDrive(q, label="x"), signal_chain=[Lag()])
    gates = PulseGateSet(chip, ["q"])
    key = ("P", ("q",))
    gates.add(NativeGate(*key, _pulse(chip, 2., .125)[0], duration=4.5, ideal="SX"))
    _calibrate(gates)

    def duration(amplitude):
        return gates.with_params({"P[q].pulse.0.amplitude": amplitude}).unitary([key]).duration

    assert duration(.125) == 4.5
    with pytest.raises(ValueError, match="time window.*moves"):
        duration(.12)
    with pytest.raises(ValueError, match="concrete time window"):
        jax.make_jaxpr(duration)(.125)


def test_a_virtual_native_has_no_elapsed_time_or_dynamical_evolution():
    chip = Chip([_qubit()])
    gates = PulseGateSet(chip, ["q"])
    seq = QuantumSequence(chip)
    seq.vz("q", .27)
    key = ("V", ("q",))
    expected = np.diag(np.exp([.135j, -.135j]))
    gates.add(NativeGate(*key, seq, duration=0., ideal=expected))
    fit = _calibrate(gates)[key]
    assert fit.fit_duration == 0.
    assert GateCalibration(**_public_fields(fit)).channel.times == (0., 0.)
    assert fit.channel.times == (0., 0.)
    assert fit.solves == 0 and fit.history.shape == (0, 2)
    np.testing.assert_allclose(fit.block, expected, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(fit.channel.leakage, 0.)
    entry = gates.entry(*key)
    assert entry.duration == entry.defect == 0. and not entry.pieces
    composed = gates.unitary([key, key])
    assert composed.duration == composed.solves == 0
    np.testing.assert_array_equal(composed.full, np.eye(2))
    np.testing.assert_allclose(composed.computational, expected @ expected, rtol=0, atol=1e-15)
    start = np.array([1., 1j]) / np.sqrt(2)
    np.testing.assert_allclose(gates.run([key], start).state, expected @ start, rtol=0, atol=1e-15)


def test_calibration_channel_is_coherent_on_a_lossy_chip():
    chip = Chip([_qubit(T1=91.)])
    gates = PulseGateSet(chip, ["q"])
    key = ("HOLD", ("q",))
    gates.add(NativeGate(*key, QuantumSequence(chip), duration=7.3, ideal=np.eye(2)))
    channel = _calibrate(gates)[key].channel
    assert channel.times == (0., 7.3)
    np.testing.assert_allclose(channel.superoperator, np.eye(4), rtol=0, atol=1e-12)
    np.testing.assert_allclose(channel.leakage, 0., rtol=0, atol=1e-12)
    run = gates.run([key, ("IDLE", "q", 1.6), key], "1")
    assert run.probabilities["1"] == pytest.approx(np.exp(-16.2 / 91.), abs=1e-9)


@pytest.mark.validation
@pytest.mark.parametrize("lag", [0., 15.5])
def test_two_detuned_square_pulses_interfere_across_the_reserved_idle(lag):
    """A delay shifts both fields equally. Only the scheduled spacing enters the fringe."""
    q = _qubit()
    chip = Chip([q])
    chip.wire(ChargeDrive(q, label="x"), signal_chain=[Delay("x", lag)])
    gates = PulseGateSet(chip, ["q"])
    width, period, delta, rate = 9.625, 23.125, .017, .025
    seq, _ = _pulse(chip, width, rate, delta)
    key = ("P", ("q",))
    gates.add(NativeGate(*key, seq, duration=period, ideal="SX"))
    end = max(period, width + lag)
    assert _calibrate(gates)[key].channel.times == (0., end)
    # In the carrier frame the traceless square Hamiltonian is π(rate X − delta Z).
    # The free evolution between squares is exp(i phase Z), up to a common phase.
    omega = np.hypot(rate, delta)
    angle = np.pi * width * omega
    phase = np.pi * (period - width) * delta
    fringe = np.cos(angle) * np.cos(phase) - delta / omega * np.sin(angle) * np.sin(phase)
    excited = (2 * rate / omega * np.sin(angle) * fringe) ** 2
    for policy in ("serial", "asap"):
        circuit = [key, key]
        schedule = gates.schedule(circuit, policy=policy)
        assert [op.start_time for op in schedule.scheduled_ops] == [0., period]
        assert schedule.total_duration == 2 * period
        unitary = gates.unitary(circuit, policy=policy)
        run = gates.run(circuit, policy=policy, dissipation=False)
        assert unitary.duration == run.result.t1 == period + end
        # The square edges introduce integration error at the default relative tolerance of 1e−8.
        assert abs(unitary.computational[1, 0]) ** 2 == pytest.approx(excited, abs=2e-7)
        assert run.probabilities["1"] == pytest.approx(excited, abs=2e-7)
