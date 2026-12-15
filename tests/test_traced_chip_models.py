"""Traced chip models on the diagonal layout: their terms, frames and caches against the calls with numbers."""

from __future__ import annotations

import tracemalloc
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quchip import (
    RWA,
    Capacitive,
    ChargeDrive,
    Chip,
    Coupling,
    DuffingTransmon,
    Exact,
    ExcitationCutoff,
    PortNetwork,
    QuantumSequence,
    Resonator,
    Square,
)
from quchip.algebra import diagonals
from quchip.control.field import CoherentInput
from tests.test_diagonal_layout import _tracers
from tools import write_refactor_references as references


def _positions(operator: Any) -> set[tuple[int, int]]:
    """The entries of a canonical operator, from its values for numbers and from its structure for traced values."""
    if not isinstance(operator.values, jax.core.Tracer):
        rows, columns = np.nonzero(np.asarray(operator.to_dense()))
    elif operator.layout == "csr":
        columns = np.asarray(operator.indices)
        rows = np.repeat(np.arange(operator.shape[0]), np.diff(np.asarray(operator.indptr)))
    else:
        assert operator.layout == "dia"
        support = operator.support
        if support is None:
            support = diagonals.inside(operator.offsets, operator.shape[0])
        index, columns = np.nonzero(support)
        rows = columns - np.asarray(operator.offsets)[index]
    return set(zip(rows.tolist(), columns.tolist()))


REFERENCE_CHIPS = {
    "transmon_resonator": references.transmon_resonator,
    "two_transmons": references.two_transmons,
    "charge_transmon": references.charge_transmon,
    "ported_resonator": references.ported_resonator,
    "bus_pair": references.bus_pair,
}


def _charges(operator: Any) -> set[tuple[int, ...]]:
    """The level changes, column minus row on each subsystem, of the entries of a canonical operator."""
    rows, columns = (np.asarray(part, dtype=int) for part in zip(*sorted(_positions(operator))))
    changes = np.stack(np.unravel_index(columns, operator.dims)) - np.stack(np.unravel_index(rows, operator.dims))
    return {tuple(int(change) for change in column) for column in changes.T}


def _terms(resolved: Any, xp: Any) -> dict[str, list[Any]]:
    """Each term of a resolved model: its complex operator, its carrier, its signal at 0.05 ns, and the frame."""
    signals = [term.time_dependence.signal for term in resolved.dynamic_terms]
    return {
        "static": [xp.asarray(term.coefficient) * xp.asarray(term.operator.to_dense())
                   for term in resolved.static_terms],
        "dynamic": [xp.asarray(term.operator.to_dense()) for term in resolved.dynamic_terms],
        "carrier": [xp.asarray(signal.sign * signal.freq, dtype=float) for signal in signals],
        # 0.05 ns separates two carriers that differ by 10 GHz, which 0, 3.7 and 9 ns do not.
        "signal": [xp.asarray(signal.evaluate(0.05, xp=xp), dtype=complex) for signal in signals],
        "frame": [xp.asarray(value, dtype=float) for value in resolved.resolved_frame.frequencies.values()],
    }


@pytest.mark.parametrize("name", [
    pytest.param("two_transmons", marks=pytest.mark.validation),
    pytest.param("ported_resonator", marks=pytest.mark.e2e),
    pytest.param("transmon_resonator", marks=pytest.mark.validation),
    pytest.param("charge_transmon", marks=pytest.mark.validation),
    pytest.param("bus_pair", marks=pytest.mark.validation),
])
def test_traced_model_of_a_reference_chip_has_the_terms_of_its_numbers(name: str) -> None:
    """Eagerly and under jit, each rotating-frame traced term has the operator, charge and carrier of its numbers."""
    chip = REFERENCE_CHIPS[name]()
    paths = [path for path, value in chip.parameters.items() if value is not None]
    point = jnp.asarray([chip.parameters[path] for path in paths], dtype=float)
    reference = chip.resolve(frame="rotating")
    wanted = _terms(reference, np)
    seen: list[Any] = []

    def traced(values: Any) -> Any:
        seen.append(chip.with_params(dict(zip(paths, list(values)))).resolve(frame="rotating"))
        return _terms(seen[-1], jnp)

    eager, _ = jax.jvp(traced, (point,), (jnp.ones_like(point),))
    compiled = jax.jit(traced)(point)
    for resolved in seen:
        assert list(resolved.resolved_frame.frequencies) == list(reference.resolved_frame.frequencies)
        assert len(resolved.dynamic_terms) == len(reference.dynamic_terms)
        for got, term in zip(resolved.dynamic_terms, reference.dynamic_terms, strict=True):
            assert got.operator.layout in ("dia", "csr") or name in ("charge_transmon", "ported_resonator")
            assert _positions(got.operator) == _positions(term.operator)
            assert _charges(got.operator) == _charges(term.operator)
            assert type(got.time_dependence.signal) is type(term.time_dependence.signal)
    for got in (eager, compiled):
        assert {key: len(parts) for key, parts in got.items()} == {key: len(parts) for key, parts in wanted.items()}
        for key, parts in wanted.items():
            for one, other in zip(got[key], parts, strict=True):
                scale = max(float(np.max(np.abs(other), initial=0.0)), 1e-300)
                np.testing.assert_allclose(np.asarray(one), other, rtol=0, atol=1e-12 * scale, err_msg=key)


def _lab_generator(resolved: Any, time: float, xp: Any, labels: tuple[str, ...] = ("a", "b")) -> Any:
    """The generator of a model of two-level devices at one time, transformed back to the lab frame."""
    frame = [xp.asarray(resolved.resolved_frame.frequencies[label]) for label in labels]
    levels = np.stack(np.unravel_index(np.arange(2 ** len(labels)), (2,) * len(labels)))
    # A device at level n has the phase 2 pi f n t in its frame, in rad for f in GHz and t in ns.
    phase = 2 * np.pi * time * sum(frequency * level for frequency, level in zip(frame, levels))
    generator = sum(xp.asarray(term.coefficient) * xp.asarray(term.operator.to_dense())
                    for term in resolved.static_terms)
    for term in resolved.dynamic_terms:
        generator = generator + (xp.asarray(term.time_dependence.signal.evaluate(time, xp=xp))
                                 * xp.asarray(term.operator.to_dense()))
    return xp.exp(-1j * phase)[:, None] * generator * xp.exp(1j * phase)[None, :] + xp.diag(phase / time)


@pytest.mark.e2e
def test_traced_coupling_with_a_known_structure_plans_the_frame_of_its_numbers() -> None:
    """Under jit, z * from_array(M) plans the frames (5, 6) of its numbers, and from_array(z * M) keeps (5, 5)."""
    matrix = np.kron(np.eye(2), np.array([[0, 1], [1, 0]], dtype=complex))
    wanted = 2 * np.pi * (np.diag([0.0, 6.0, 5.0, 11.0]) + 0.03 * matrix)

    def resolved(z: Any, traced_matrix: bool) -> Any:
        a = Resonator(freq=5.0, levels=2, label="a")
        b = Resonator(freq=6.0, levels=2, label="b")
        a.reference_freq, b.reference_freq = 5.0, 6.0

        def interaction(first: Any, second: Any, algebra: Any) -> Any:
            if traced_matrix:
                return algebra.from_array(z * jnp.asarray(matrix), dims=[[2, 2], [2, 2]])
            return z * algebra.from_array(matrix, dims=[[2, 2], [2, 2]])

        chip = Chip([a, b], [Coupling(a, b, g=1.0, interaction=interaction, label="ab")], approximation=Exact())
        return chip.resolve(frame="auto")

    for traced_matrix, frames, count in ((False, (5.0, 6.0), 2), (True, (5.0, 5.0), 6)):
        numbers = resolved(0.03, traced_matrix)
        # 0.05 ns separates the carriers. At 0, 3.7 and 9 ns a carrier f equals f + 10 GHz.
        np.testing.assert_allclose(_lab_generator(numbers, 0.05, np), wanted, rtol=0, atol=1e-12)
        seen: list[Any] = []

        def lab(z: Any) -> Any:
            seen.append(resolved(z, traced_matrix))
            return _lab_generator(seen[-1], 0.05, jnp)

        np.testing.assert_allclose(np.asarray(jax.jit(lab)(0.03)), wanted, rtol=0, atol=1e-12)
        got = seen[0].resolved_frame.frequencies
        assert [float(got[label]) for label in ("a", "b")] == list(frames)
        assert len(seen[0].dynamic_terms) == count
        assert [float(numbers.resolved_frame.frequencies[label]) for label in ("a", "b")] == [5.0, 6.0]
        assert len(numbers.dynamic_terms) == 2


@pytest.mark.e2e
def test_traced_tone_amplitudes_plan_the_frame_of_the_first_tone() -> None:
    """Tones at 5.2 and 5.0 GHz with amplitudes 0.01 and 0.05 plan 5.0 GHz with numbers and 5.2 GHz when traced."""
    def resolved(first: Any, second: Any) -> Any:
        resonator = Resonator(freq=5.1, levels=2, label="r")
        chip = Chip([resonator])
        drive = ChargeDrive(resonator, label="d")
        chip.wire(drive)
        sequence = QuantumSequence(chip)
        sequence.schedule(drive, envelope=Square(duration=40.0, amplitude=first), freq=5.2)
        sequence.schedule(drive, envelope=Square(duration=40.0, amplitude=second), freq=5.0)
        return sequence.resolve(frame="auto")

    numbers = resolved(0.01, 0.05)
    seen: list[Any] = []

    def lab(amplitudes: Any) -> Any:
        seen.append(resolved(amplitudes[0], amplitudes[1]))
        # One time in each tone.
        return (jnp.asarray(seen[-1].resolved_frame.frequencies["r"], dtype=float),
                jnp.stack([_lab_generator(seen[-1], time, jnp, ("r",)) for time in (7.3, 47.3)]))

    frame, generators = jax.jit(lab)(jnp.asarray([0.01, 0.05]))
    # A traced amplitude gives its tone an unknown weight, and the first tone defined sets the frame.
    assert float(numbers.resolved_frame.frequencies["r"]) == 5.0 and float(frame) == 5.2
    assert len(seen[0].dynamic_terms) == len(numbers.dynamic_terms) == 4
    for time, generator in zip((7.3, 47.3), np.asarray(generators), strict=True):
        wanted = _lab_generator(numbers, time, np, ("r",))
        assert abs(wanted[0, 1]) > 1e-3
        np.testing.assert_allclose(generator, wanted, rtol=0, atol=1e-12)


@pytest.mark.e2e
@pytest.mark.parametrize("position", [(1, 2), (0, 3)])
def test_band_below_the_pruning_bound_differs_between_numbers_and_a_traced_call(position: tuple[int, int]) -> None:
    """A band of 5e-13 GHz beside a unit term: RWA gives 0 against the band it keeps, Exact -2 pi g against 2 pi g."""
    exchange = 5e-13
    matrix = np.zeros((4, 4), dtype=complex)
    matrix[3, 3], matrix[position], matrix[position[::-1]] = 1.0, exchange, exchange
    # RWA keeps the exchange band at (01, 10) and rejects the band at (00, 11), which then is zero in both calls.
    kept = 2 * np.pi * exchange if position == (1, 2) else 0.0

    def element(strength: Any, approximation: Any, xp: Any) -> Any:
        a = Resonator(freq=5.0, levels=2, label="a")
        b = Resonator(freq=6.0, levels=2, label="b")
        coupling = Coupling(a, b, g=strength, label="ab",
                            interaction=lambda first, second, bk: bk.from_array(matrix, dims=[[2, 2], [2, 2]]))
        model = Chip([a, b], [coupling], approximation=approximation).resolve(frame="auto")
        # At 0.5 ns each band between the frames 5 and 6 GHz has the phase pi or 11 pi, so exp(i phase) = -1.
        return _lab_generator(model, 0.5, xp)[position]

    for approximation, wanted, traced_wanted in (
            (RWA(), 0.0, kept), (Exact(), -2 * np.pi * exchange, 2 * np.pi * exchange)):
        numbers = element(1.0, approximation, np)
        traced = complex(jax.jit(lambda strength: element(strength, approximation, jnp))(1.0))
        assert numbers == pytest.approx(wanted, abs=1e-24) and traced == pytest.approx(traced_wanted, abs=1e-24)


@pytest.mark.e2e
def test_band_of_known_entries_below_the_pruning_bound_is_a_frame_constraint_only_when_traced() -> None:
    """A unit |11><11| term and an exchange of 5e-13 GHz under Exact: frames (5, 6) with numbers, (5, 5) traced."""
    matrix = np.zeros((4, 4), dtype=complex)
    matrix[3, 3], matrix[1, 2], matrix[2, 1] = 1.0, 5e-13, 5e-13

    def frames(strength: Any, xp: Any) -> Any:
        a = Resonator(freq=5.0, levels=2, label="a")
        b = Resonator(freq=6.0, levels=2, label="b")
        coupling = Coupling(a, b, g=strength, label="ab",
                            interaction=lambda first, second, bk: bk.from_array(matrix, dims=[[2, 2], [2, 2]]))
        model = Chip([a, b], [coupling], approximation=Exact()).resolve(frame="auto")
        return [xp.asarray(model.resolved_frame.frequencies[label], dtype=float) for label in ("a", "b")]

    assert [float(frame) for frame in frames(1.0, np)] == [5.0, 6.0]
    assert [float(frame) for frame in jax.jit(lambda strength: frames(strength, jnp))(1.0)] == [5.0, 5.0]


@pytest.mark.e2e
@pytest.mark.parametrize("approximation", [RWA(), Exact()], ids=["rwa", "exact"])
def test_drive_band_below_the_pruning_bound_is_dropped_with_numbers_and_kept_traced(approximation: Any) -> None:
    """A unit square drive of n + g X at 0 GHz, g = 5e-13: the lab element (0, 1) is 0 with numbers, 2 pi g traced."""
    class NumberAndX(ChargeDrive):
        strength: Any = 5e-13

        def hamiltonian(self, device: Any, signal: Any) -> Any:
            op = device._local_ops()
            return signal.i * (op.adag @ op.a + self.strength * (op.a + op.adag))

    def element(strength: Any, xp: Any) -> Any:
        resonator = Resonator(freq=5.0, levels=2, label="r")
        chip = Chip([resonator], approximation=approximation)
        drive = NumberAndX(resonator, label="d")
        drive.strength = strength
        chip.wire(drive)
        sequence = QuantumSequence(chip)
        sequence.schedule(drive, envelope=Square(duration=40.0, amplitude=1.0), freq=0.0)
        return _lab_generator(sequence.resolve(frame="auto"), 7.3, xp, ("r",))[0, 1]

    assert element(5e-13, np) == 0.0
    traced = complex(jax.jit(lambda strength: element(strength, jnp))(5e-13))
    assert traced == pytest.approx(2 * np.pi * 5e-13, abs=1e-24)


@pytest.mark.e2e
def test_traced_carriers_are_planned_as_symbols_and_not_by_their_values() -> None:
    """A traced carrier of 0 GHz sets the frame 0 where numbers give 5.1 GHz, and equal traced carriers do not merge."""
    def resolved(carriers: Any, amplitudes: tuple[float, ...]) -> Any:
        resonator = Resonator(freq=5.1, levels=2, label="r")
        chip = Chip([resonator])
        drive = ChargeDrive(resonator, label="d")
        chip.wire(drive)
        sequence = QuantumSequence(chip)
        for carrier, amplitude in zip(carriers, amplitudes, strict=True):
            sequence.schedule(drive, envelope=Square(duration=40.0, amplitude=amplitude), freq=carrier)
        return sequence.resolve(frame="auto")

    # With numbers a tone at 0 GHz is no constraint, and the reference frequency sets the frame. With numbers
    # the two tones at 5.0 GHz add their weights, 0.05 each, and pass the tone at 5.2 GHz of weight 0.072.
    for carriers, amplitudes, wanted, traced_frame, weight in (
            ((0.0,), (0.02,), 5.1, 0.0, 0.032), ((5.2, 5.0, 5.0), (0.03, 0.025, 0.025), 5.0, 5.2, 0.072)):
        numbers = resolved(carriers, amplitudes)
        seen: list[Any] = []

        def lab(values: Any) -> Any:
            seen.append(resolved(list(values), amplitudes))
            return (jnp.asarray(seen[-1].resolved_frame.frequencies["r"], dtype=float),
                    _lab_generator(seen[-1], 7.3, jnp, ("r",)))

        frame, generator = jax.jit(lab)(jnp.asarray(carriers))
        assert float(numbers.resolved_frame.frequencies["r"]) == wanted and float(frame) == traced_frame
        assert [tone.weight for tone in seen[0].resolved_frame.plan.tones] == [pytest.approx(weight)]
        assert len(seen[0].dynamic_terms) == len(numbers.dynamic_terms)
        reference = _lab_generator(numbers, 7.3, np, ("r",))
        assert abs(reference[0, 1]) > 1e-3
        np.testing.assert_allclose(np.asarray(generator), reference, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", [
    pytest.param("feedline", marks=pytest.mark.e2e),
    pytest.param("cascade_pair", marks=pytest.mark.e2e),
])
def test_traced_port_network_plans_the_frame_and_the_terms_of_its_numbers(name: str) -> None:
    """Under jit with frame="auto", a chip whose port network compiles dense operators has the frame of its numbers."""
    chip = {"feedline": references.feedline, "cascade_pair": references.cascade_pair}[name]()
    paths = [path for path, value in chip.parameters.items() if value is not None]
    point = jnp.asarray([chip.parameters[path] for path in paths], dtype=float)
    seen: list[tuple[int, ...]] = []

    def counts(model: Any) -> tuple[int, ...]:
        return len(model.static_terms), len(model.dynamic_terms), len(model.slh.channels)

    def frames(values: Any) -> Any:
        model = chip.with_params(dict(zip(paths, list(values)))).resolve(frame="auto", approximation=Exact())
        seen.append(counts(model))
        return {label: jnp.asarray(value, dtype=float) for label, value in model.resolved_frame.frequencies.items()}

    numbers = chip.resolve(frame="auto", approximation=Exact())
    traced = jax.jit(frames)(point)
    assert seen == [counts(numbers)] and any(term.origin == "network" for term in numbers.static_terms)
    for label, value in numbers.resolved_frame.frequencies.items():
        assert float(traced[label]) == pytest.approx(float(value), abs=1e-12)


@pytest.mark.e2e
def test_traced_port_network_keeps_a_zero_static_term_only_when_the_traced_value_enters_it() -> None:
    """Two equal cascaded ports on one resonator: a traced rate gives a network term of zeros, a later phase none."""
    def resolved(rate: Any, phase: Any) -> Any:
        resonator = Resonator(freq=5.0, levels=3, label="r")
        network = PortNetwork(label="line")
        first = network.port("p1", target=resonator, rate=rate)
        second = network.port("p2", target=resonator, rate=0.04)
        # The phase shifter comes after both ports, so its phase is in no product of the cascade Hamiltonian.
        shifter = network.phase_shift("phi", phase=phase)
        network.cascade(first, second, shifter)
        network.expose("feedline", input=first.input, output=shifter.output)
        return Chip([resonator], port_network=network).resolve(frame="auto")

    seen: list[list[str]] = []

    def largest(rate: Any, phase: Any) -> Any:
        model = resolved(rate, phase)
        seen.append([term.origin for term in model.static_terms])
        term = model.static_terms[-1]
        return jnp.max(jnp.abs(jnp.asarray(term.coefficient) * jnp.asarray(term.operator.to_dense())))

    assert [term.origin for term in resolved(0.04, 1.0).static_terms] == ["device"]
    assert float(jax.jit(lambda rate: largest(rate, 1.0))(0.04)) == 0.0
    jax.jit(lambda phase: largest(0.04, phase))(1.0)
    assert seen == [["device", "network"], ["device"]]


@pytest.mark.e2e
def test_traced_routing_gain_below_the_zero_test_keeps_the_cascade_constraint() -> None:
    """Two resonators through a beam splitter arm of gain 1e-9: frames (5, 6) with numbers, (5, 5) with a traced eta."""
    def resolved(eta: Any) -> Any:
        a = Resonator(freq=5.0, levels=2, label="a")
        b = Resonator(freq=6.0, levels=2, label="b")
        a.reference_freq, b.reference_freq = 5.0, 6.0
        network = PortNetwork(label="line")
        first = network.port("p1", target=a, rate=1.0)
        second = network.port("p2", target=b, rate=1.0)
        splitter = network.beam_splitter("bs", eta=eta)
        network.cascade(first, splitter.input_terminal("left"))
        network.cascade(splitter.output_terminal("left"), second)
        network.expose("line", input=first.input, output=second.output)
        network.expose("idle", input=splitter.input_terminal("right"), output=splitter.output_terminal("right"))
        return Chip([a, b], port_network=network).resolve(frame="auto")

    def lab(eta: Any) -> Any:
        model = resolved(eta)
        frames = [jnp.asarray(model.resolved_frame.frequencies[label], dtype=float) for label in ("a", "b")]
        return frames, _lab_generator(model, 0.3, jnp)[1, 2]

    # The gain sqrt(eta) = 1e-9 is below 1e-8, the absolute tolerance of the zero test of a call with numbers.
    numbers = resolved(1e-18)
    frames, element = jax.jit(lab)(1e-18)
    assert [float(numbers.resolved_frame.frequencies[label]) for label in ("a", "b")] == [5.0, 6.0]
    assert [float(frame) for frame in frames] == [5.0, 5.0]
    # The cascade term is (gain / 2i) b^dagger a + h.c. in rad/ns, with unit rates: -5e-10 i at (01, 10).
    assert _lab_generator(numbers, 0.3, np)[1, 2] == 0.0
    assert complex(element) == pytest.approx(-5e-10j, abs=1e-22)


@pytest.mark.e2e
def test_gain_below_the_zero_test_still_reaches_the_port_through_the_scattering() -> None:
    """A unit input through a beam splitter arm of gain 1e-9 drives the port with 1e-9 i rad/ns in each call."""
    def element(eta: Any, xp: Any) -> Any:
        resonator = Resonator(freq=5.0, levels=2, label="r")
        network = PortNetwork(label="line")
        port = network.port("p", target=resonator, rate=1.0)
        splitter = network.beam_splitter("bs", eta=eta)
        network.cascade(splitter.output_terminal("left"), port)
        network.expose("line", input=splitter.input_terminal("left"), output=port.output)
        network.expose("idle", input=splitter.input_terminal("right"), output=splitter.output_terminal("right"))
        sequence = QuantumSequence(Chip([resonator], port_network=network))
        sequence.schedule(CoherentInput("line"), envelope=Square(duration=40.0, amplitude=1.0), freq=0.0)
        model = sequence.resolve(frame="auto")
        return xp.asarray(model.slh.scattering)[0, 0], _lab_generator(model, 7.3, xp, ("r",))[0, 1]

    for gain, drive in (element(1e-18, np), jax.jit(lambda eta: element(eta, jnp))(1e-18)):
        assert complex(gain) == pytest.approx(1e-9, abs=1e-22) and complex(drive) == pytest.approx(1e-9j, abs=1e-22)


@pytest.mark.e2e
def test_output_channel_of_a_gain_below_the_zero_test_has_no_carrier_with_numbers() -> None:
    """A splitter of gain 1e-9 after a 5 GHz port, driven at its free input: K_01 is -2e-9 i with numbers, 0 traced."""
    def model(eta: Any) -> Any:
        resonator = Resonator(freq=5.0, levels=2, label="r")
        network = PortNetwork(label="line")
        port = network.port("p", target=resonator, rate=1.0)
        splitter = network.beam_splitter("bs", eta=eta)
        network.cascade(port, splitter.input_terminal("left"))
        network.expose("main", input=port.input, output=splitter.output_terminal("left"))
        network.expose("side", input=splitter.input_terminal("right"), output=splitter.output_terminal("right"))
        sequence = QuantumSequence(Chip([resonator], port_network=network))
        sequence.schedule(CoherentInput("side"), envelope=Square(duration=40.0, amplitude=1.0), freq=0.0)
        return sequence.resolve(frame="auto")

    def summary(eta: Any, xp: Any) -> Any:
        resolved = model(eta)
        assert [term.origin for term in resolved.static_terms] == ["device"]
        # At 0.1 ns the frame of 5 GHz has the phase pi.
        return (xp.asarray(resolved.resolved_frame.frequencies["r"], dtype=float), xp.asarray(resolved.slh.scattering),
                _lab_generator(resolved, 0.1, xp, ("r",))[0, 1])

    frame, scattering, element = summary(1e-18, np)
    traced_frame, traced_scattering, traced_element = jax.jit(lambda eta: summary(eta, jnp))(1e-18)
    assert float(frame) == float(traced_frame) == 5.0
    np.testing.assert_array_equal(np.asarray(traced_scattering), scattering)
    assert complex(element) == pytest.approx(-2e-9j, abs=1e-22) and complex(traced_element) == 0.0


@pytest.mark.e2e
def test_network_shift_below_the_round_off_threshold_is_left_out_with_numbers_and_kept_traced() -> None:
    """Two unit ports on one resonator with 1e-14 rad between them: the shift of |1> is 0 against 1e-14 rad/ns."""
    def shift(phase: Any, xp: Any) -> Any:
        resonator = Resonator(freq=5.0, levels=2, label="r")
        network = PortNetwork(label="line")
        first = network.port("p1", target=resonator, rate=1.0)
        second = network.port("p2", target=resonator, rate=1.0)
        network.cascade(first, network.phase_shift("phi", phase=phase), second)
        network.expose("feedline", input=first.input, output=second.output)
        terms = Chip([resonator], port_network=network).resolve(frame="lab").static_terms
        return sum((xp.asarray(term.coefficient) * xp.asarray(term.operator.to_dense()))[1, 1]
                   for term in terms if term.origin == "network")

    assert shift(1e-14, np) == 0
    assert complex(jax.jit(lambda phase: shift(phase, jnp))(1e-14)) == pytest.approx(1e-14, abs=1e-26)


@pytest.mark.e2e
def test_traced_compact_operator_on_every_diagonal_plans_the_frame_of_its_numbers() -> None:
    """The entries of 1 (x) X + X (x) 1 with a traced value, under ExcitationCutoff(1): frames (5, 6), four terms."""
    rows, columns = np.nonzero(np.kron(np.eye(2), [[0, 1], [1, 0]]) + np.kron([[0, 1], [1, 0]], np.eye(2)))

    def resolved(frequency: Any) -> Any:
        a = Resonator(freq=frequency, levels=2, label="a")
        b = Resonator(freq=6.0, levels=2, label="b")
        a.reference_freq, b.reference_freq = 5.0, 6.0

        def interaction(first: Any, second: Any, algebra: Any) -> Any:
            # Four entries on the four diagonals of a 4 x 4 operator, each 0.006 f_a = 0.03 GHz.
            operator = algebra.compact_operator(rows, columns, 0.006 * frequency * np.ones(rows.size), 4)
            return algebra.from_array(operator, dims=[[2, 2], [2, 2]])

        chip = Chip([a, b], [Coupling(a, b, g=1.0, interaction=interaction, label="ab")], approximation=Exact())
        return chip.with_space(ExcitationCutoff(1)).resolve(frame="auto")

    seen: list[Any] = []
    jax.jit(lambda frequency: (seen.append(resolved(frequency)), frequency)[1])(5.0)
    assert all(term.operator.layout == "dia" for term in seen[0].dynamic_terms)
    for model in (resolved(5.0), seen[0]):
        assert [float(model.resolved_frame.frequencies[label]) for label in ("a", "b")] == [5.0, 6.0]
        assert len(model.dynamic_terms) == 4 and len(model.static_terms) == len(seen[0].static_terms)


def _chain(count: int, levels: int) -> tuple[Chip, list[str], Any]:
    """A chain of transmons with its parameter paths and their values."""
    devices = [DuffingTransmon(freq=5.0 + 0.2 * (index % 2) + 0.03 * index, anharmonicity=-0.25 + 0.005 * index,
                               levels=levels, label=f"q{index}") for index in range(count)]
    links = [Capacitive(devices[index], devices[index + 1], g=0.005 + 0.0005 * index, label=f"c{index}")
             for index in range(count - 1)]
    chip = Chip(devices, links)
    paths = [path for path, value in chip.parameters.items() if value is not None]
    return chip, paths, jnp.asarray([chip.parameters[path] for path in paths], dtype=float)


def _array_sizes(jaxpr: Any) -> list[int]:
    """The number of entries of every array that a traced program makes, with its constants and nested programs."""
    sizes = [int(np.size(constant)) for constant in jaxpr.consts]
    stack = [jaxpr.jaxpr]
    while stack:
        current = stack.pop()
        for equation in current.eqns:
            sizes += [prod(variable.aval.shape) for variable in equation.outvars if hasattr(variable.aval, "shape")]
            for value in equation.params.values():
                inner = getattr(value, "jaxpr", value)
                if hasattr(inner, "eqns"):
                    stack.append(inner)
    return sizes


@pytest.mark.e2e
def test_traced_model_of_a_large_chip_is_sparse_and_its_build_makes_no_dense_array() -> None:
    """At dimension 4,096 each traced term holds diagonals, and no array of the build has 4,096 x 4,096 entries."""
    chip, paths, point = _chain(6, 4)
    dimension = 4 ** 6
    seen: list[Any] = []

    def stored(values: Any) -> Any:
        resolved = chip.with_params(dict(zip(paths, list(values)))).resolve()
        seen.append(resolved)
        return sum(jnp.sum(jnp.real(term.operator.values)) for term in resolved.static_terms)

    # The trace lists every JAX array of the build and of its gradient, and runs none of them.
    tracemalloc.start()
    program = jax.make_jaxpr(jax.value_and_grad(stored))(point)
    host_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    terms = seen[0].static_terms + seen[0].dynamic_terms + seen[0].collapse_terms
    assert terms and all(term.operator.layout == "dia" for term in terms)
    # The main diagonal, and the two exchange diagonals of each of the five couplings.
    assert [np.shape(term.operator.values) for term in seen[0].static_terms] == [(11, dimension)]
    assert max(_array_sizes(program)) < dimension ** 2 // 64
    # One dense complex matrix has 16 bytes for each of its entries. The host holds index arrays only.
    assert host_peak < 16 * dimension ** 2 // 8


def _model_sum(chip: Chip, frame: str) -> Any:
    return jnp.sum(jnp.real(jnp.asarray(chip.resolve(frame=frame).static_terms[0].operator.to_dense())))


_CHIP_CALLS = {
    "rotating": lambda chip: _model_sum(chip, "rotating"),
    "lab": lambda chip: _model_sum(chip, "lab"),
    "freq": lambda chip: jnp.real(chip.freq("q1")),
    "dress": lambda chip: jnp.sum(jnp.real(jnp.asarray(chip.dress().eigenvalues))),
}
# These two compile the longest programs of the traced copy.
_SLOW_CACHE_CASES = {("rotating", False), ("dress", False)}
_TRANSFORMS = {
    "jit": lambda function: jax.jit(function)(1.0),
    "grad": lambda function: jax.value_and_grad(function)(1.0)[0],
    "vmap": lambda function: jax.vmap(function)(jnp.ones(2))[0],
}


@pytest.mark.parametrize(("call", "warm"), [
    pytest.param(call, warm, id=f"{'warm' if warm else 'cold'}-{call}",
                 marks=pytest.mark.validation if (call, warm) in _SLOW_CACHE_CASES else pytest.mark.e2e)
    for warm in (False, True) for call in _CHIP_CALLS
])
def test_chip_holds_no_tracer_after_traced_calls(call: str, warm: bool) -> None:
    """After a call inside jit, grad or vmap, no cache of a chip with numbers holds a traced value."""
    read = _CHIP_CALLS[call]
    wanted = float(read(references.two_transmons()))
    for name, transform in _TRANSFORMS.items():
        chip = references.two_transmons()
        if warm:
            read(chip)
        # The chip holds numbers, and the traced call gives them.
        assert float(transform(lambda x: x * read(chip))) == pytest.approx(wanted, rel=1e-12, abs=1e-12), name
        assert _tracers(chip) == [], name
        # A traced copy leaves the chip as it was, also where dress() refuses the traced copy.
        if call == "dress":
            with pytest.raises(RuntimeError, match="not traceable"):
                transform(lambda g: read(chip.with_params({"g.g": 0.01 * g})))
        else:
            assert np.isfinite(float(transform(lambda g: read(chip.with_params({"g.g": 0.01 * g}))))), name
        assert _tracers(chip) == [], name
        assert float(read(chip)) == pytest.approx(wanted, rel=1e-12, abs=1e-12), name


@pytest.mark.e2e
def test_statics_gradient_of_two_resonators_through_the_diagonal_layout() -> None:
    """Two two-level resonators at 5 and 6 GHz with g = 0.1 GHz under RWA have d f_a / d g = -0.196116135138."""
    a = Resonator(freq=5.0, levels=2, label="a")
    b = Resonator(freq=6.0, levels=2, label="b")
    chip = Chip([a, b], [Capacitive(a, b, g=0.1, label="ab")], approximation=RWA())
    slope = jax.grad(lambda g: jnp.real(chip.with_params({"ab.g": g}).freq("a")))(0.1)
    # f_a = (11 - sqrt(1 + 4 g^2)) / 2 in GHz.
    assert float(slope) == pytest.approx(-0.196116135138, abs=1e-11)
    assert float(chip.freq("a")) == pytest.approx((11.0 - np.sqrt(1.04)) / 2.0, abs=1e-12)


@pytest.mark.validation
def test_statics_gradient_builds_local_terms_and_one_dense_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under jax.grad, Exact statics of three transmons read dense terms on two devices only, and diagonalize once."""
    devices = [DuffingTransmon(freq=5.0 + 0.3 * index, anharmonicity=-0.25, levels=3, label=f"q{index}")
               for index in range(3)]
    links = [Capacitive(devices[index], devices[index + 1], g=0.02, label=f"g{index}") for index in range(2)]
    chip = Chip(devices, links, approximation=Exact())
    dense: list[tuple[int, int]] = []
    solved: list[tuple[int, ...]] = []
    to_dense, eigh = diagonals.to_dense, jnp.linalg.eigh
    monkeypatch.setattr(diagonals, "to_dense", lambda matrix: (dense.append(matrix.shape), to_dense(matrix))[1])
    monkeypatch.setattr(jnp.linalg, "eigh", lambda matrix, *args, **kwargs: (
        solved.append(tuple(matrix.shape)), eigh(matrix, *args, **kwargs))[1])

    def frequency(g: Any) -> Any:
        return jnp.real(chip.with_params({"g0.g": g}).freq("q0"))

    slope = float(jax.grad(frequency)(0.02))
    assert dense and set(dense) == {(9, 9)} and solved == [(27, 27)]
    monkeypatch.undo()
    step = 1e-6
    assert slope == pytest.approx(float(frequency(0.02 + step) - frequency(0.02 - step)) / (2 * step), abs=1e-7)
