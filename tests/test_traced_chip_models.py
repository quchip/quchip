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
    Capacitive,
    ChargeDrive,
    Chip,
    DuffingTransmon,
    Exact,
    PortNetwork,
    QuantumSequence,
    Resonator,
    Square,
)
from quchip.algebra import diagonals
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


@pytest.mark.validation
def test_statics_gradient_builds_local_terms_and_one_dense_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    """The traced coupling stays in diagonals through embedding and the full matrix is diagonalized once."""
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
    assert dense == [] and solved == [(27, 27)]
    monkeypatch.undo()
    step = 1e-6
    assert slope == pytest.approx(float(frequency(0.02 + step) - frequency(0.02 - step)) / (2 * step), abs=1e-7)
