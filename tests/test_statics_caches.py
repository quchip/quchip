"""The statics caches of a chip: what their key holds, and that they keep numbers across JAX traces and backends."""

from __future__ import annotations

import gc
from typing import Any, Iterator

import jax
import numpy as np
import pytest

import quchip
from quchip import RWA, Capacitive, Chip, Coupling, DuffingTransmon, Exact, PortNetwork, QuantumSequence, Resonator
from quchip.algebra import ArrayAlgebra
from quchip.backend import reset_default_backend
from quchip.declarative import DeviceModel, Scalar, parameter
from quchip.declarative.parameters import UNBOUND

pytestmark = pytest.mark.filterwarnings("ignore::quchip.AccuracyWarning")

DYNAMIQS = pytest.mark.optional_backend


class ShiftedMode(DeviceModel):
    """A mode whose Hamiltonian reads a parameter that is defined as a noise parameter."""

    base: Scalar = parameter()
    shift: Scalar = parameter(noise=True)

    def local_hamiltonian(self, op: Any, p: Any) -> Any:
        return (p.base + p.shift) * op.n


class DrawnMode(DeviceModel):
    """A mode whose frequency in GHz is 5 plus a number that jax.random draws from the key 0."""

    def local_hamiltonian(self, op: Any, p: Any) -> Any:
        return (5.0 + jax.random.uniform(jax.random.key(0))) * op.n


def _pair(**options: Any) -> Chip:
    """Two coupled three-level transmons under Exact()."""
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="a", **options.pop("loss", {}))
    b = DuffingTransmon(freq=5.3, anharmonicity=-0.22, levels=3, label="b")
    return Chip([a, b], [Capacitive(a, b, g=0.02, label="g")], approximation=Exact(), **options)


@pytest.fixture
def dynamiqs_default() -> Iterator[None]:
    """Select dynamiqs with set_default_backend() inside a test, and restore the default afterwards."""
    pytest.importorskip("dynamiqs")
    try:
        yield
    finally:
        reset_default_backend()


@pytest.mark.unit
@pytest.mark.parametrize("approximation", [None, Exact()], ids=["sectors", "full"])
def test_statics_follow_a_noise_parameter_that_the_hamiltonian_reads(approximation: Exact | None) -> None:
    """An in-place change of an array-valued noise parameter that enters the Hamiltonian moves the frequency."""
    shift = np.array(0.125)
    options = {} if approximation is None else {"approximation": approximation}
    chip = Chip([ShiftedMode(base=5.0, shift=shift, levels=3, label="q")], **options)
    assert float(chip.freq("q")) == pytest.approx(5.125, abs=1e-12)

    shift[...] = 0.25

    assert float(chip.freq("q")) == pytest.approx(5.25, abs=1e-12)


@pytest.mark.unit
def test_resolved_models_follow_an_array_parameter_edited_in_place() -> None:
    """An in-place change of an array-valued parameter moves resolve() and unresolved_hamiltonian()."""
    from quchip.algebra.array import array_kernel

    shift = np.array(0.125)
    chip = Chip([ShiftedMode(base=5.0, shift=shift, levels=3, label="q")], frame="lab")

    def levels() -> list[float]:
        matrices = [chip.resolve().hamiltonian().matrix(backend=array_kernel()),
                    chip.unresolved_hamiltonian().matrix(backend=array_kernel())]
        return [float(np.real(np.asarray(matrix)[1, 1])) for matrix in matrices]

    assert levels() == pytest.approx([5.125, 5.125], abs=1e-12)
    shift[...] = 0.25
    assert levels() == pytest.approx([5.25, 5.25], abs=1e-12)


def _cascade() -> Chip:
    """Two resonators whose ports one feedline connects in a cascade."""
    a = Resonator(freq=5.0, levels=2, label="a")
    b = Resonator(freq=5.4, levels=2, label="b")
    network = PortNetwork(label="line")
    port_a = network.port("a_port", target=a, rate=0.04)
    port_b = network.port("b_port", target=b, rate=0.03)
    network.cascade(port_a, port_b)
    network.expose("feedline", input=port_a.input, output=port_b.output)
    return Chip([a, b], port_network=network, approximation=Exact())


@pytest.mark.unit
def test_dress_reads_the_keys_of_its_components_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cold dress() builds the key of the statics once, and a warm one compiles and diagonalizes nothing."""
    import quchip.analysis.chip_analysis as analysis
    import quchip.declarative.parameters as parameters
    import quchip.engine.assembly as assembly
    from quchip.chip.port_network import PortNetwork as Network

    calls = {"fingerprint": 0, "network": 0, "compile": 0, "solve": 0}

    def counted(name: str, function: Any) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            calls[name] += 1
            return function(*args, **kwargs)
        return call

    monkeypatch.setattr(parameters, "component_fingerprint", counted("fingerprint", parameters.component_fingerprint))
    monkeypatch.setattr(Network, "fingerprint", counted("network", Network.fingerprint))
    for module in (analysis, assembly):
        monkeypatch.setattr(module, "compiled_network", counted("compile", module.compiled_network))
    monkeypatch.setattr(ArrayAlgebra, "eigensystem_data", counted("solve", ArrayAlgebra.eigensystem_data))
    chip = _cascade()

    cold = chip.dress()
    # The key of the statics and the key of the unresolved Hamiltonian each read the two devices once.
    assert calls == {"fingerprint": 4, "network": 1, "compile": 2, "solve": 1}
    calls.update(dict.fromkeys(calls, 0))
    assert chip.dress() is cold
    assert calls == {"fingerprint": 2, "network": 1, "compile": 0, "solve": 0}
    calls.update(dict.fromkeys(calls, 0))
    assert float(chip.freq("a")) == pytest.approx(float(cold.eigenvalues[cold.state_map[(1, 0)]] - cold.eigenvalues[0]))
    assert calls["fingerprint"] == 2 and calls["network"] == 1 and calls["solve"] == 0


@pytest.mark.e2e
def test_statics_of_one_chip_serve_two_separate_traces() -> None:
    """Two jax.grad traces that write a traced value to one chip give its derivative, and leave numbers behind."""
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="a")
    b = DuffingTransmon(freq=5.3, anharmonicity=-0.22, levels=3, label="b")
    chip = Chip([a, b], [Capacitive(a, b, g=0.02, label="g")], approximation=Exact())
    reference = float(chip.freq("a"))

    def frequency(value: Any) -> Any:
        a.freq = value
        matrix = chip.resolve(frame="lab").hamiltonian().matrix()
        return chip.freq("a") + 0.0 * jax.numpy.real(jax.numpy.asarray(matrix)[1, 1])

    slopes = [float(jax.grad(frequency)(value)) for value in (5.0, 5.1)]

    def central(value: float, step: float = 1e-6) -> float:
        return float(frequency(value + step) - frequency(value - step)) / (2 * step)

    assert slopes == pytest.approx([central(5.0), central(5.1)], abs=1e-8)
    assert slopes[0] != pytest.approx(slopes[1], abs=1e-4)
    a.freq = 5.0
    assert float(chip.freq("a")) == reference
    assert isinstance(chip.dress().eigenvalues, np.ndarray)


@pytest.mark.unit
def test_unbound_loss_rate_keeps_the_statics_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    """With T1 left unbound, a second dressed frequency reuses the eigensystem of the first."""
    solved = []
    solve = ArrayAlgebra.eigensystem_data
    monkeypatch.setattr(ArrayAlgebra, "eigensystem_data", lambda self, op: solved.append(1) or solve(self, op))
    chip = _pair(loss={"T1": UNBOUND})

    frequencies = [float(chip.freq("a")), float(chip.freq("b"))]

    assert len(solved) == 1
    assert frequencies[0] == pytest.approx(4.998631754699323, abs=1e-12)


@pytest.mark.e2e
@DYNAMIQS
def test_cached_statics_keep_no_value_of_a_trace(dynamiqs_default: None) -> None:
    """Numbers cached before jax.jit read them stay NumPy numbers after the trace ends."""
    chip = _pair()
    frequency = float(chip.freq("a"))
    energies = np.asarray(chip.dress().eigenvalues)
    quchip.set_default_backend("dynamiqs")

    doubled = jax.jit(lambda x: x * chip.freq("a") + 0.0 * chip.dress().eigenvalues[1])(2.0)
    slope = jax.jit(jax.grad(lambda x: x * chip.kerr_matrix().values[0, 1]))(2.0)

    assert float(doubled) == pytest.approx(2 * frequency, abs=1e-12)
    assert float(chip.freq("a")) == frequency == pytest.approx(4.998631754699323, abs=1e-12)
    assert float(chip.kerr_matrix().values[0, 1]) == pytest.approx(float(slope), abs=1e-12)
    dressed = chip.dress()
    assert isinstance(dressed.eigenvalues, np.ndarray)
    np.testing.assert_array_equal(np.asarray(dressed.eigenvalues), energies)


@pytest.mark.e2e
@DYNAMIQS
@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_label_state_from_cached_numbers_takes_a_traced_start_time(warm: bool) -> None:
    """Inside jax.jit, the dressed initial state of a chip with numbers at a traced start time is the concrete one."""
    def state(chip: Chip, start: Any) -> Any:
        problem = QuantumSequence(chip).build_problem(jax.numpy.stack([start, start + 1.0]), initial_state={"a": 1})
        return jax.numpy.asarray(problem.initial_state.to_jax())

    wanted = np.asarray(state(_pair(backend="dynamiqs", frame="rotating"), jax.numpy.asarray(0.7)))
    chip = _pair(backend="dynamiqs", frame="rotating")
    if warm:
        chip.resolve()
    np.testing.assert_allclose(np.asarray(jax.jit(lambda start: state(chip, start))(0.7)), wanted, rtol=0, atol=1e-12)


@pytest.mark.e2e
@DYNAMIQS
def test_resolved_model_keeps_no_value_of_a_trace(dynamiqs_default: None) -> None:
    """resolve() and both Hamiltonians return the numbers of a new chip after jax.jit read them."""
    from quchip.algebra.array import array_kernel

    kernel = array_kernel()

    def numbers(chip: Chip) -> Any:
        matrices = [
            chip.resolve(frame="rotating").hamiltonian().matrix(t=0.0, backend=kernel),
            chip.hamiltonian().matrix(backend=kernel),
            chip.unresolved_hamiltonian().matrix(backend=kernel),
        ]
        return sum(jax.numpy.real(jax.numpy.asarray(matrix)[1, 3] + jax.numpy.asarray(matrix)[4, 4])
                   for matrix in matrices)

    warm, cold = _pair(), _pair()
    reference = float(numbers(warm))
    quchip.set_default_backend("dynamiqs")

    for chip in (warm, cold):
        assert float(jax.jit(lambda x: x * numbers(chip))(2.0)) == pytest.approx(2 * reference, abs=1e-12)
        assert float(numbers(chip)) == reference
        assert isinstance(chip.resolve().dress().eigenvalues, np.ndarray)


@pytest.mark.e2e
@DYNAMIQS
def test_lab_frame_propagator_of_a_cascade_runs_twice_on_dynamiqs() -> None:
    """A second propagator call reads the cached all-ground label, which stands for the bare vacuum."""
    pytest.importorskip("dynamiqs")
    a = Resonator(freq=5.0, levels=2, label="a")
    b = Resonator(freq=5.4, levels=2, label="b")
    network = PortNetwork(label="line")
    port_a = network.port("a_port", target=a, rate=0.04)
    port_b = network.port("b_port", target=b, rate=0.03)
    network.cascade(port_a, port_b)
    network.expose("feedline", input=port_a.input, output=port_b.output)
    sequence = QuantumSequence(Chip([a, b], port_network=network, approximation=Exact(), backend="dynamiqs"))

    first = sequence.propagator([0.0, 0.01], frame="lab", dissipation=False)
    second = sequence.propagator([0.0, 0.01], frame="lab", dissipation=False)

    np.testing.assert_array_equal(np.asarray(second.matrix), np.asarray(first.matrix))


@pytest.mark.unit
@DYNAMIQS
@pytest.mark.parametrize("source", ["analysis.engine_result()", "resolve()"])
def test_kernel_result_of_a_dynamiqs_chip_dresses_to_kernel_kets_after_the_chip_is_gone(source: str) -> None:
    """dress() of a kept kernel EngineResult returns kernel kets and NumPy energies once the chip is collected."""
    pytest.importorskip("dynamiqs")
    chip = _pair(backend="dynamiqs")
    result = chip.resolve() if source == "resolve()" else chip.analysis.engine_result()
    alive = result.dress()
    del chip
    gc.collect()

    collected = result.dress()

    assert type(collected.eigenstates[0]) is type(alive.eigenstates[0])
    assert type(collected.eigenstates[0]).__name__ == "ArrayOperator"
    assert isinstance(collected.eigenvalues, np.ndarray)


@pytest.mark.e2e
def test_statics_inside_jax_jit_draw_with_the_generator_of_the_caller() -> None:
    """Under jax.default_prng_impl("rbg"), a cold chip under jax.jit gives the frequency that it has eagerly."""
    def drawn() -> Any:
        return 5.0 + jax.random.uniform(jax.random.key(0))

    def level(chip: Chip) -> Any:
        return jax.numpy.real(jax.numpy.asarray(chip.resolve().static_terms[0].operator.to_dense())[1, 1]) / (2 * np.pi)

    default = float(drawn())
    with jax.default_prng_impl("rbg"):
        wanted = float(drawn())
        direct = float(jax.jit(drawn)())
        eager = float(Chip([DrawnMode(levels=2, label="r")]).freq("r"))
        resolved, dressed = Chip([DrawnMode(levels=2, label="r")]), Chip([DrawnMode(levels=2, label="r")])
        values = [float(jax.jit(lambda x: x * level(resolved))(1.0)),
                  float(jax.jit(lambda x: x * dressed.freq("r"))(1.0))]
        cached = [float(level(resolved)), float(dressed.freq("r"))]
    assert wanted != pytest.approx(default, abs=0.1)
    assert [direct, eager, *values, *cached] == pytest.approx([wanted] * 6, rel=1e-12)


def _exchange(first: Any, second: Any, algebra: Any) -> Any:
    """The exchange a^dagger b + a b^dagger of two resonators."""
    return (algebra.tensor(algebra.dag(first.lowering_operator()), second.lowering_operator())
            + algebra.tensor(first.lowering_operator(), algebra.dag(second.lowering_operator())))


def _resonators(coupling: Any, **options: Any) -> Chip:
    """Two two-level resonators at 5 and 6 GHz with a coupling ab between them, under RWA."""
    a = Resonator(freq=5.0, levels=2, label="a")
    b = Resonator(freq=6.0, levels=2, label="b")
    return Chip([a, b], [coupling(a, b)], approximation=RWA(), **options)


@pytest.mark.e2e
def test_a_callback_that_closes_over_a_traced_value_leaves_no_tracer_in_a_chip_with_numbers() -> None:
    """Under jax.jit, a callback that reads a traced strength gives the traced frequency, and no cache keeps it."""
    from tests.test_diagonal_layout import _tracers

    strength = {"g": 0.1}
    chip = _resonators(lambda a, b: Coupling(
        a, b, g=1.0, interaction=lambda *ends: strength["g"] * _exchange(*ends), label="ab"))

    def frequency(g: Any) -> Any:
        strength["g"] = g
        resolved = chip.resolve(frame="rotating").static_terms[0].operator.to_dense()
        return jax.numpy.real(chip.freq("a")) + 0.0 * jax.numpy.real(jax.numpy.asarray(resolved)[0, 0])

    value, slope = jax.jit(jax.value_and_grad(frequency))(0.1)
    strength["g"] = 0.1
    # f_a = (11 - sqrt(1 + 4 g^2)) / 2 in GHz.
    assert [float(value), float(slope)] == pytest.approx([(11 - np.sqrt(1.04)) / 2, -0.196116135138], abs=1e-11)
    assert _tracers(chip) == []
    assert float(chip.freq("a")) == pytest.approx(float(value), abs=1e-12)


@pytest.mark.e2e
def test_a_traced_parameter_beside_a_callback_gives_the_result_of_a_declared_coupling() -> None:
    """Under jax.jit, a traced g of a Coupling with a callback gives the frequency and slope of a Capacitive."""
    plain = _resonators(lambda a, b: Capacitive(a, b, g=0.1, label="ab"))
    opaque = _resonators(lambda a, b: Coupling(a, b, g=0.1, interaction=_exchange, label="ab"))
    results = [jax.jit(jax.value_and_grad(lambda g: jax.numpy.real(chip.with_params({"ab.g": g}).freq("a"))))(0.1)
               for chip in (plain, opaque)]
    assert [float(item) for item in results[1]] == pytest.approx([float(item) for item in results[0]], abs=1e-12)
    assert float(results[0][1]) == pytest.approx(-0.196116135138, abs=1e-11)


@pytest.mark.e2e
@DYNAMIQS
@pytest.mark.parametrize("traced", [False, True], ids=["number", "traced"])
def test_pulse_solve_under_jit_of_a_dynamiqs_chip_with_a_callback_on_its_algebra(traced: bool) -> None:
    """Under jax.jit, a 20 ns pulse on a dynamiqs chip whose callback calls bk.dag gives its eager population."""
    from quchip import ChargeDrive, Gaussian
    from tests.test_diagonal_layout import _tracers

    strength = {"g": 0.1}
    chip = _resonators(lambda a, b: Coupling(
        a, b, g=1.0, interaction=lambda *ends: strength["g"] * _exchange(*ends), label="ab"),
        backend="dynamiqs", frame="rotating")
    chip.wire(ChargeDrive(chip["a"], label="xy"))

    def population(amplitude: Any) -> Any:
        if traced:
            strength["g"] = 5 * amplitude
        sequence = QuantumSequence(chip)
        sequence.schedule("xy", envelope=Gaussian(duration=20.0, sigmas=3.0, amplitude=amplitude), freq=4.99)
        result = sequence.simulate(tlist=np.linspace(0.0, 20.0, 41), initial_state={"a": 0})
        return jax.numpy.real(result.population("a", level=1)[-1])

    value = float(jax.jit(population)(0.02))
    strength["g"] = 0.1
    assert value == pytest.approx(float(population(0.02)), abs=1e-10)
    assert _tracers(chip) == []
