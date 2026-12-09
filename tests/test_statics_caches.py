"""The statics caches of a chip: what their key holds, and that they keep numbers across JAX traces and backends."""

from __future__ import annotations

import gc
from typing import Any, Iterator

import jax
import numpy as np
import pytest

import quchip
from quchip import Capacitive, Chip, DuffingTransmon, Exact, PortNetwork, QuantumSequence, Resonator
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
    """Numbers cached before jax.jit read them as JAX arrays stay numbers after the trace ends."""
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
    assert isinstance(dressed.eigenvalues, jax.Array) and not isinstance(dressed.eigenvalues, jax.core.Tracer)
    np.testing.assert_array_equal(np.asarray(dressed.eigenvalues), energies)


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
        assert isinstance(chip.resolve().dress().eigenvalues, jax.Array)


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
def test_kernel_result_of_a_dynamiqs_chip_dresses_to_dynamiqs_kets_after_the_chip_is_gone(source: str) -> None:
    """dress() of a kept kernel EngineResult returns the kets of the chip's backend once the chip is collected."""
    pytest.importorskip("dynamiqs")
    chip = _pair(backend="dynamiqs")
    result = chip.resolve() if source == "resolve()" else chip.analysis.engine_result()
    alive = result.dress()
    del chip
    gc.collect()

    collected = result.dress()

    assert type(collected.eigenstates[0]) is type(alive.eigenstates[0])
    assert type(collected.eigenstates[0]).__name__ == "MaterializedQArray"
    assert isinstance(collected.eigenvalues, jax.Array)
