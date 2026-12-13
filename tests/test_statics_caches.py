"""The statics caches of a chip: what their key holds, and that they keep numbers across JAX traces and backends."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
import pytest

from quchip import RWA, Chip, Coupling, Exact, Resonator
from quchip.declarative import DeviceModel, Scalar, parameter

pytestmark = pytest.mark.filterwarnings("ignore::quchip.AccuracyWarning")


class ShiftedMode(DeviceModel):
    """A mode whose Hamiltonian reads a parameter that is defined as a noise parameter."""

    base: Scalar = parameter()
    shift: Scalar = parameter(noise=True)

    def local_hamiltonian(self, op: Any, p: Any) -> Any:
        return (p.base + p.shift) * op.n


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
