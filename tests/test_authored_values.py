"""Mutable model values invalidate new calculations without changing old ones."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quchip import Chip, Exact
from quchip.declarative import DeviceModel, parameter, setting
from quchip.dynamics.solve import build_problem


class BufferedMode(DeviceModel):
    payload: Any = setting()

    def local_hamiltonian(self, op, p):
        return self.payload["nested"][0]


class CuratedMode(DeviceModel):
    freq: Any = parameter(default=5.0)
    shift: Any = parameter(default=0.0)
    tunable_param_names = ("freq",)

    def local_hamiltonian(self, op, p):
        return (p.freq + p.shift) * op.n


def test_declared_parameter_outside_tuning_surface_is_copied_and_invalidates_cache():
    source = CuratedMode(shift=np.array(0.0), label="q")
    chip = Chip([source], frame="lab")
    before = chip.resolve()
    cloned = chip.clone()
    source.shift[...] = 2.0
    assert cloned.freq("q") == pytest.approx(5.0)
    assert chip.freq("q") == pytest.approx(7.0)
    assert chip.resolve() is not before


@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_nested_settings_are_independent_and_calculations_capture_values(backend):
    mode = BufferedMode(payload={"nested": [np.diag([0.0, 5.0])]}, label="q")
    chip = Chip([mode], frame="lab", approximation=Exact(), backend=backend)
    clone = chip.clone()
    clone["q"].payload["nested"][0][1, 1] = 7.0
    assert chip.freq("q") == pytest.approx(5.0)
    assert clone.freq("q") == pytest.approx(7.0)

    resolved = chip.resolve()
    problem = build_problem(chip, [], np.array([0.0, 1.0]))
    before_authored = np.asarray(problem.engine_result.authored.matrix()).copy()
    before_numeric = np.asarray(problem.engine_result.hamiltonian().matrix()).copy()
    mode.payload["nested"][0][1, 1] = 9.0

    np.testing.assert_array_equal(problem.engine_result.authored.matrix(), before_authored)
    np.testing.assert_array_equal(problem.engine_result.hamiltonian().matrix(), before_numeric)
    assert chip.resolve() is not resolved
    assert chip.freq("q") == pytest.approx(9.0)
    fresh = build_problem(chip, [], np.array([0.0, 1.0]))
    np.testing.assert_allclose(fresh.engine_result.hamiltonian().matrix(), before_numeric * 9 / 5)


def test_copied_model_keeps_jax_gradient_through_nested_values():
    def frequency(value):
        mode = BufferedMode(payload={"nested": [jnp.diag(jnp.array([0.0, value]))]}, label="q")
        chip = Chip([mode], frame="lab", approximation=Exact(), backend="dynamiqs")
        return chip.clone().freq("q") ** 2

    assert jax.jit(jax.grad(frequency))(5.0) == pytest.approx(10.0)
