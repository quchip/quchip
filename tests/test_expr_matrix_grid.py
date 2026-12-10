"""PhysicsExpr.matrix() with no backend argument: kinds of expression, selected defaults and JAX transformations."""

from __future__ import annotations

import subprocess
import sys
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quchip import Capacitive, ChargeDrive, Chip, DuffingTransmon, Exact, QuantumSequence, Resonator
from quchip.backend import reset_default_backend, set_default_backend
from quchip.control.envelopes import Gaussian
from quchip.declarative import PhysicsExpr

pytest.importorskip("dynamiqs")
pytestmark = pytest.mark.optional_backend

T0 = 2.0
TIMES = np.array([1.0, 2.0, 6.5])


class _CallbackMode(Resonator):
    """A mode whose Hamiltonian is a deferred function that reads its own number operator."""

    def local_hamiltonian(self, op: Any, parameters: Any) -> PhysicsExpr:
        return PhysicsExpr.from_function(lambda: 5.0 * self.number_operator(), labels=(self.label,),
                                         dims=(self.levels,), name="H_c")


def _static(freq: Any = 5.0) -> PhysicsExpr:
    q = DuffingTransmon(freq=freq, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=2, label="r")
    return Chip([q, r], [Capacitive(q, r, g=0.08, label="qr")], approximation=Exact(), frame="lab").hamiltonian()


def _driven() -> PhysicsExpr:
    a = Resonator(freq=5.0, levels=2, label="a")
    chip = Chip([a], approximation=Exact(), frame="lab")
    chip.wire(ChargeDrive(a, label="xy"))
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=Gaussian(duration=10.0, sigmas=3.0, amplitude=0.02), freq=5.0)
    return sequence.hamiltonian()


def _callback() -> PhysicsExpr:
    return Chip([_CallbackMode(freq=5.0, levels=3, label="c")], approximation=Exact(),
                frame="lab").unresolved_hamiltonian()


EXPRESSIONS: dict[str, Callable[[], PhysicsExpr]] = {"static": _static, "driven": _driven, "callback": _callback}


@pytest.mark.e2e
@pytest.mark.parametrize("selection", [None, "qutip", "dynamiqs"], ids=["none", "qutip", "dynamiqs"])
@pytest.mark.parametrize("kind", sorted(EXPRESSIONS))
def test_matrix_of_numbers_is_a_number_of_the_selected_array_type(kind: str, selection: str | None) -> None:
    """Plain, in jit and in vmap, a fixed expression at a fixed time gives the plain array and no tracer."""
    expression, expected = EXPRESSIONS[kind](), jax.Array if selection == "dynamiqs" else np.ndarray
    reference = np.asarray(expression.matrix(t=T0))
    seen: list[Any] = []

    def fixed(x: Any) -> Any:
        seen.append(expression.matrix(t=T0))
        return x

    try:
        if selection is not None:
            set_default_backend(selection)
        plain = expression.matrix(t=T0)
        jax.jit(fixed)(1.0)
        jax.vmap(fixed)(jnp.asarray(TIMES))
        jax.grad(fixed)(1.0)
    finally:
        reset_default_backend()

    for value in (plain, *seen):
        assert isinstance(value, expected) and not isinstance(value, jax.core.Tracer)
        np.testing.assert_array_equal(np.asarray(value), reference)
    assert np.any(reference)


@pytest.mark.e2e
@pytest.mark.parametrize("selection", [None, "qutip", "dynamiqs"], ids=["none", "qutip", "dynamiqs"])
def test_matrix_at_a_traced_time_follows_the_plain_matrix(selection: str | None) -> None:
    """With a traced t, jit and vmap give the plain matrices, and grad gives the slope of the drive term."""
    expression = _driven()
    plain = np.stack([np.asarray(expression.matrix(t=float(t))) for t in TIMES])

    def matrix(t: Any) -> Any:
        return expression.matrix(t=t)

    step = 1e-5
    slope = (np.asarray(expression.matrix(t=T0 + step)) - np.asarray(expression.matrix(t=T0 - step)))[0, 1] / (2 * step)
    try:
        if selection is not None:
            set_default_backend(selection)
        compiled = np.asarray(jax.jit(matrix)(T0))
        mapped = np.asarray(jax.vmap(matrix)(jnp.asarray(TIMES)))
        derivative = float(jax.grad(lambda t: jnp.imag(matrix(t)[0, 1]))(T0))
    finally:
        reset_default_backend()

    assert np.abs(plain[1][0, 1]) > 1e-4 and abs(slope.imag) > 1e-4
    np.testing.assert_allclose(compiled, plain[1], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(mapped, plain, rtol=1e-12, atol=1e-15)
    assert derivative == pytest.approx(slope.imag, rel=1e-6)


@pytest.mark.e2e
@pytest.mark.parametrize("selection", [None, "qutip", "dynamiqs"], ids=["none", "qutip", "dynamiqs"])
def test_matrix_with_a_traced_parameter_has_its_derivative(selection: str | None) -> None:
    """d/df_q of <10|H|10> is 1 in grad and in jit of grad, with every selected default."""
    def element(freq: Any) -> Any:
        return jnp.real(_static(freq).matrix()[2, 2])

    try:
        if selection is not None:
            set_default_backend(selection)
        values = (float(jax.grad(element)(5.0)), float(jax.jit(jax.grad(element))(5.0)))
    finally:
        reset_default_backend()
    assert values == pytest.approx((1.0, 1.0), abs=1e-12)


@pytest.mark.e2e
def test_matrix_with_no_selection_loads_no_solver_library() -> None:
    """In a new process, the three kinds of expression, plain and in jit, grad and vmap, load no solver library."""
    script = (
        "import sys\n"
        "import jax, jax.numpy as jnp, numpy as np\n"
        "from quchip import Capacitive, ChargeDrive, Chip, DuffingTransmon, Exact, QuantumSequence, Resonator\n"
        "from quchip.control.envelopes import Gaussian\n"
        "from quchip.declarative import PhysicsExpr\n"
        "class Mode(Resonator):\n"
        "    def local_hamiltonian(self, op, parameters):\n"
        "        return PhysicsExpr.from_function(lambda: 5.0 * self.number_operator(), labels=(self.label,),\n"
        "                                         dims=(self.levels,), name='H_c')\n"
        "def static(freq=5.0):\n"
        "    q = DuffingTransmon(freq=freq, anharmonicity=-0.25, levels=3, label='q')\n"
        "    r = Resonator(freq=7.0, levels=2, label='r')\n"
        "    return Chip([q, r], [Capacitive(q, r, g=0.08)], approximation=Exact(), frame='lab').hamiltonian()\n"
        "a = Resonator(freq=5.0, levels=2, label='a')\n"
        "chip = Chip([a], approximation=Exact(), frame='lab')\n"
        "chip.wire(ChargeDrive(a, label='xy'))\n"
        "sequence = QuantumSequence(chip)\n"
        "sequence.schedule('xy', envelope=Gaussian(duration=10.0, sigmas=3.0, amplitude=0.02), freq=5.0)\n"
        "callback = Chip([Mode(freq=5.0, levels=3, label='c')], approximation=Exact(), frame='lab')\n"
        "for expression in (static(), sequence.hamiltonian(), callback.unresolved_hamiltonian()):\n"
        "    matrix = lambda t: expression.matrix(t=t)\n"
        "    assert isinstance(matrix(2.0), np.ndarray)\n"
        "    jax.jit(matrix)(2.0); jax.vmap(matrix)(jnp.asarray([1.0, 2.0]))\n"
        "    jax.grad(lambda t: jnp.real(jnp.sum(matrix(t))))(2.0)\n"
        "assert abs(float(jax.grad(lambda f: jnp.real(static(f).matrix()[2, 2]))(5.0)) - 1.0) < 1e-12\n"
        "print(sorted(name for name in ('qutip', 'dynamiqs') if sys.modules.get(name) is not None))\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "[]"
