"""PhysicsExpr.matrix() with no backend argument: kinds of expression, selected defaults and JAX transformations.

The grid of the first three tests builds each expression before the JAX
transformation and calls ``.matrix()`` outside every scope, apart from the
traced-parameter test, which builds its chip inside the transformation with a
traced frequency. The two tests after them cover what the grid does not: a
chip with fixed parameters that is built inside ``jax.jit``, and an expression
built before ``jax.jit`` whose ``.matrix()`` runs inside an explicit scope.
The last test repeats the grid without a selection in a new process.
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quchip import (
    Capacitive,
    ChargeBasisTransmon,
    ChargeDrive,
    Chip,
    DuffingTransmon,
    Exact,
    QuantumSequence,
    Resonator,
)
from quchip.algebra import algebra_context
from quchip.algebra.array import array_kernel
from quchip.backend import coerce_backend, reset_default_backend, set_default_backend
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
def test_matrix_of_a_chip_built_inside_jit_has_the_entries_of_the_plain_call() -> None:
    """A device that diagonalizes its own basis, built inside jit with fixed parameters, gives the plain matrix."""
    def matrix() -> Any:
        q = ChargeBasisTransmon(E_C=0.25, E_J=12.5, n_g=0.25, levels=4, num_basis=21, basis="eigen", label="q")
        return Chip([q], approximation=Exact(), frame="lab").hamiltonian().matrix()

    plain = np.asarray(matrix())
    compiled = np.asarray(jax.jit(lambda: jnp.asarray(matrix()))())

    assert plain[0, 0].real == pytest.approx(-10.06419481640637, abs=1e-12)
    np.testing.assert_allclose(compiled, plain, rtol=0.0, atol=1e-12)


@pytest.mark.e2e
@pytest.mark.parametrize("scope", ["kernel", "dynamiqs"])
def test_matrix_inside_an_explicit_scope_in_jit_has_the_entries_of_the_plain_call(scope: str) -> None:
    """Inside jit, the algebra of an open scope builds the matrix of a driven expression at a fixed time."""
    expression = _driven()
    plain = np.asarray(expression.matrix(t=T0))
    algebra = array_kernel() if scope == "kernel" else coerce_backend(scope)

    def matrix() -> Any:
        with algebra_context(algebra):
            return jnp.asarray(expression.matrix(t=T0))

    assert np.abs(plain[0, 1]) > 1e-4
    np.testing.assert_allclose(np.asarray(jax.jit(matrix)()), plain, rtol=0.0, atol=1e-12)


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
