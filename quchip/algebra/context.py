"""The algebra that a calculation uses: the solver backend inside the scope of a solve, and the array kernel outside."""
# The override is a `ContextVar`, so a scope is safe across threads and async
# tasks, and every call that reads it is reentrant.

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any, Callable, Iterator, ParamSpec, TypeVar

from quchip.algebra.protocol import OperatorAlgebra

_override: ContextVar[OperatorAlgebra | None] = ContextVar("quchip_algebra_override", default=None)

# Private switch of the comparison scripts and tests: True makes a solve assemble its model on the solver backend,
# which is the route before the kernel built the model of every solve.
_solver_assembles: bool = False
_solver: ContextVar[Any] = ContextVar("quchip_solver", default=None)

_P = ParamSpec("_P")
_R = TypeVar("_R")


@contextmanager
def algebra_context(algebra: OperatorAlgebra) -> Iterator[None]:
    """Make *algebra* the active algebra inside the ``with`` block.

    The engine uses this scope to run one assembly pass on the chip's own
    backend without changing the default backend.
    """
    token = _override.set(algebra)
    try:
        yield
    finally:
        _override.reset(token)


def scoped_algebra() -> OperatorAlgebra | None:
    """Return the algebra of the nearest :func:`algebra_context`, or None outside every scope."""
    return _override.get()


def assembly_algebra(solver: Any) -> Any:
    """Return the algebra that builds the operators of a solve on *solver*: the array kernel."""
    if _solver_assembles:
        return solver
    from quchip.algebra.array import array_kernel

    return array_kernel()


def solver_or_kernel() -> Any:
    """Return the solver of the solve that is open around the call, or else the active algebra.

    Its array module, its memory limits and its checks of the values that it
    can store are those of the solve.
    """
    return scoped_solver() or active_algebra()


def scoped_solver() -> Any:
    """Return the solver backend of the solve that is open around the call, or None outside every solve.

    A scope of the array kernel inside the solve selects no solver.
    """
    if not _solver_assembles:
        return None if _override.get() is not None else _solver.get()
    from quchip.backend.protocol import Backend

    override = _override.get()
    return override if isinstance(override, Backend) else None


@contextmanager
def solver_scope(target: Any, backend: Any = None) -> Iterator[None]:
    """Make the solver backend of a solve the active algebra inside the ``with`` block.

    A solve builds its model, its states and its observables in this scope.
    The solver is the backend that the call names. Without it, the solver is
    that of the scope that is open around the call, when that scope selects a
    solver, then the backend of the chip, then the default. The statics inside
    a solve still build on the array kernel. This order holds
    when a solve is built from a chip. A prepared problem keeps the backend
    that built it, and its solve opens the scope of that backend inside every
    other scope.
    """
    from quchip.backend import coerce_backend
    from quchip.backend.protocol import Backend

    solver: Any
    if backend is None and target is None:
        solver = None
    elif backend is not None:
        solver = coerce_backend(backend)
    elif isinstance(target, Backend):
        solver = target
    else:
        try:
            solver = target.backend
        except ImportError:
            # Without a solver library the solve raises this error where it needs the solver.
            solver = None
    if solver is None or (_override.get() if _solver_assembles else scoped_solver()) is solver:
        yield
        return
    if _solver_assembles:
        with algebra_context(solver):
            yield
        return
    # The solve is built on the array kernel, also inside the scope of another algebra.
    solver_token, algebra_token = _solver.set(solver), _override.set(None)
    try:
        yield
    finally:
        _override.reset(algebra_token)
        _solver.reset(solver_token)


# Qualified names of the solve entries that `on_solver` decorated.
_solver_entries: list[str] = []


def solver_entries() -> tuple[str, ...]:
    """Return the qualified name of every solve entry that :func:`on_solver` decorated in a loaded module."""
    return tuple(_solver_entries)


def on_solver(
    parameter: str, read: Callable[[Any], Any] | None = None, *, backend: str | None = None,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Run the decorated solve entry inside :func:`solver_scope`.

    The decorator reads the target and the backend from the named parameters
    of the entry, so a caller can pass each one by position or by keyword.
    *parameter* names the parameter that holds the target and *backend* the one
    that holds the backend. *read* returns the chip or the backend from the value
    of *parameter*. Without it, the value is the target.
    """

    def decorate(function: Callable[_P, _R]) -> Callable[_P, _R]:
        import inspect

        parameters = inspect.signature(function).parameters
        positions = {name: index for index, name in enumerate(parameters)}
        for name in (parameter, backend):
            if name is not None and parameters[name].kind not in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
                raise TypeError(f"on_solver cannot read the parameter '{name}' of {function.__qualname__}.")

        def value(name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            if name in kwargs:
                return kwargs[name]
            index, declared = positions[name], parameters[name]
            if declared.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD and index < len(args):
                return args[index]
            # A missing required argument raises the TypeError of the entry itself.
            return None if declared.default is inspect.Parameter.empty else declared.default

        @wraps(function)
        def scoped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            target = value(parameter, args, kwargs)
            if read is not None and target is not None:
                target = read(target)
            named = None if backend is None else value(backend, args, kwargs)
            with solver_scope(target, named):
                return function(*args, **kwargs)

        _solver_entries.append(f"{function.__module__}.{function.__qualname__}")
        return scoped

    return decorate


def active_algebra() -> OperatorAlgebra:
    """Return the algebra that a calculation uses now.

    This is the algebra of the nearest :func:`algebra_context`, which is the
    solver backend inside a solve. Outside every scope it is the array kernel
    on every install, so a chip or a device hands out kernel operators and
    kets.
    """
    override = _override.get()
    if override is not None:
        return override
    from quchip.algebra.array import array_kernel

    return array_kernel()
