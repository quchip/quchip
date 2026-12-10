"""The algebra that a calculation uses: a scoped override, the default solver backend, or the array kernel."""
# The override is a `ContextVar`, so a scope is safe across threads and async
# tasks, and every call that reads it is reentrant.

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any, Callable, Iterator, ParamSpec, TypeVar

from quchip.algebra.protocol import OperatorAlgebra

_override: ContextVar[OperatorAlgebra | None] = ContextVar("quchip_algebra_override", default=None)
# True while the nearest scope is one that `kernel_scope` opened.
_kernel_opened: ContextVar[bool] = ContextVar("quchip_kernel_scope_opened", default=False)

_P = ParamSpec("_P")
_R = TypeVar("_R")


@contextmanager
def algebra_context(algebra: OperatorAlgebra) -> Iterator[None]:
    """Make *algebra* the active algebra inside the ``with`` block.

    The engine uses this scope to run one assembly pass on the chip's own
    backend without changing the default backend.

    Parameters
    ----------
    algebra : OperatorAlgebra
        The algebra, or the solver backend, that calculations in the block use.
    """
    token, opened = _override.set(algebra), _kernel_opened.set(False)
    try:
        yield
    finally:
        _kernel_opened.reset(opened)
        _override.reset(token)


def scoped_algebra() -> OperatorAlgebra | None:
    """Return the algebra of the nearest :func:`algebra_context`, or None outside every scope."""
    return _override.get()


def caller_scoped_algebra() -> OperatorAlgebra | None:
    """Return the algebra of the nearest scope that the caller opened, or None when there is none.

    A scope of :func:`kernel_scope` does not count. A call inside that scope
    reads here the algebra of the solver objects that its result builds later.
    """
    return None if _kernel_opened.get() else _override.get()


@contextmanager
def kernel_scope() -> Iterator[None]:
    """Make the array kernel the active algebra inside the ``with`` block, unless a scope is already open.

    A call whose result holds no solver object opens this scope, so it needs
    no solver library. Inside the scope of a solve, the call keeps the
    algebra of that solve.
    """
    if _override.get() is not None:
        yield
        return
    from quchip.algebra.array import array_kernel

    with algebra_context(array_kernel()):
        opened = _kernel_opened.set(True)
        try:
            yield
        finally:
            _kernel_opened.reset(opened)


@contextmanager
def solver_scope(target: Any, backend: Any = None) -> Iterator[None]:
    """Make the solver backend of a solve the active algebra inside the ``with`` block.

    A solve builds its model, its states and its observables in this scope.
    The solver is the backend that the call names. Without it, the solver is
    that of the scope that is open around the call, when that scope selects a
    solver, then the backend of the chip, then the default. An open scope of
    the array kernel yields to the solver, and the statics inside a solve
    still build on the kernel. This order holds
    when a solve is built from a chip. A prepared problem keeps the backend
    that built it, and its solve opens the scope of that backend inside every
    other scope.

    Parameters
    ----------
    target : Chip or Backend
        Chip of the solve, or the backend that a prepared problem holds.
    backend : str or Backend, optional
        Backend that the call names.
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
        from quchip.chip.chip import solver_backend

        try:
            solver = solver_backend(target)
        except ImportError:
            # Without a solver library the solve raises this error where it needs the solver.
            solver = None
    if solver is None or _override.get() is solver:
        yield
        return
    with algebra_context(solver):
        yield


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

    Parameters
    ----------
    parameter : str
        Name of the parameter that holds the target of the solve.
    read : callable, optional
        Function that returns the chip or the backend from the value of
        *parameter*. Without it, the value is the target.
    backend : str, optional
        Name of the parameter that holds the backend of the call.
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


def selected_default_algebra() -> OperatorAlgebra | None:
    """Return the backend that ``set_default_backend()`` selected, or None, and load no solver library."""
    from quchip.backend import selected_default_backend

    return selected_default_backend()


def active_algebra() -> OperatorAlgebra:
    """Return the algebra that a calculation uses now.

    This is the algebra of the nearest :func:`algebra_context`. Outside every
    scope it is the default solver backend: the one that
    :func:`quchip.backend.set_default_backend` selected, or QuTiP. On an
    install without QuTiP it is the array kernel.
    """
    override = _override.get()
    if override is not None:
        return override
    from quchip.backend import default_backend_if_installed

    backend = default_backend_if_installed()
    if backend is not None:
        return backend
    from quchip.algebra.array import array_kernel

    return array_kernel()
