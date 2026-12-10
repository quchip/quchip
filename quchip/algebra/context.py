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

    A solve builds its model, its states and its observables in this scope, so
    each of the chip's own calls that it makes builds on the solver backend,
    and a surrounding scope of another algebra does not reach the solver.

    Parameters
    ----------
    target : Chip or Backend
        Chip of the solve, or the backend that a prepared problem holds.
    backend : str or Backend, optional
        Backend that the call names. It comes before the backend of *target*.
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


def on_solver(target_of: Callable[..., Any]) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Run the decorated solve entry inside :func:`solver_scope` of what *target_of* returns for its arguments."""

    def decorate(function: Callable[_P, _R]) -> Callable[_P, _R]:
        @wraps(function)
        def scoped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            with solver_scope(target_of(*args, **kwargs)):
                return function(*args, **kwargs)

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
