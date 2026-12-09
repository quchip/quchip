"""The algebra that a calculation uses: a scoped override, the default solver backend, or the array kernel."""
# The override is a `ContextVar`, so a scope is safe across threads and async
# tasks, and every call that reads it is reentrant.

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

from quchip.algebra.protocol import OperatorAlgebra

_override: ContextVar[OperatorAlgebra | None] = ContextVar("quchip_algebra_override", default=None)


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
    token = _override.set(algebra)
    try:
        yield
    finally:
        _override.reset(token)


def scoped_algebra() -> OperatorAlgebra | None:
    """Return the algebra of the nearest :func:`algebra_context`, or None outside every scope."""
    return _override.get()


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
        yield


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
