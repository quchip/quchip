"""The algebra that a calculation uses: a scoped override, or the default solver backend."""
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


def active_algebra() -> OperatorAlgebra:
    """Return the algebra that a calculation uses now.

    This is the algebra of the nearest :func:`algebra_context`. Outside every
    scope it is the default solver backend of
    :func:`quchip.backend.get_default_backend`.
    """
    override = _override.get()
    if override is not None:
        return override
    from quchip.backend import get_default_backend

    return get_default_backend()
