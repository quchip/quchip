"""Operator and state types and the eigensystem of the kernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


# The kernel and the solver libraries each use their own matrix type.
Operator = Any
State = Any


@dataclass
class EigensystemData:
    r"""Hermitian eigensystem returned in a single diagonalization call.

    ``eigenvalues`` is ascending. ``eigenvector_matrix`` stacks the
    eigenvectors as columns in the bare-product basis used for the
    diagonalization. The :attr:`eigenstates` property gives the per-column
    kets of the kernel on first access.

    Attributes
    ----------
    eigenvalues : array_like, shape (D,)
        Ascending eigenvalues in the input operator's units.
    eigenvector_matrix : array_like, shape (D, D)
        Eigenvectors as columns in the input operator basis.
    """
    # The dressing / sweep hot path reads only `eigenvalues` +
    # `eigenvector_matrix` + labeling, so it skips unused `D` ket
    # allocations and a second `O(D**2)` densification.

    eigenvalues: Any
    eigenvector_matrix: Any
    _states_builder: Callable[[], list[Any]] | None = None
    _states_cache: list[Any] | None = None
    _leading_states_builder: Callable[[int], list[Any]] | None = None

    @property
    def eigenstates(self) -> list[Any]:
        """Return per-column eigenstate kets (built on first access).

        Memoizes only when the built kets are tracer-free. Concrete
        states are cached.
        """
        # Under `jit`/`grad`/`vmap`, the states carry tracers bound to the
        # current trace, and caching them would let a stale tracer escape into a
        # later trace.
        if self._states_cache is not None:
            return self._states_cache
        assert self._states_builder is not None, "EigensystemData holds a states cache or a builder"
        states = self._states_builder()
        from quchip.utils.jax_utils import contains_tracer

        if not contains_tracer(states):
            self._states_cache = states
        return states

    def leading_eigenstates(self, count: int) -> list[Any]:
        """Return the kets of the first ``count`` columns, and build no further ket when the record can."""
        if self._states_cache is not None or self._leading_states_builder is None:
            return list(self.eigenstates[:count])
        return self._leading_states_builder(count)
