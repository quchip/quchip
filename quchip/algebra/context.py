"""Explicit export of a kernel operator to a solver library."""

from __future__ import annotations

from typing import Any

from quchip.algebra.array import ArrayOperator, array_kernel
from quchip.algebra.canonical import CanonicalOperator
from quchip.utils.jax_utils import contains_tracer


def _export(operator: ArrayOperator | CanonicalOperator, backend: str) -> Any:
    """Resolve only the requested backend and preserve the tensor factors of both axes."""
    from quchip.backend import coerce_backend

    if not isinstance(backend, str):
        raise TypeError("Choose a backend by name, 'qutip' or 'dynamiqs'.")
    solver = coerce_backend(backend)
    if isinstance(operator, CanonicalOperator) and operator.is_sparse:
        # A hand-built term can repeat a CSR coordinate or fill DIA padding.
        # Apply the kernel's sparse import and export rules to it as well.
        operator = array_kernel().from_canonical_operator(operator)
    if isinstance(operator, ArrayOperator):
        if operator.isket or operator.isbra or operator.dims != operator.column_dims:
            if backend == "dynamiqs" and not (operator.isket or operator.isbra):
                raise ValueError("A dynamiqs operator needs the same row and column dimensions.")
            dims = [list(operator.dims), list(operator.column_dims)]
            data = operator.to_array() if backend == "dynamiqs" else operator.data
            return solver.from_array(data, dims=dims)
        operator = array_kernel().to_canonical_operator(operator)
    if backend == "qutip" and contains_tracer((operator.values, operator.indices, operator.indptr, operator.offsets)):
        raise ValueError("JAX tracing requires backend='dynamiqs'. This calculation uses 'qutip'.")
    return solver.from_canonical_operator(operator)
