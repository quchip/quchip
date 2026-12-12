"""Basis maps of a chip applied to its tensor axes."""

from __future__ import annotations

from functools import reduce
from typing import Any, Sequence


def apply_local_maps(xp: Any, tensor: Any, maps: Sequence[Any], *, adjoint: bool = False, conjugate: bool = False,
                     first: int = 0) -> Any:
    """Apply one map per device to the tensor axes from ``first`` on, where None stands for the identity."""
    for axis, local in enumerate(maps, first):
        if local is None:
            continue
        matrix = xp.conj(xp.asarray(local).T) if adjoint else xp.asarray(local)
        matrix = xp.conj(matrix) if conjugate else matrix
        tensor = xp.moveaxis(xp.tensordot(matrix, tensor, axes=([1], [axis])), 0, axis)
    return tensor


def product_map(xp: Any, maps: Sequence[Any], dims: Sequence[int] = ()) -> Any:
    """Return the Kronecker product of one map per device, where None stands for the identity of its ``dims`` entry."""
    return reduce(xp.kron, [xp.eye(dims[index], dtype=complex) if local is None else xp.asarray(local)
                            for index, local in enumerate(maps)])
