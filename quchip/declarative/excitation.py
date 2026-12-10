"""Changes of the total energy-level index that an operator carries, as the model defines it.

``N`` is the total isolated energy-level index of a product state. The
functions here read the changes of ``N`` from an operator, a matrix or a
product of energy bases, and need nothing of the engine.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import reduce
from math import prod
from typing import Any

import jax
import numpy as np

from quchip.declarative.expr import (
    PhysicsExpr, bound_values, declared_excitation_changes, is_energy_diagonal, materialize_expr,
)
from quchip.utils.jax_utils import contains_tracer


def excitation_sectors(dims: tuple[int, ...]) -> np.ndarray:
    """Total energy-level index of every C-order product state."""
    return np.indices(tuple(dims)).reshape(len(dims), -1).sum(axis=0)


def concrete_excitation_changes(
    matrix: Any,
    dims: tuple[int, ...],
    energy_vectors: Any | None = None,
) -> frozenset[int] | None:
    """Return the total level changes carried by a concrete operator.

    ``matrix`` acts on a product basis whose energy-ordered states are the
    columns of ``energy_vectors``. ``None`` means the product basis is already
    energy ordered. ``dims`` counts the energy levels per subsystem. Exact
    nonzero comparison can add round-off weights but never omits a band.
    Traced operators return ``None``: their bands are not statically known.
    """
    if contains_tracer((matrix, energy_vectors)):
        return None
    values = np.asarray(matrix, dtype=complex)
    if energy_vectors is not None:
        vectors = np.asarray(energy_vectors, dtype=complex)
        values = vectors.conj().T @ values @ vectors
    levels = excitation_sectors(dims)
    rows, cols = np.nonzero(values)
    return frozenset(int(change) for change in np.unique(levels[cols] - levels[rows]))


def authored_excitation_changes(
    operator: Any,
    labels: tuple[str, ...],
    backend: Any,
    bases: Mapping[str, Any] | None,
) -> frozenset[int] | None:
    """Return the total energy-level changes that an operator carries, as defined.

    Level changes that matrix contributions define, and factored algebra,
    supply structural support. Scalar coefficients do not change it, including
    at zero. Constant leaves are checked in the captured energy bases at
    compile time. Unknown matrix support or traced energy vectors return
    ``None``. No small-entry threshold supplies a conservation proof. A
    product on a truncated energy basis is checked as one complete matrix.

    Parameters
    ----------
    operator : PhysicsExpr or backend operator
        Operator on ``labels`` in the coordinates that their devices define.
    labels : tuple[str, ...]
        Ordered device labels supporting ``operator``.
    backend : Backend
        Backend used to build ``operator``.
    bases : mapping or None
        Captured basis records keyed by device label.
    """
    declared = declared_excitation_changes(operator)
    if declared is not None:
        return declared
    if bases is None or any(label not in bases for label in labels):
        return None
    bindings = bound_values(operator) if isinstance(operator, PhysicsExpr) else None

    def changes(node: Any, support: tuple[str, ...]) -> frozenset[int] | None:
        declared = declared_excitation_changes(node)
        if declared is not None:
            return declared
        if isinstance(node, PhysicsExpr):
            if not node.labels or is_energy_diagonal(node, bases):
                return frozenset({0})
            if node.kind in ("scale", "embed"):
                operand = node.args[1] if node.kind == "scale" else node.args[0]
                return changes(operand, operand.labels)
            # A product on a truncated energy basis also passes through discarded
            # levels, so only its complete matrix gives its retained changes.
            truncated = node.kind == "matmul" and any(
                bases[label].resolved_dim < bases[label].native_dim for label in node.labels
            )
            if node.kind in ("add", "sub", "tensor", "matmul") and not truncated:
                left, right = (changes(arg, arg.labels) for arg in node.args)
                if left is None or right is None:
                    return None
                if node.kind in ("add", "sub"):
                    return left | right
                return frozenset(a + b for a in left for b in right)
            # An opaque parameter-dependent function has no fixed support proof.
            if node.parameter_paths():
                return None
            if node.kind == "matrix" and contains_tracer(node.args[0]):
                return None
            if node.kind == "function" and contains_tracer(node.numeric_values()):
                return None
        elif contains_tracer(node):
            return None
        energy = energy_matrix(node, support, backend, bases, bindings)
        return None if energy is None else concrete_excitation_changes(*energy)

    return changes(operator, labels)


# The local operator, the energy vectors and the products of the basis change.
ENERGY_MATRIX_COPIES = 5


def energy_matrix(node: Any, support: tuple[str, ...], backend: Any, bases: Mapping[str, Any],
                   bindings: Any) -> tuple[np.ndarray, tuple[int, ...]] | None:
    """Return ``node`` on ``support`` in the product energy basis and its level counts, or ``None`` when traced."""
    records = [bases[label] for label in support]
    if contains_tracer(tuple(record.energy_vectors for record in records)):
        return None
    from quchip.utils.memory import dense_bytes, require_memory

    dimension = prod(record.native_dim for record in records)
    require_memory(dense_bytes(dimension, dimension, copies=ENERGY_MATRIX_COPIES),
                   task="Excitation-number proof on local support",
                   remedy="Use factored operators or set their excitation_changes.")
    with jax.ensure_compile_time_eval(), backend.eager_operators():
        matrix = backend.to_array(materialize_expr(node, backend, bindings=bindings, local_bases=bases))
    if contains_tracer(matrix):
        return None
    vectors = np.asarray(reduce(np.kron, [record.energy_vectors for record in records]), dtype=complex)
    values = vectors.conj().T @ np.asarray(matrix, dtype=complex) @ vectors
    return values, tuple(int(record.energy_vectors.shape[1]) for record in records)
