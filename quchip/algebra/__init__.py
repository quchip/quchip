"""Operator algebra of the core: the interface, the array kernel and the records that they share.

:class:`OperatorAlgebra` is the interface that resolution and statics call.
:class:`ArrayAlgebra` implements it on NumPy, SciPy and JAX, with no solver. A
solver backend (:class:`~quchip.backend.Backend`) extends the same interface
with the solves, so a calculation runs on either one.

:func:`algebra_context` scopes an algebra to a block of code, and
:func:`active_algebra` returns the one that a calculation uses.
"""

from quchip.algebra.array import ArrayAlgebra, ArrayOperator
from quchip.algebra.canonical import CanonicalOperator
from quchip.algebra.containers import EigensystemData
from quchip.algebra.context import active_algebra, algebra_context, scoped_algebra
from quchip.algebra.dims import normalize_dims_from_list, validate_two_body_indices
from quchip.algebra.protocol import Operator, OperatorAlgebra, State

__all__ = [
    "ArrayAlgebra",
    "ArrayOperator",
    "CanonicalOperator",
    "EigensystemData",
    "Operator",
    "OperatorAlgebra",
    "State",
    "active_algebra",
    "algebra_context",
    "normalize_dims_from_list",
    "scoped_algebra",
    "validate_two_body_indices",
]
