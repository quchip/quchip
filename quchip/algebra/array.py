"""The array kernel builds operators and states on NumPy, SciPy and JAX."""
# Concrete operands combine on the host, so a constant operator compiles no XLA
# program. Traced operands stay in JAX, in the diagonal layout of quchip.algebra.diagonals.

from __future__ import annotations

from functools import lru_cache, reduce
from math import prod
from numbers import Number
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
import scipy.linalg
from scipy import sparse
from scipy.linalg.blas import dznrm2

from quchip.algebra import diagonals
from quchip.algebra.canonical import CanonicalOperator
from quchip.algebra.containers import EigensystemData, Operator, State
from quchip.algebra.diagonals import Diagonals
from quchip.algebra.dims import embed_array, validate_two_body_indices
from quchip.utils.jax_utils import concrete_array_module, contains_tracer

__all__ = ["ArrayAlgebra", "ArrayOperator"]


def _is_scalar(value: Any) -> bool:
    """Whether a value is a number or a 0-d array, and not an operator."""
    return isinstance(value, Number) or getattr(value, "shape", None) == ()


# Largest dimension for which a tensor product of local operators goes through one dense array.
_DENSE_PRODUCT_DIMENSION = 256


def _entries(data: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the rows, the columns and the values of the stored entries of a matrix of numbers."""
    if sparse.issparse(data):
        coo = data.tocoo()
        return coo.row, coo.col, np.asarray(coo.data, dtype=complex)
    matrix = np.asarray(data, dtype=complex)
    rows, columns = np.nonzero(matrix)
    return rows, columns, matrix[rows, columns]


def _csr(rows: np.ndarray, columns: np.ndarray, values: np.ndarray, size: int, *, ordered: bool) -> Any:
    """Build a square CSR array from entries without repeated positions.

    SciPy's own constructors validate and convert through several formats,
    which costs more than the arithmetic for the small operators of a chip.
    """
    if not ordered:
        order = np.lexsort((columns, rows))
        rows, columns, values = rows[order], columns[order], values[order]
    indptr = np.zeros(size + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=size), out=indptr[1:])
    return sparse.csr_array((values, columns, indptr), shape=(size, size))


def _embedded_csr(data: Any, support: Sequence[int], dims: Sequence[int]) -> Any:
    """Return an operator on the subsystems of ``support`` as a CSR array on the full space.

    The operator acts as the identity on every other subsystem. Each stored
    entry is written once for each basis state of those subsystems, so no
    Kronecker product with an identity is formed.
    """
    dims = tuple(int(dim) for dim in dims)
    strides = [prod(dims[index + 1:]) for index in range(len(dims))]
    local_dims = [dims[index] for index in support]
    rows, columns, values = _entries(data)
    row_offset = np.zeros(rows.shape, dtype=np.int64)
    column_offset = np.zeros(rows.shape, dtype=np.int64)
    for index, row_digit, column_digit in zip(support, np.unravel_index(rows, local_dims),
                                              np.unravel_index(columns, local_dims), strict=True):
        row_offset += row_digit * strides[index]
        column_offset += column_digit * strides[index]
    base = np.zeros(1, dtype=np.int64)
    for index in range(len(dims)):
        if index not in support:
            base = (base[:, None] + np.arange(dims[index], dtype=np.int64) * strides[index]).reshape(-1)
    return _csr((base[:, None] + row_offset).reshape(-1), (base[:, None] + column_offset).reshape(-1),
                np.tile(values, base.size), prod(dims), ordered=False)


def _solver_array(value: Any) -> Any:
    """Return the dense array of an operator of a solver library, and every other value unchanged."""
    if hasattr(value, "to_jax"):
        return value.to_jax()
    if hasattr(value, "full"):
        return value.full()
    return value


@lru_cache(maxsize=256)
def _ladder(n: int, offset: int) -> np.ndarray:
    """Return a read-only single-mode matrix: lowering (1), raising (-1) or number (0).

    The statics build these for every device on every call, so each size is built once.
    """
    if offset == 0:
        matrix = np.diag(np.arange(n, dtype=complex))
    else:
        matrix = np.diag(np.sqrt(np.arange(1, n)), offset).astype(complex)
    matrix.flags.writeable = False
    return matrix


def _dense(data: Any) -> Any:
    """Return the dense array of a stored matrix."""
    if isinstance(data, Diagonals):
        return diagonals.to_dense(data)
    return data.toarray() if sparse.issparse(data) else data


# The stored matrices that hold traced values: the diagonal layout, and a JAX array inside a trace.
_TRACED = (Diagonals, Tracer)


def _layout(data: Any) -> Diagonals:
    """Return a stored square matrix in the diagonal layout. The stored entries of numbers are its support."""
    if isinstance(data, Diagonals):
        return data
    if isinstance(data, Tracer):
        return diagonals.from_dense(data)
    return diagonals.from_entries(*_entries(data), data.shape[0])


def _keeps_layout(*data: Any) -> bool:
    """Whether stored square matrices, of which one is traced, combine in the diagonal layout.

    A traced dense matrix has no known entries, so its sum or product with another matrix is dense.
    """
    return not any(isinstance(matrix, Tracer) for matrix in data)


class ArrayOperator:
    r"""An operator, a ket or a bra of the array kernel.

    The matrix is always two-dimensional: ``(n, n)`` for an operator,
    ``(n, 1)`` for a ket and ``(1, n)`` for a bra. It is a NumPy array, a
    SciPy CSR array for a product-space operator with numbers, or, for traced
    values, a JAX array or the diagonal layout
    :class:`~quchip.algebra.diagonals.Diagonals` of an operator.

    Arithmetic gives the result that the QuTiP and the dynamiqs operators both
    give, and raises :class:`TypeError` where the two differ:

    * ``a + b`` and ``a - b`` add two operators of the same dimensions. A
      scalar term raises, apart from an exact zero, so that ``sum(ops)`` works.
    * ``c * a``, ``a * c`` and ``a / c`` scale by a scalar ``c``.
      ``a * b`` with two operators raises: QuTiP reads it as the matrix
      product, and dynamiqs raises for it. Write ``a @ b``.
    * ``a @ b`` is the matrix product. A bra times a ket raises: QuTiP returns
      a number and dynamiqs a 1 × 1 array. Take ``numpy.vdot()`` of the
      arrays of the two kets.
    * ``a.dag()`` is the Hermitian conjugate.

    ``numpy.asarray(a)`` returns the dense matrix of an operator with numbers,
    and ``a.to_array()`` also that of traced values. The operator is a JAX
    pytree with its matrix as the one leaf.

    Parameters
    ----------
    data : array_like
        Two-dimensional matrix.
    dims : tuple of int, optional
        Subsystem dimensions of the rows. The default is one subsystem.
    column_dims : tuple of int, optional
        Subsystem dimensions of the columns. The default is ``dims`` for a
        square matrix and one subsystem otherwise.

    Attributes
    ----------
    data : array_like
        The stored matrix.
    dims : tuple of int
        Subsystem dimensions of the rows.
    column_dims : tuple of int
        Subsystem dimensions of the columns, ``(1,)`` for a ket.
    """

    __slots__ = ("data", "dims", "column_dims")
    # NumPy defers a binary operation with an array on the left to this class.
    __array_priority__ = 1000

    def __init__(
        self, data: Any, dims: Sequence[int] | None = None, column_dims: Sequence[int] | None = None
    ) -> None:
        shape = tuple(data.shape)
        if len(shape) != 2:
            raise ValueError(f"An ArrayOperator holds a two-dimensional matrix, got shape {shape}.")
        rows = (shape[0],) if dims is None else tuple(int(d) for d in dims)
        if column_dims is not None:
            columns = tuple(int(d) for d in column_dims)
        else:
            columns = rows if shape[0] == shape[1] else (shape[1],)
        if prod(rows) != shape[0] or prod(columns) != shape[1]:
            raise ValueError(f"dims {rows} and {columns} do not match a matrix of shape {shape}.")
        # A ket has one trivial column space, however many subsystems its rows have.
        rows = (1,) if shape[0] == 1 else rows
        columns = (1,) if shape[1] == 1 else columns
        self.data = data
        self.dims = rows
        self.column_dims = columns

    def _with_data(self, data: Any) -> "ArrayOperator":
        """Return an operator of the same shape and dimensions with another matrix, without the checks."""
        new = object.__new__(ArrayOperator)
        new.data = data
        new.dims = self.dims
        new.column_dims = self.column_dims
        return new

    # -- structure -----------------------------------------------------

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the matrix."""
        return (int(self.data.shape[0]), int(self.data.shape[1]))

    @property
    def ndim(self) -> int:
        """Number of array axes, always 2."""
        return 2

    @property
    def isket(self) -> bool:
        """Whether this is a column vector."""
        return self.shape[1] == 1

    @property
    def isbra(self) -> bool:
        """Whether this is a row vector."""
        return self.shape[0] == 1 and self.shape[1] != 1

    @property
    def isoper(self) -> bool:
        """Whether this is a square operator."""
        return self.shape[0] == self.shape[1] and not self.isket

    def dag(self) -> "ArrayOperator":
        """Return the Hermitian conjugate."""
        data = diagonals.dagger(self.data) if isinstance(self.data, Diagonals) else self.data.conj().T
        return ArrayOperator(data, self.column_dims, self.dims)

    def to_array(self) -> Any:
        """Return the dense matrix: a NumPy array for numbers, a JAX array for traced values."""
        return _dense(self.data)

    def to_backend(self, backend: str) -> Any:
        """Convert the operator, ket or bra with its subsystem dimensions.

        Parameters
        ----------
        backend : {"qutip", "dynamiqs"}
            Target library. QuTiP requires concrete values. Use dynamiqs
            for traced values.

        Returns
        -------
        qutip.Qobj or dynamiqs.QArray
            Same matrix, basis and units. A sparse operator uses CSR in
            QuTiP and diagonal storage in dynamiqs. Dynamiqs can use dense
            storage when every coordinate is present.
        """
        from quchip.algebra.context import _export

        return _export(self, backend)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        del copy
        return np.asarray(_dense(self.data), dtype=dtype)

    def __repr__(self) -> str:
        kind = "ket" if self.isket else "bra" if self.isbra else "operator"
        storage = "csr" if sparse.issparse(self.data) else type(self.data).__name__
        storage = "dia" if isinstance(self.data, Diagonals) else storage
        return f"ArrayOperator({kind}, dims={self.dims}, column_dims={self.column_dims}, storage={storage})"

    # -- arithmetic ----------------------------------------------------

    def _operand(self, other: Any, operation: str) -> "ArrayOperator":
        """Return the other side of a sum as an ArrayOperator with these dims."""
        if isinstance(other, ArrayOperator):
            if (other.dims, other.column_dims) != (self.dims, self.column_dims):
                raise ValueError(
                    f"Cannot {operation} operators of dims {self.dims} × {self.column_dims} and "
                    f"{other.dims} × {other.column_dims}."
                )
            return other
        if _is_scalar(other):
            raise TypeError(
                f"Cannot {operation} a scalar and an ArrayOperator: QuTiP reads the scalar as a multiple of "
                "the identity and dynamiqs adds it to every entry. Write the operator explicitly."
            )
        if getattr(other, "shape", None) == self.shape:
            return ArrayOperator(other, self.dims, self.column_dims)
        raise TypeError(f"Cannot {operation} an ArrayOperator and {type(other).__name__}.")

    def _sum(self, other: Any, sign: int, operation: str) -> "ArrayOperator":
        other = self._operand(other, operation)
        left, right = self.data, other.data
        if (isinstance(left, _TRACED) or isinstance(right, _TRACED)) and self.isoper and _keeps_layout(left, right):
            return self._with_data(diagonals.combination([(1, _layout(left)), (sign, _layout(right))]))
        if not (sparse.issparse(left) and sparse.issparse(right)):
            left, right = _dense(left), _dense(right)
        return self._with_data(left + right if sign == 1 else left - right)

    @staticmethod
    def _is_zero(value: Any) -> bool:
        return isinstance(value, Number) and not isinstance(value, bool) and value == 0

    def __add__(self, other: Any) -> "ArrayOperator":
        return self if self._is_zero(other) else self._sum(other, 1, "add")

    def __radd__(self, other: Any) -> "ArrayOperator":
        return self if self._is_zero(other) else self._sum(other, 1, "add")

    def __sub__(self, other: Any) -> "ArrayOperator":
        return self if self._is_zero(other) else self._sum(other, -1, "subtract")

    def __rsub__(self, other: Any) -> "ArrayOperator":
        return -self if self._is_zero(other) else (-self)._sum(other, 1, "subtract")

    def __neg__(self) -> "ArrayOperator":
        if isinstance(self.data, Diagonals):
            return self._with_data(diagonals.scaled(self.data, -1))
        return self._with_data(-self.data)

    def __pos__(self) -> "ArrayOperator":
        return self

    def _scaled(self, factor: Any, *, divide: bool = False) -> "ArrayOperator":
        if not _is_scalar(factor):
            raise TypeError(
                "The product a * b of two operators is not defined for an ArrayOperator: QuTiP reads it as the "
                "matrix product, and dynamiqs raises for it. Write a @ b for the matrix product."
            )
        data = self.data
        if (isinstance(data, Diagonals) or isinstance(factor, Tracer)) and self.isoper and _keeps_layout(data):
            return self._with_data(diagonals.scaled(_layout(data), factor, divide=divide))
        if sparse.issparse(data):
            if contains_tracer(factor):
                data = data.toarray()
            else:
                # A concrete JAX scalar becomes a NumPy scalar, which keeps the CSR storage.
                factor = np.asarray(factor)[()]
        return self._with_data(data / factor if divide else data * factor)

    def __mul__(self, other: Any) -> "ArrayOperator":
        return self._scaled(other)

    def __rmul__(self, other: Any) -> "ArrayOperator":
        return self._scaled(other)

    def __truediv__(self, other: Any) -> "ArrayOperator":
        return self._scaled(other, divide=True)

    def __matmul__(self, other: Any) -> "ArrayOperator":
        if not isinstance(other, ArrayOperator):
            if getattr(other, "ndim", None) != 2 or other.shape[0] != self.shape[1]:
                raise TypeError(f"Cannot multiply an ArrayOperator and {type(other).__name__}.")
            other = ArrayOperator(other, self.column_dims)
        return _matmul(self, other)

    def __rmatmul__(self, other: Any) -> "ArrayOperator":
        if getattr(other, "ndim", None) != 2 or other.shape[1] != self.shape[0]:
            raise TypeError(f"Cannot multiply {type(other).__name__} and an ArrayOperator.")
        rows = self.dims if other.shape[0] == other.shape[1] else None
        return _matmul(ArrayOperator(other, rows, self.dims), self)


def _from_leaf(dims: tuple[tuple[int, ...], tuple[int, ...]], leaves: Sequence[Any]) -> ArrayOperator:
    new = object.__new__(ArrayOperator)
    new.data, (new.dims, new.column_dims) = leaves[0], dims
    return new


# The matrix is the one leaf, so `contains_tracer` and the JAX transformations see a traced operator.
jax.tree_util.register_pytree_node(ArrayOperator, lambda op: ((op.data,), (op.dims, op.column_dims)), _from_leaf)


def _matmul(left: ArrayOperator, right: ArrayOperator) -> ArrayOperator:
    """Return the matrix product of two kernel operators."""
    if left.column_dims != right.dims:
        raise ValueError(f"Cannot multiply: the column dims {left.column_dims} do not match the row dims {right.dims}.")
    if left.isbra and right.shape[1] == 1:
        raise TypeError(
            "The product of a bra and a ket is not defined for an ArrayOperator: QuTiP returns a number and "
            "dynamiqs a 1 × 1 array. Take numpy.vdot() of the arrays of the two kets."
        )
    a, b = left.data, right.data
    if isinstance(a, _TRACED) or isinstance(b, _TRACED):
        if left.isoper and right.isoper and _keeps_layout(a, b):
            return ArrayOperator(diagonals.matmul(_layout(a), _layout(b)), left.dims, right.column_dims)
        # An operator in a sparse layout acts on a ket, or on a bra from the right, without its dense matrix.
        if right.isket and not isinstance(a, (np.ndarray, jax.Array)):
            return ArrayOperator(diagonals.apply(_layout(a), b), left.dims, right.column_dims)
        if left.isbra and not isinstance(b, (np.ndarray, jax.Array)):
            ket = diagonals.apply(diagonals.dagger(_layout(b)), a.conj().T)
            return ArrayOperator(ket.conj().T, left.dims, right.column_dims)
        a, b = _dense(a), _dense(b)
    return ArrayOperator(a @ b, left.dims, right.column_dims)


def sum_scaled(terms: Sequence[tuple[Any, Operator]]) -> Operator:
    """Add scaled operators in order, in their existing kernel or solver representation.

    Parameters
    ----------
    terms : sequence of (scalar, Operator)
        At least one coefficient and operator pair on a common space.
    """
    total = None
    for coefficient, op in terms:
        term = op if type(coefficient) in (int, float) and coefficient == 1 else coefficient * op
        total = term if total is None else total + term
    if total is None:
        raise ValueError("linear_combination needs at least one term.")
    return total


class ArrayAlgebra:
    r"""Operator algebra on NumPy, SciPy and JAX arrays, with no solver library.

    A local operator is a dense NumPy array. A product-space operator with
    numbers is a SciPy CSR array. An operator with a traced value holds the
    diagonal layout of :mod:`quchip.algebra.diagonals`: offsets that are
    numbers, and traced diagonals. A traced matrix with no known entries, such
    as one that ``from_array`` receives, stays a dense JAX array until an
    embedding gives it a sparse structure. A gradient passes through every
    method.

    Every callback receives this kernel. Its :class:`ArrayOperator` objects
    carry the tensor dimensions and use ``@`` for matrix products.

    The eigensystem of numbers comes from ``scipy.linalg.eigh``, always the
    Hermitian solver, which reads the lower triangle. Each eigenvector is
    scaled by the inverse of its BLAS norm. For a Hermitian matrix this is the
    eigensystem of ``qutip.Qobj.eigenstates()``, also inside a degenerate
    eigenspace. Traced values use ``jax.numpy.linalg.eigh``.

    Parameters
    ----------
    sparse : bool, default True
        Store a product-space operator with numbers as a CSR array, and one
        with traced values in the diagonal layout. With False, every operator
        that a method builds is dense.
    """

    def __init__(self, sparse: bool = True) -> None:
        self.sparse = bool(sparse)

    # ------------------------------------------------------------------
    # Array and scalar surface
    # ------------------------------------------------------------------

    @property
    def array_module(self) -> Any:
        """Return ``jax.numpy``, so that traced values stay traced."""
        return jnp

    def to_array(self, op: Operator) -> Any:
        r"""Return the dense matrix: a NumPy array for numbers, a JAX array for traced values.

        Parameters
        ----------
        op : Operator
            A kernel operator, an array, or an operator of a solver library.
        """
        if isinstance(op, ArrayOperator):
            return op.to_array()
        op = _solver_array(op)
        if sparse.issparse(op):
            op = op.toarray()
        return concrete_array_module(op).asarray(op)

    def _overlap(self, a: State, b: State) -> Any:
        left, right = self.to_array(a), self.to_array(b)
        value = (left.conj().reshape(-1) * right.reshape(-1)).sum()
        return value if contains_tracer(value) else complex(value)

    def norm(self, state_or_op: State | Operator) -> Any:
        r"""Return the Euclidean norm of a ket or a bra, or the trace norm of an operator.

        Parameters
        ----------
        state_or_op : State or Operator
            Ket, bra or matrix.
        """
        native = self.coerce_operator(state_or_op)
        array = native.to_array()
        xp = concrete_array_module(array)
        order = "nuc" if native.isoper else None
        value = xp.linalg.norm(array, order)
        return value if xp is jnp else float(value)

    def is_native_state(self, state: Any) -> bool:
        return isinstance(state, ArrayOperator)

    def _trace(self, op: Operator) -> Any:
        data = self.coerce_operator(op).data
        if isinstance(data, Diagonals):
            return diagonals.trace(data)
        if sparse.issparse(data):
            return complex(data.trace())
        value = concrete_array_module(data).trace(data)
        return value if contains_tracer(value) else complex(value)

    # ------------------------------------------------------------------
    # Operator factories
    # ------------------------------------------------------------------

    def destroy(self, n: int) -> Operator:
        return ArrayOperator(_ladder(n, 1))

    def create(self, n: int) -> Operator:
        return ArrayOperator(_ladder(n, -1))

    def number(self, n: int) -> Operator:
        return ArrayOperator(_ladder(n, 0))

    def identity(self, n: int) -> Operator:
        return ArrayOperator(np.eye(n, dtype=complex))

    def from_array(self, data: Any, dims: list[list[int]] | list[int] | None = None) -> Operator:
        r"""Construct a kernel operator, ket or bra from a matrix.

        Parameters
        ----------
        data : array_like
            Matrix, or a one-dimensional array, which becomes a ket. An
            operator of a solver library converts through its dense matrix.
        dims : list or None, default None
            Subsystem dimensions, flat or ``[[row_dims], [column_dims]]``. None
            keeps the dimensions of a kernel operator and treats any other
            input as one subsystem.
        """
        rows, columns = _split_dims(dims)
        if isinstance(data, ArrayOperator):
            if rows is None:
                return data
            return ArrayOperator(data.data, rows, columns)
        data = _solver_array(data)
        if sparse.issparse(data):
            matrix = sparse.csr_array(data, dtype=complex) if self.sparse else np.asarray(data.toarray(), dtype=complex)
        else:
            matrix = concrete_array_module(data).asarray(data, dtype=complex)
            if matrix.ndim == 1:
                matrix = matrix.reshape(-1, 1)
        return ArrayOperator(matrix, rows, columns)

    def diag(self, values: Any, dims: list[list[int]] | None = None) -> Operator:
        rows, columns = _split_dims(dims)
        xp = concrete_array_module(values)
        entries = xp.asarray(values, dtype=complex).reshape(-1)
        if self.sparse and xp is np:
            return ArrayOperator(sparse.csr_array(sparse.diags(entries, format="csr")), rows, columns)
        if self.sparse:
            return ArrayOperator(Diagonals((0,), entries[None, :]), rows, columns)
        return ArrayOperator(xp.diag(entries), rows, columns)

    def compact_operator(self, rows: Any, columns: Any, values: Any, size: int, *, dense: bool = False) -> Operator:
        r"""Construct an operator on ``size`` compact excitation states from its entries.

        Repeated entries add. Numbers give a CSR array. Traced values give the
        diagonal layout on any number of diagonals, so the operator keeps
        which positions are entries. When the entries lie on every diagonal,
        the layout stores up to twice the values of the dense matrix.

        Parameters
        ----------
        rows, columns : array_like of int
            Row and column index of each entry.
        values : array_like
            Value of each entry.
        size : int
            Number of compact states.
        dense : bool, default False
            Allocate the dense matrix that a solver requires, after a memory check.
        """
        if dense or not self.sparse:
            from quchip.utils.memory import dense_bytes, require_memory

            require_memory(dense_bytes(size, size, copies=2), task=f"A dense compact operator (dimension {size})",
                           remedy="Reduce the model, initial excitation support, or excitation cutoff.")
            xp = concrete_array_module(values)
            result = xp.zeros((size, size), dtype=complex)
            if xp is np:
                np.add.at(result, (rows, columns), values)
            else:
                result = result.at[rows, columns].add(values)
            return self.from_array(result, dims=[[size], [size]])
        if contains_tracer(values):
            return ArrayOperator(diagonals.from_entries(rows, columns, jnp.asarray(values), size))
        matrix = sparse.csr_array((np.asarray(values, dtype=complex), (rows, columns)), shape=(size, size))
        matrix.eliminate_zeros()
        return ArrayOperator(matrix)

    def compact_operators_fit(self, size: int, count: int) -> bool:
        r"""Return whether ``count`` compact operators on ``size`` states fit in the available memory.

        This estimate assumes a dense matrix for each operator.

        Parameters
        ----------
        size : int
            Number of compact states.
        count : int
            Number of operators that exist at the same time.
        """
        from quchip.utils.memory import dense_bytes, fits_memory

        return fits_memory(dense_bytes(size, size, copies=count))

    def to_canonical_operator(self, op: Operator) -> CanonicalOperator:
        r"""Convert a square kernel operator to the canonical form: CSR, diagonals or dense, as it is stored.

        Parameters
        ----------
        op : Operator
            Square operator.
        """
        native = self.coerce_operator(op)
        if native.shape[0] != native.shape[1]:
            raise ValueError(f"Only a square operator has a canonical form, got shape {native.shape}.")
        labels = tuple(str(index) for index in range(len(native.dims)))
        data = native.data
        if isinstance(data, Diagonals):
            return CanonicalOperator.from_dia(
                diagonals.entry_values(data), np.asarray(data.offsets, dtype=int), shape=native.shape, dims=native.dims,
                subsystem_labels=labels, support=data.support,
            )
        if sparse.issparse(data):
            csr = sparse.csr_array(data)
            if not csr.has_canonical_format:
                csr = csr.copy()
                csr.sum_duplicates()
            return CanonicalOperator.from_csr(
                csr.data, csr.indices, csr.indptr, shape=native.shape, dims=native.dims,
                subsystem_labels=labels,
            )
        return CanonicalOperator.from_dense(data, dims=native.dims, subsystem_labels=labels)

    def from_canonical_operator(self, canonical: CanonicalOperator) -> Operator:
        dims = tuple(canonical.dims)
        parts = (canonical.values, canonical.indices, canonical.indptr, canonical.offsets)
        traced = contains_tracer(parts)
        if self.sparse and canonical.layout != "dense" and traced and not contains_tracer(parts[1:]):
            if canonical.layout == "csr":
                indptr = np.asarray(canonical.indptr, dtype=np.int64)
                rows = np.repeat(np.arange(canonical.shape[0]), np.diff(indptr))
                return ArrayOperator(
                    diagonals.from_entries(rows, canonical.indices, canonical.values, canonical.shape[0]), dims)
            # A canonical operator can mark or fill a position outside the matrix, which is no entry.
            return ArrayOperator(diagonals.from_diagonals(
                canonical.offsets, canonical.values, canonical.support, canonical.shape[0]), dims)
        if canonical.layout == "dense" or not self.sparse or traced:
            dense = canonical.to_dense()
            return ArrayOperator(concrete_array_module(dense).asarray(dense, dtype=complex), dims)
        values = np.asarray(canonical._entry_values(), dtype=complex)
        if canonical.layout == "csr":
            indices, indptr = np.asarray(canonical.indices, dtype=int), np.asarray(canonical.indptr, dtype=int)
            return ArrayOperator(sparse.csr_array((values, indices, indptr), shape=canonical.shape), dims)
        offsets = np.asarray(canonical.offsets, dtype=int)
        return ArrayOperator(sparse.dia_array((values, offsets), shape=canonical.shape).tocsr(), dims)

    # ------------------------------------------------------------------
    # Operator algebra
    # ------------------------------------------------------------------

    def coerce_operator(self, op: Operator) -> Operator:
        r"""Return *op* as an :class:`ArrayOperator`, and pass one through unchanged.

        Parameters
        ----------
        op : Operator
            A kernel operator, an array, or an operator of a solver library.
        """
        return op if isinstance(op, ArrayOperator) else self.from_array(op)

    def dag(self, op: Operator) -> Operator:
        return self.coerce_operator(op).dag()

    def matmul(self, a: Operator, b: Operator) -> Operator:
        return _matmul(self.coerce_operator(a), self.coerce_operator(b))

    def linear_combination(self, terms: Sequence[tuple[Any, Operator]]) -> Operator:
        r"""Return ``Σᵢ cᵢ·Aᵢ``. With a traced value, operators with known entries add in one pass.

        Parameters
        ----------
        terms : sequence of (scalar, Operator)
            At least one coefficient and operator pair on a common space.
        """
        if not self.sparse or not any(isinstance(getattr(op, "data", op), _TRACED) or isinstance(coefficient, Tracer)
                                      for coefficient, op in terms):
            return sum_scaled(terms)
        pairs = [(coefficient, self.coerce_operator(op)) for coefficient, op in terms]
        first = pairs[0][1]
        if not (_keeps_layout(*(op.data for _, op in pairs)) and first.isoper
                and all(op.dims == first.dims and op.column_dims == first.column_dims and _is_scalar(coefficient)
                        for coefficient, op in pairs)):
            return sum_scaled(pairs)
        return first._with_data(diagonals.combination([(c, _layout(op.data)) for c, op in pairs]))

    def eigenenergies(self, op: Operator) -> Any:
        dense = self.to_array(op)
        if contains_tracer(dense):
            return jnp.linalg.eigvalsh(dense)
        return np.sort(scipy.linalg.eigvalsh(np.asarray(dense, dtype=complex)))

    def eigensystem_data(self, op: Operator) -> EigensystemData:
        r"""Return ascending eigenvalues, the eigenvector matrix, and the eigenkets on first use.

        Parameters
        ----------
        op : Operator
            Hermitian operator to diagonalize. The solver reads its lower triangle.
        """
        native = self.coerce_operator(op)
        dense = native.to_array()
        if contains_tracer(dense):
            evals, evecs = jnp.linalg.eigh(dense)
        else:
            evals, evecs = scipy.linalg.eigh(np.asarray(dense, dtype=complex))
            # The scaling of qutip.Qobj.eigenstates(), so that both give the same numbers.
            evecs = np.column_stack([evecs[:, k] * (1.0 / dznrm2(evecs[:, k])) for k in range(evecs.shape[1])])
        dims = native.dims

        def build_states() -> list[Any]:
            return [ArrayOperator(evecs[:, index:index + 1], dims) for index in range(evecs.shape[1])]

        return EigensystemData(eigenvalues=evals, eigenvector_matrix=evecs, _states_builder=build_states)

    # ------------------------------------------------------------------
    # States
    # ------------------------------------------------------------------

    def expect(self, op: Operator, state: State) -> Any:
        operator, native = self.coerce_operator(op), self.coerce_operator(state)
        applied = _matmul(operator, native)
        return self._overlap(native, applied) if native.shape[1] == 1 else self._trace(applied)

    def ptrace(self, state: State, keep: int | list[int], dims: list[int]) -> State:
        """Reduce a composite state onto subsystem(s) *keep* with a partial trace.

        Parameters
        ----------
        state
            Composite ket or density matrix over the subsystems in *dims*.
        keep
            Subsystem index (or indices) to keep, in ascending order. All
            other subsystems are traced out.
        dims
            Subsystem dimensions of the full composite space, in order.
        """
        kept = [keep] if isinstance(keep, int) else list(keep)
        array = self.to_array(state)
        xp = concrete_array_module(array)
        if array.shape[1] == 1:
            array = array @ array.conj().T
        count = len(dims)
        rho = array.reshape(list(dims) + list(dims))
        for index in reversed(sorted(set(range(count)) - set(kept))):
            rho = xp.trace(rho, axis1=index, axis2=index + count)
            count -= 1
        kept_dims = tuple(dims[index] for index in sorted(kept))
        return ArrayOperator(rho.reshape(prod(kept_dims), prod(kept_dims)), kept_dims)

    def permute_state(self, state: State, dims: Sequence[int], order: Sequence[int]) -> State:
        array = self.to_array(state)
        xp = concrete_array_module(array)
        dims = list(dims)
        new_dims = tuple(dims[index] for index in order)
        if array.shape[1] == 1:
            permuted = xp.transpose(array.reshape(dims), tuple(order))
            return ArrayOperator(permuted.reshape(-1, 1), new_dims)
        axes = list(order) + [len(dims) + index for index in order]
        permuted = xp.transpose(array.reshape(dims + dims), axes)
        return ArrayOperator(permuted.reshape(prod(dims), prod(dims)), new_dims)

    # ------------------------------------------------------------------
    # Embedding and state factories
    # ------------------------------------------------------------------

    def tensor(self, *operators: Operator) -> Operator:
        r"""Return the tensor product of operators or of states, with the dimensions of every factor.

        Operators with numbers give a CSR array. Operators with a traced
        factor give the diagonal layout, unless that stores more than the
        dense product. States give a dense array.

        Parameters
        ----------
        *operators : Operator
            Factors in tensor-product order.
        """
        factors = [self.coerce_operator(op) for op in operators]
        if not factors:
            raise ValueError("tensor needs at least one factor.")
        if len(factors) == 1:
            return factors[0]
        rows = tuple(dim for factor in factors for dim in factor.dims)
        columns = tuple(dim for factor in factors for dim in factor.column_dims)
        data = [factor.data for factor in factors]
        square = all(factor.shape[0] == factor.shape[1] for factor in factors)
        traced = any(isinstance(matrix, _TRACED) for matrix in data)
        if self.sparse and square and not traced:
            if prod(rows) <= _DENSE_PRODUCT_DIMENSION:
                # A small product is cheaper as one dense array than through SciPy's sparse product.
                product = reduce(np.kron, [np.asarray(_dense(matrix), dtype=complex) for matrix in data])
                return ArrayOperator(_csr(*_entries(product), product.shape[0], ordered=True), rows, columns)
            product = reduce(lambda left, right: sparse.kron(left, right, format="csr"), data)
            return ArrayOperator(sparse.csr_array(product), rows, columns)
        if self.sparse and square and traced:
            layouts = [_layout(matrix) for matrix in data]
            # A traced dense factor has every diagonal, and the layout must not store more than the dense product.
            if _keeps_layout(*data) or prod(len(layout.offsets) for layout in layouts) < prod(rows):
                return ArrayOperator(reduce(diagonals.kron, layouts), rows, columns)
        dense = [_dense(matrix) for matrix in data]
        xp = concrete_array_module(*dense)
        return ArrayOperator(reduce(xp.kron, dense), rows, columns)

    def embed(self, op: Operator, device_index: int, dims: Sequence[int]) -> Operator:
        local = self.coerce_operator(op)
        count = len(dims)
        if device_index < 0 or device_index >= count:
            raise ValueError(f"device_index {device_index} out of range for {count} devices")
        if local.shape[0] != dims[device_index]:
            raise ValueError(
                f"Operator dimension {local.shape[0]} does not match dims[{device_index}] = {dims[device_index]}"
            )
        # A traced dense operator can occupy every diagonal of its local space.
        if not self.sparse or (isinstance(local.data, Tracer) and 2 * local.shape[0] - 1 >= prod(dims)):
            return self.tensor(*(local if i == device_index else self.identity(d) for i, d in enumerate(dims)))
        if isinstance(local.data, _TRACED):
            return ArrayOperator(diagonals.embedded(_layout(local.data), (device_index,), dims), tuple(dims))
        return ArrayOperator(_embedded_csr(local.data, (device_index,), dims), tuple(dims))

    def embed_two_body(self, op_ab: Operator, index_a: int, index_b: int, dims: Sequence[int]) -> Operator:
        validate_two_body_indices(index_a, index_b, dims)
        local = self.coerce_operator(op_ab)
        expected = dims[index_a] * dims[index_b]
        if local.shape != (expected, expected):
            raise ValueError(
                f"Two-body operator dimension {local.shape[0]} does not match "
                f"dims[{index_a}]*dims[{index_b}] = {expected}"
            )
        data = local.data
        if self.sparse and isinstance(data, _TRACED):
            # A traced dense operator has every diagonal, which the layout must hold in fewer rows than the matrix.
            if _keeps_layout(data) or (2 * dims[index_a] - 1) * (2 * dims[index_b] - 1) < prod(dims):
                return ArrayOperator(diagonals.embedded(_layout(data), (index_a, index_b), dims), tuple(dims))
        if not self.sparse or isinstance(data, _TRACED):
            data = _dense(data)
            return ArrayOperator(embed_array(data, (index_a, index_b), dims, concrete_array_module(data)), tuple(dims))
        return ArrayOperator(_embedded_csr(data, (index_a, index_b), dims), tuple(dims))

    def basis(self, n: int, k: int) -> State:
        vector = np.zeros((n, 1), dtype=complex)
        vector[k, 0] = 1.0
        return ArrayOperator(vector)

    def tensor_states(self, *states: State) -> State:
        r"""Return the tensor product of states (defaults to :meth:`tensor`).

        Parameters
        ----------
        *states : State
            Factors in tensor-product order.
        """
        return self.tensor(*states)

    def coherent(self, n: int, alpha: Any) -> State:
        r"""Build the coherent state :math:`|\alpha\rangle` of an *n*-level mode: the displacement of the vacuum.

        The state is :math:`\exp(\alpha a^\dagger - \alpha^* a)\,|0\rangle` with the
        *n*-level lowering operator, as ``qutip.coherent`` and ``dynamiqs.coherent``
        build it. Its norm is 1 at every truncation, and it approaches the
        analytic series when *n* is far above :math:`|\alpha|^2`.

        Parameters
        ----------
        n : int
            Fock-space truncation.
        alpha : complex
            Dimensionless coherent-state amplitude. A traced value stays traced.
        """
        lowering = np.diag(np.sqrt(np.arange(1.0, n)), 1)
        if contains_tracer(alpha):
            from jax.scipy.linalg import expm

            amplitude = jnp.asarray(alpha, dtype=complex)
            generator = amplitude * lowering.T - jnp.conj(amplitude) * lowering
            return ArrayOperator(expm(generator)[:, :1])
        scalar = complex(alpha)
        displacement = scipy.linalg.expm(scalar * lowering.T - scalar.conjugate() * lowering)
        return self.from_array(np.ascontiguousarray(displacement[:, :1]))

    def state_to_dm(self, state: State) -> State:
        native = self.coerce_operator(state)
        return _matmul(native, native.dag()) if native.shape[1] == 1 else native

    def is_ket(self, state: State) -> bool:
        shape = tuple(state.shape)
        return len(shape) == 1 or (len(shape) == 2 and shape[1] == 1)

    def as_density_matrix(self, state: State) -> State:
        r"""Promote a ket to its density matrix, and pass a density matrix through unchanged.

        Parameters
        ----------
        state : State
            Ket or density matrix to inspect or convert.
        """
        return self.state_to_dm(state) if self.is_ket(state) else state


_KERNEL = ArrayAlgebra()


def array_kernel() -> ArrayAlgebra:
    """Return the shared array kernel, the algebra on which the statics run."""
    return _KERNEL


def _split_dims(dims: Any) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    """Return the row and column dims of ``[[rows], [columns]]``, of a flat list, or of None."""
    if dims is None:
        return None, None
    if dims and isinstance(dims[0], (list, tuple)):
        rows = tuple(int(d) for d in dims[0])
        columns = tuple(int(d) for d in dims[1]) if len(dims) > 1 else None
        return rows, columns
    return tuple(int(d) for d in dims), None
