"""The array kernel: the operator algebra of the core on NumPy, SciPy and JAX.

:class:`ArrayAlgebra` implements :class:`~quchip.algebra.protocol.OperatorAlgebra`
with no solver library. Its operators and states are :class:`ArrayOperator`
objects, which hold a matrix and the subsystem dimensions of its rows and
columns.
"""
# Concrete operands combine on the host, so a constant operator compiles no XLA
# program. Traced operands stay in JAX.

from __future__ import annotations

from functools import lru_cache, reduce
from math import prod
from numbers import Number
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg
from scipy import sparse
from scipy.linalg.blas import dznrm2

from quchip.algebra.canonical import CanonicalOperator
from quchip.algebra.containers import EigensystemData
from quchip.algebra.dims import embed_array, validate_two_body_indices
from quchip.algebra.protocol import Operator, OperatorAlgebra, State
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
    return data.toarray() if sparse.issparse(data) else data


class ArrayOperator:
    r"""An operator, a ket or a bra of the array kernel.

    The matrix is always two-dimensional: ``(n, n)`` for an operator,
    ``(n, 1)`` for a ket and ``(1, n)`` for a bra. It is a NumPy array, a
    SciPy CSR array for a product-space operator with numbers, or a JAX array
    for traced values.

    Arithmetic gives the result that the QuTiP and the dynamiqs operators both
    give, and raises :class:`TypeError` where the two differ:

    * ``a + b`` and ``a - b`` add two operators of the same dimensions. A
      scalar term raises, apart from an exact zero, so that ``sum(ops)`` works.
    * ``c * a``, ``a * c`` and ``a / c`` scale by a scalar ``c``.
      ``a * b`` with two operators raises: QuTiP reads it as the matrix
      product and dynamiqs as the elementwise product. Write ``a @ b``.
    * ``a @ b`` is the matrix product. A bra times a ket raises: QuTiP returns
      a number and dynamiqs a 1 × 1 array. Call
      :meth:`ArrayAlgebra.overlap`.
    * ``a.dag()`` is the Hermitian conjugate.

    ``numpy.asarray(a)`` returns the dense matrix of an operator with numbers.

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
        return ArrayOperator(self.data.conj().T, self.column_dims, self.dims)

    def to_array(self) -> Any:
        """Return the dense matrix: a NumPy array for numbers, a JAX array for traced values."""
        return _dense(self.data)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        del copy
        return np.asarray(_dense(self.data), dtype=dtype)

    def __repr__(self) -> str:
        kind = "ket" if self.isket else "bra" if self.isbra else "operator"
        storage = "csr" if sparse.issparse(self.data) else type(self.data).__name__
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
        return self._with_data(-self.data)

    def __pos__(self) -> "ArrayOperator":
        return self

    def _scaled(self, factor: Any, *, divide: bool = False) -> "ArrayOperator":
        if not _is_scalar(factor):
            raise TypeError(
                "The product a * b of two operators is not defined for an ArrayOperator: QuTiP reads it as the "
                "matrix product and dynamiqs as the elementwise product. Write a @ b for the matrix product."
            )
        data = self.data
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


def _matmul(left: ArrayOperator, right: ArrayOperator) -> ArrayOperator:
    """Return the matrix product of two kernel operators."""
    if left.column_dims != right.dims:
        raise ValueError(f"Cannot multiply: the column dims {left.column_dims} do not match the row dims {right.dims}.")
    if left.isbra and right.shape[1] == 1:
        raise TypeError(
            "The product of a bra and a ket is not defined for an ArrayOperator: QuTiP returns a number and "
            "dynamiqs a 1 × 1 array. Call overlap(a, b) of the algebra."
        )
    a, b = left.data, right.data
    if sparse.issparse(a) and contains_tracer(b):
        a = a.toarray()
    if sparse.issparse(b) and contains_tracer(a):
        b = b.toarray()
    return ArrayOperator(a @ b, left.dims, right.column_dims)


class ArrayAlgebra(OperatorAlgebra):
    r"""Operator algebra on NumPy, SciPy and JAX arrays, with no solver library.

    A local operator is a dense NumPy array. A product-space operator with
    numbers is a SciPy CSR array. An operator with a traced value is a dense
    JAX array, so a gradient passes through every method.

    Each method gives the result of the QuTiP and the dynamiqs backends. The
    native operator is :class:`ArrayOperator`, whose arithmetic raises where
    those two disagree, so a callback that combines native operators gets the
    same operator on every algebra or an error.

    The eigensystem of numbers comes from ``scipy.linalg.eigh``, always the
    Hermitian solver, which reads the lower triangle. Each eigenvector is
    scaled by the inverse of its BLAS norm. For a Hermitian matrix this is the
    eigensystem of ``qutip.Qobj.eigenstates()``, also inside a degenerate
    eigenspace. Traced values use ``jax.numpy.linalg.eigh``.

    Parameters
    ----------
    sparse : bool, default True
        Store a product-space operator with numbers as a CSR array. With
        False, every operator is dense.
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
        if hasattr(op, "to_jax"):
            op = op.to_jax()
        elif hasattr(op, "full"):
            op = op.full()
        elif sparse.issparse(op):
            op = op.toarray()
        return concrete_array_module(op).asarray(op)

    def overlap(self, a: State, b: State) -> Any:
        r"""Return the scalar inner product ⟨a|b⟩ for two kets.

        Parameters
        ----------
        a, b : State
            Kets in the same Hilbert space, where the first is conjugated.
        """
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
        r"""Return whether *state* is an :class:`ArrayOperator`.

        Parameters
        ----------
        state : State
            Ket or density matrix to inspect.
        """
        return isinstance(state, ArrayOperator)

    def trace(self, op: Operator) -> Any:
        r"""Return the scalar trace ``Tr(op)``.

        Parameters
        ----------
        op : Operator
            Square operator.
        """
        data = self.coerce_operator(op).data
        if sparse.issparse(data):
            return complex(data.trace())
        value = concrete_array_module(data).trace(data)
        return value if contains_tracer(value) else complex(value)

    # ------------------------------------------------------------------
    # Operator factories
    # ------------------------------------------------------------------

    def destroy(self, n: int) -> Operator:
        r"""Build the annihilation operator :math:`\hat a` for an *n*-level Fock space.

        Parameters
        ----------
        n : int
            Positive Hilbert-space dimension.
        """
        return ArrayOperator(_ladder(n, 1))

    def create(self, n: int) -> Operator:
        r"""Build the creation operator :math:`\hat a^\dagger` for an *n*-level Fock space.

        Parameters
        ----------
        n : int
            Positive Hilbert-space dimension.
        """
        return ArrayOperator(_ladder(n, -1))

    def number(self, n: int) -> Operator:
        r"""Build the number operator :math:`\hat n = \hat a^\dagger \hat a`.

        Parameters
        ----------
        n : int
            Positive Hilbert-space dimension.
        """
        return ArrayOperator(_ladder(n, 0))

    def identity(self, n: int) -> Operator:
        r"""Build the identity operator for an *n*-level space.

        Parameters
        ----------
        n : int
            Positive Hilbert-space dimension.
        """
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
        if hasattr(data, "to_jax"):
            data = data.to_jax()
        elif hasattr(data, "full"):
            data = data.full()
        if sparse.issparse(data):
            matrix = sparse.csr_array(data, dtype=complex) if self.sparse else np.asarray(data.toarray(), dtype=complex)
        else:
            matrix = concrete_array_module(data).asarray(data, dtype=complex)
            if matrix.ndim == 1:
                matrix = matrix.reshape(-1, 1)
        return ArrayOperator(matrix, rows, columns)

    def diag(self, values: Any, dims: list[list[int]] | None = None) -> Operator:
        r"""Construct a diagonal operator from main-diagonal *values*.

        Parameters
        ----------
        values : array_like
            Main-diagonal entries, flattened in input order.
        dims : list or None, default None
            Subsystem dimensions as in :meth:`from_array`. None uses one subsystem.
        """
        rows, columns = _split_dims(dims)
        xp = concrete_array_module(values)
        entries = xp.asarray(values, dtype=complex).reshape(-1)
        if self.sparse and xp is np:
            return ArrayOperator(sparse.csr_array(sparse.diags(entries, format="csr")), rows, columns)
        return ArrayOperator(xp.diag(entries), rows, columns)

    def compact_operator(self, rows: Any, columns: Any, values: Any, size: int) -> Operator:
        r"""Construct an operator on ``size`` compact excitation states from its entries.

        Repeated entries add. Numbers give a CSR array. Traced values give a
        dense array, after the memory check of the default.

        Parameters
        ----------
        rows, columns : array_like of int
            Row and column index of each entry.
        values : array_like
            Value of each entry.
        size : int
            Number of compact states.
        """
        if not self.sparse or contains_tracer(values):
            return super().compact_operator(rows, columns, values, size)
        matrix = sparse.csr_array((np.asarray(values, dtype=complex), (rows, columns)), shape=(size, size))
        matrix.eliminate_zeros()
        return ArrayOperator(matrix)

    def to_canonical_operator(self, op: Operator) -> CanonicalOperator:
        r"""Convert a square kernel operator to the canonical form, CSR or dense as it is stored.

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
        if sparse.issparse(data):
            csr = sparse.csr_array(data)
            if not csr.has_canonical_format:
                csr = csr.copy()
                csr.sum_duplicates()
            return CanonicalOperator.from_csr(
                csr.data, csr.indices, csr.indptr, shape=native.shape, dims=native.dims, basis="fock",
                subsystem_labels=labels,
            )
        return CanonicalOperator.from_dense(data, dims=native.dims, basis="fock", subsystem_labels=labels)

    def from_canonical_operator(self, canonical: CanonicalOperator) -> Operator:
        r"""Reconstruct a kernel operator from the canonical form.

        Parameters
        ----------
        canonical : CanonicalOperator
            Solver-neutral matrix with its tensor dimensions.
        """
        dims = tuple(canonical.dims)
        parts = (canonical.values, canonical.indices, canonical.indptr, canonical.offsets)
        if canonical.layout == "dense" or not self.sparse or contains_tracer(parts):
            dense = canonical.to_dense()
            return ArrayOperator(concrete_array_module(dense).asarray(dense, dtype=complex), dims)
        values = np.asarray(canonical.values, dtype=complex)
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
        r"""Return the Hermitian conjugate ``op†``.

        Parameters
        ----------
        op : Operator
            Operator, ket or bra.
        """
        return self.coerce_operator(op).dag()

    def matmul(self, a: Operator, b: Operator) -> Operator:
        r"""Return the matrix product ``a @ b``.

        Parameters
        ----------
        a, b : Operator
            Left and right matrix factors with compatible dimensions.
        """
        return _matmul(self.coerce_operator(a), self.coerce_operator(b))

    def eigenenergies(self, op: Operator) -> Any:
        r"""Return the ascending eigenvalues of a Hermitian operator.

        Parameters
        ----------
        op : Operator
            Hermitian operator to diagonalize.
        """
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
        r"""Return the expectation value ⟨state|op|state⟩ for a ket or a density matrix.

        Parameters
        ----------
        op : Operator
            Observable with the same tensor dimensions as state.
        state : State
            Ket or density matrix, not normalized by the method.
        """
        operator, native = self.coerce_operator(op), self.coerce_operator(state)
        vector = native.to_array()
        if native.shape[1] == 1:
            applied = _matmul(operator, native).to_array()
            value = (vector.conj().reshape(-1) * applied.reshape(-1)).sum()
        else:
            data = _matmul(operator, native).data
            value = data.trace() if sparse.issparse(data) else concrete_array_module(data).trace(data)
        return value if contains_tracer(value) else complex(value)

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
        r"""Reorder the subsystems of a composite state.

        Parameters
        ----------
        state : State
            Ket or density matrix in the current tensor order.
        dims : sequence of int
            Current subsystem dimensions.
        order : sequence of int
            ``order[i]`` is the current index of the subsystem that takes position ``i``.
        """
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

        Operators with numbers give a CSR array. States and traced factors
        give a dense array.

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
        if self.sparse and square and not contains_tracer(data):
            if prod(rows) <= _DENSE_PRODUCT_DIMENSION:
                # A small product is cheaper as one dense array than through SciPy's sparse product.
                product = reduce(np.kron, [np.asarray(_dense(matrix), dtype=complex) for matrix in data])
                return ArrayOperator(_csr(*_entries(product), product.shape[0], ordered=True), rows, columns)
            product = reduce(lambda left, right: sparse.kron(left, right, format="csr"), data)
            return ArrayOperator(sparse.csr_array(product), rows, columns)
        dense = [_dense(matrix) for matrix in data]
        xp = concrete_array_module(*dense)
        return ArrayOperator(reduce(xp.kron, dense), rows, columns)

    def embed(self, op: Operator, device_index: int, dims: Sequence[int]) -> Operator:
        """Embed a single-device operator at *device_index* into the full tensor space.

        Parameters
        ----------
        op
            Single-device operator whose dimension matches ``dims[device_index]``.
        device_index
            Position of *op* in the tensor product.
        dims
            Subsystem dimensions of the full space, in order.
        """
        local = self.coerce_operator(op)
        if not self.sparse or contains_tracer(local.data):
            return super().embed(local, device_index, dims)
        count = len(dims)
        if device_index < 0 or device_index >= count:
            raise ValueError(f"device_index {device_index} out of range for {count} devices")
        if local.shape[0] != dims[device_index]:
            raise ValueError(
                f"Operator dimension {local.shape[0]} does not match dims[{device_index}] = {dims[device_index]}"
            )
        return ArrayOperator(_embedded_csr(local.data, (device_index,), dims), tuple(dims))

    def embed_two_body(self, op_ab: Operator, index_a: int, index_b: int, dims: Sequence[int]) -> Operator:
        r"""Embed a two-body operator on devices *index_a* ⊗ *index_b* into the full space.

        Parameters
        ----------
        op_ab : Operator
            Two-subsystem operator, in index_a then index_b tensor order.
        index_a, index_b : int
            Distinct positions of the target subsystems in dims.
        dims : sequence of int
            Full tensor-product dimensions in chip order.
        """
        validate_two_body_indices(index_a, index_b, dims)
        local = self.coerce_operator(op_ab)
        expected = dims[index_a] * dims[index_b]
        if local.shape != (expected, expected):
            raise ValueError(
                f"Two-body operator dimension {local.shape[0]} does not match "
                f"dims[{index_a}]*dims[{index_b}] = {expected}"
            )
        data = local.data
        if not self.sparse or contains_tracer(data):
            data = _dense(data)
            return ArrayOperator(embed_array(data, (index_a, index_b), dims, concrete_array_module(data)), tuple(dims))
        return ArrayOperator(_embedded_csr(data, (index_a, index_b), dims), tuple(dims))

    def basis(self, n: int, k: int) -> State:
        r"""Build the Fock basis ket :math:`|k\rangle` in an *n*-level space.

        Parameters
        ----------
        n : int
            Hilbert-space dimension.
        k : int
            Number-state index, satisfying 0 <= k < n.
        """
        vector = np.zeros((n, 1), dtype=complex)
        vector[k, 0] = 1.0
        return ArrayOperator(vector)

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
        amplitude = complex(alpha)
        generator = amplitude * lowering.T - amplitude.conjugate() * lowering
        return ArrayOperator(np.ascontiguousarray(scipy.linalg.expm(generator)[:, :1]))

    def state_to_dm(self, state: State) -> State:
        r"""Return a density matrix, or pass *state* through if *state* is already one.

        Parameters
        ----------
        state : State
            Ket or density matrix.
        """
        native = self.coerce_operator(state)
        return _matmul(native, native.dag()) if native.shape[1] == 1 else native

    def is_ket(self, state: State) -> bool:
        r"""Return whether *state* is a ket (flat or column vector) and not a density matrix.

        Parameters
        ----------
        state : State
            Ket or density matrix.
        """
        shape = tuple(state.shape)
        return len(shape) == 1 or (len(shape) == 2 and shape[1] == 1)



_KERNEL = ArrayAlgebra()


def array_kernel() -> ArrayAlgebra:
    """Return the shared array kernel, the algebra on which the statics run."""
    return _KERNEL


def numbers_for(algebra: OperatorAlgebra | None, values: Any) -> Any:
    r"""Return kernel numbers in the array type of *algebra*.

    The kernel computes numbers as NumPy arrays and traced values as JAX
    arrays. A solver backend on JAX receives its numbers as JAX arrays. Traced
    values pass unchanged, and so do all values for the kernel, for a backend
    on NumPy, and for None, which stands for the default backend.

    Parameters
    ----------
    algebra : OperatorAlgebra or None
        The algebra of the call, or None for the default backend.
    values : array_like
        Numbers or traced values from the kernel.
    """
    if algebra is None or isinstance(algebra, ArrayAlgebra) or algebra.array_module is not jnp:
        return values
    if not isinstance(values, (np.ndarray, np.generic)) and contains_tracer(values):
        return values
    # Inside a JAX trace a plain conversion returns a traced constant, which a cache of the chip
    # must never hold. Evaluated at compile time, the numbers stay numbers.
    with jax.ensure_compile_time_eval():
        return jnp.asarray(values)

def _split_dims(dims: Any) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    """Return the row and column dims of ``[[rows], [columns]]``, of a flat list, or of None."""
    if dims is None:
        return None, None
    if dims and isinstance(dims[0], (list, tuple)):
        rows = tuple(int(d) for d in dims[0])
        columns = tuple(int(d) for d in dims[1]) if len(dims) > 1 else None
        return rows, columns
    return tuple(int(d) for d in dims), None
