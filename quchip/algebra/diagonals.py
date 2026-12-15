"""The diagonal layout: a square matrix with traced values as concrete offsets and traced diagonals.

Each rule computes the offsets and the support of its result on the host, from
the offsets, the support and the dimensions of its operands. No rule reads a
value to decide the structure, so one trace serves every value, and ``jit``,
``grad`` and ``vmap`` see fixed shapes.
"""

from __future__ import annotations

from math import prod
from typing import Any, Iterable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "Diagonals",
    "apply",
    "combination",
    "dagger",
    "embedded",
    "entry_values",
    "from_dense",
    "from_diagonals",
    "from_entries",
    "inside",
    "kron",
    "matmul",
    "pack_for_solver",
    "scaled",
    "sum_rows",
    "to_dense",
    "trace",
]


class Diagonals:
    """A square matrix as its stored diagonals.

    ``values[r, j]`` is the entry at row ``j - offsets[r]`` and column ``j``. It
    is zero where that row lies outside the matrix. ``offsets`` is ascending.
    ``support`` marks the stored positions that are entries of the operator,
    and None marks every position inside the matrix. A position of the support
    stays an entry when its traced value is zero. The layout is a JAX pytree
    with ``values`` as its leaf. The offsets and the support are its
    structure, which a compiled function is cached by, so the layout holds its
    own read-only copy of the support that a caller hands over, without the
    positions outside the matrix. Layouts share their supports, which are
    read-only: the result of a rule can hold the array of its operand.

    A stored value at a position that is no entry is not part of the
    operator: no rule reads it, also as a derivative. :func:`entry_values`
    gives the values with zero there.

    A layout is fixed after it is built: an assignment to one of its
    attributes raises ``AttributeError``. A layout owns its support. It
    borrows the values that a caller hands to the constructor or to the pytree
    functions, and reads them through the support. A rule result shows its
    values read-only. On CPU, a sum of one term with the coefficient one can
    share the NumPy storage of its operand, so a caller who writes to an
    array that a layout borrows can change such a result too. A copy and a
    pickle of a layout with NumPy values hold values of their own. These can
    be written for a layout that masks when it is read, and are read-only
    for a rule result and its copies. A caller who sets a ``writeable`` flag
    back, or who reaches the memory through the buffer protocol, is outside
    this contract.
    """

    __slots__ = ("offsets", "values", "support", "_zeroed")

    offsets: tuple[int, ...]
    values: Any
    support: np.ndarray | None
    _zeroed: bool

    def __init__(self, offsets: Iterable[int], values: Any, support: np.ndarray | None = None) -> None:
        offsets = tuple(int(offset) for offset in offsets)
        # An array of the caller can have a writable view, also when it is read-only itself.
        own = None if support is None else np.array(support, dtype=bool) & inside(offsets, int(values.shape[-1]))
        # The values of a caller can hold anything where a stored position is no entry.
        _build(self, offsets, values, own, False)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"A Diagonals is fixed after it is built, so {name!r} cannot be set.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"A Diagonals is fixed after it is built, so {name!r} cannot be deleted.")

    def __reduce__(self) -> tuple[Any, ...]:
        return _rebuilt, (self.offsets, self.values, self.support, self._zeroed)

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the matrix."""
        size = int(self.values.shape[-1])
        return (size, size)


class _Structure:
    """The offsets and the support of a layout, as the hashable static part of its pytree."""

    __slots__ = ("offsets", "support", "_key")

    def __init__(self, offsets: tuple[int, ...], support: np.ndarray | None) -> None:
        self.offsets, self.support = offsets, support
        self._key: int | None = None

    def __hash__(self) -> int:
        if self._key is None:
            self._key = hash((self.offsets, None if self.support is None else self.support.tobytes()))
        return self._key

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _Structure) or self.offsets != other.offsets:
            return False
        if self.support is None or other.support is None:
            return self.support is other.support
        return self.support is other.support or np.array_equal(self.support, other.support)

    def __reduce__(self) -> tuple[Any, ...]:
        return _restored_structure, (self.offsets, self.support)


def _restored_structure(offsets: tuple[int, ...], support: np.ndarray | None) -> _Structure:
    """Return the copy of a structure, for ``copy`` and ``pickle``, with its own read-only support."""
    own = None if support is None else np.array(support, dtype=bool)
    if own is not None:
        own.flags.writeable = False
    return _Structure(tuple(offsets), own)


_set = object.__setattr__


def _build(layout: Diagonals, offsets: tuple[int, ...], values: Any, support: np.ndarray | None,
           zeroed: bool) -> Diagonals:
    """Fill the attributes of a new layout. The support becomes read-only, and has no base that can be written.

    ``zeroed`` states that the values are zero wherever a stored position is no entry.
    """
    if support is not None:
        if _has_writable_base(support):
            support = support.copy()
        support.flags.writeable = False
    _set(layout, "offsets", offsets)
    _set(layout, "values", values)
    _set(layout, "support", support)
    _set(layout, "_zeroed", zeroed)
    return layout


def _has_writable_base(array: np.ndarray) -> bool:
    """Return if *array* is a view of memory that another array can write."""
    base = array.base
    while base is not None:
        if not isinstance(base, np.ndarray) or base.flags.writeable:
            return True
        base = base.base
    return False


def _rebuilt(offsets: tuple[int, ...], values: Any, support: np.ndarray | None, zeroed: bool) -> Diagonals:
    """Return the copy of a layout, for ``copy`` and ``pickle``."""
    own = None if support is None else np.array(support, dtype=bool)
    if isinstance(values, np.ndarray):
        # A pickle with out-of-band buffers restores an array on memory that the caller can write.
        values = values.copy()
        values.flags.writeable = not zeroed
    return _build(object.__new__(Diagonals), tuple(offsets), values, own, zeroed)


def _from_values(structure: _Structure, leaves: Sequence[Any]) -> Diagonals:
    # The values of a pytree can hold anything where a stored position is no entry.
    return _build(object.__new__(Diagonals), structure.offsets, leaves[0], structure.support, False)


# The diagonals are the one leaf, so the JAX transformations and `contains_tracer` see the traced values,
# and the offsets and the support stay numbers.
jax.tree_util.register_pytree_node(
    Diagonals, lambda matrix: ((matrix.values,), _Structure(matrix.offsets, matrix.support)), _from_values)


def _adopting(offsets: Iterable[int], values: Any, support: np.ndarray | None = None) -> Diagonals:
    """Return the layout of a rule: it takes the support that the rule has just built with no copy.

    The rule gives values that are zero wherever a stored position is no entry.
    """
    if isinstance(values, np.ndarray):
        # The values are read with no mask, so a write must not put a value where there is no entry.
        values.flags.writeable = False
    return _build(object.__new__(Diagonals), tuple(int(offset) for offset in offsets), values, support, True)


def _picked(values: Any, rows: Any, columns: np.ndarray, valid: np.ndarray) -> Any:
    """Return ``values[rows, columns]`` where ``valid`` and zero elsewhere, for NumPy and for JAX values."""
    if isinstance(values, np.ndarray):
        return np.where(valid, values[rows, np.where(valid, columns, 0)], 0)
    # A column outside the stored row reads the fill value.
    return values.at[rows, np.where(valid, columns, values.shape[-1])].get(mode="fill", fill_value=0)


def inside(offsets: Iterable[int], size: int) -> np.ndarray:
    """Return the stored positions of each diagonal that lie inside a matrix of ``size`` rows."""
    rows = np.arange(size) - np.asarray(offsets, dtype=np.int64).reshape(-1, 1)
    return (rows >= 0) & (rows < size)


def _support(matrix: Diagonals) -> np.ndarray:
    return inside(matrix.offsets, matrix.shape[0]) if matrix.support is None else matrix.support


def entry_values(matrix: Diagonals) -> Any:
    """Return the stored values with zero wherever a stored position is no entry, also as a derivative.

    The result of a rule holds such values already. The values of a layout
    from the constructor or from a pytree are masked here: numbers on the
    host, and traced values with a select that stays in the program.
    """
    if matrix._zeroed:
        return matrix.values
    entries = _support(matrix)
    if entries.all():
        return matrix.values
    if isinstance(matrix.values, np.ndarray):
        return np.where(entries, matrix.values, 0.0)
    return jnp.where(entries, matrix.values, 0.0)


def sum_rows(rows: np.ndarray, values: Any, count: int) -> Any:
    """Add ``values`` into ``count`` complex rows at host indices ``rows``, where distinct rows need no scatter."""
    values = jnp.asarray(values, dtype=jnp.complex128)
    if np.unique(rows).size < rows.size:
        return jnp.zeros((count, values.shape[-1]), dtype=jnp.complex128).at[rows].add(values)
    order = np.argsort(rows)
    if rows.size == count and np.array_equal(rows[order], np.arange(count)):
        return values if np.array_equal(order, np.arange(count)) else values[order]
    return jnp.zeros((count, values.shape[-1]), dtype=jnp.complex128).at[rows].set(values)


def _merged_support(rows: np.ndarray, support: np.ndarray, count: int) -> np.ndarray:
    merged = np.zeros((count, support.shape[-1]), dtype=bool)
    if rows.size == count:
        # Every row of the result has one source.
        merged[rows] = support
    else:
        np.logical_or.at(merged, rows, support)
    return merged


def _sum_entries(shape: tuple[int, ...], index: tuple[np.ndarray, ...], values: Any) -> Any:
    """Sum repeated indices, keeping concrete values on the host and traced values in JAX."""
    if isinstance(values, np.ndarray):
        stored = np.zeros(shape, dtype=complex)
        np.add.at(stored, index, values)
        return stored
    return jnp.zeros(shape, dtype=jnp.complex128).at[index].add(values)


def pack_for_solver(
    rows: np.ndarray, columns: np.ndarray, values: Any, size: int,
) -> tuple[tuple[int, ...] | None, Any]:
    """Keep the offsets of sparse entries, even when padding costs more than dense storage.

    A full set of coordinates gives a dense matrix and no offsets. Repeated entries count once.
    """
    if rows.size >= size**2 and np.unique(rows * size + columns).size == size**2:
        return None, _sum_entries((size, size), (rows, columns), values)
    layout = from_entries(rows, columns, values, size)
    return layout.offsets, layout.values


def from_entries(rows: Any, columns: Any, values: Any, size: int) -> Diagonals:
    """Build the layout from the entries of a matrix of ``size`` rows. Repeated entries add.

    The entries are the support, so an entry stays one when its value is zero.
    """
    rows, columns = np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)
    offsets, diagonal = np.unique(columns - rows, return_inverse=True)
    index = (diagonal.reshape(-1), columns)
    support = np.zeros((offsets.size, size), dtype=bool)
    support[index] = True
    return _adopting(offsets, _sum_entries(support.shape, index, values), support)


def from_diagonals(offsets: Any, values: Any, support: np.ndarray | None, size: int) -> Diagonals:
    """Build the layout from traced diagonals in any order of offsets, with zero wherever a position is no entry.

    A position that ``support`` marks outside the matrix of ``size`` rows is no entry.
    """
    offsets = np.asarray(offsets, dtype=np.int64)
    order = np.argsort(offsets)
    entries = inside(offsets[order], size)
    if support is not None:
        entries &= np.asarray(support, dtype=bool)[order]
    values = jnp.asarray(values, dtype=complex)
    values = jnp.where(entries, values if np.array_equal(order, np.arange(order.size)) else values[order], 0.0)
    return _adopting(offsets[order], values, None if support is None else entries)


def from_dense(matrix: Any) -> Diagonals:
    """Build the layout of a traced dense matrix, which has no structure: every diagonal, and every position."""
    size = int(matrix.shape[-1])
    offsets = np.arange(1 - size, size)
    rows = np.arange(size) - offsets[:, None]
    # A row outside the matrix reads the fill value.
    rows = np.where((rows >= 0) & (rows < size), rows, size)
    return _adopting(offsets, matrix.at[rows, np.arange(size)].get(mode="fill", fill_value=0))


def to_dense(matrix: Diagonals) -> Any:
    """Return the dense matrix."""
    size = matrix.shape[0]
    columns = np.broadcast_to(np.arange(size), (len(matrix.offsets), size))
    rows = columns - np.asarray(matrix.offsets, dtype=np.int64).reshape(-1, 1)
    # A position outside the matrix gets a row past the last one, which the scatter drops with its derivative.
    rows = np.where((rows >= 0) & (rows < size), rows, size)
    return jnp.zeros((size, size), dtype=jnp.complex128).at[rows, columns].add(entry_values(matrix), mode="drop")


def trace(matrix: Diagonals) -> Any:
    """Return the trace."""
    if 0 not in matrix.offsets:
        return 0j
    return jnp.sum(entry_values(matrix)[matrix.offsets.index(0)])


def scaled(matrix: Diagonals, factor: Any, *, divide: bool = False) -> Diagonals:
    """Return the matrix times a scalar, or divided by it."""
    values = entry_values(matrix)
    return _adopting(matrix.offsets, values / factor if divide else values * factor, matrix.support)


def dagger(matrix: Diagonals) -> Diagonals:
    """Return the Hermitian conjugate."""
    size, count = matrix.shape[0], len(matrix.offsets)
    offsets = [-offset for offset in reversed(matrix.offsets)]
    source = np.arange(count - 1, -1, -1)[:, None]
    columns = np.arange(size) - np.asarray(offsets, dtype=np.int64).reshape(-1, 1)
    inside = (columns >= 0) & (columns < size)
    picked = _picked(entry_values(matrix), source, columns, inside)
    values = np.conj(picked) if isinstance(picked, np.ndarray) else jnp.conj(picked)
    if matrix.support is None:
        return _adopting(offsets, values)
    return _adopting(offsets, values, inside & matrix.support[source, np.clip(columns, 0, size - 1)])


def combination(terms: Sequence[tuple[Any, Diagonals]]) -> Diagonals:
    """Return the sum of scalar multiples of matrices of one size, on the union of their offsets.

    A coefficient of exactly 1 adds its matrix unscaled.
    """
    offsets = sorted({offset for _, matrix in terms for offset in matrix.offsets})
    row = {offset: index for index, offset in enumerate(offsets)}
    rows = np.asarray([row[offset] for _, matrix in terms for offset in matrix.offsets], dtype=np.intp)
    # A position outside the support of one matrix can be an entry of another, so each matrix adds its entries only.
    parts = [entry_values(matrix) if _is_one(coefficient) else coefficient * entry_values(matrix)
             for coefficient, matrix in terms]
    values = sum_rows(rows, parts[0] if len(parts) == 1 else jnp.concatenate(parts), len(offsets))
    if all(matrix.support is None for _, matrix in terms):
        return _adopting(offsets, values)
    support = _merged_support(rows, np.concatenate([_support(matrix) for _, matrix in terms]), len(offsets))
    return _adopting(offsets, values, support)


def _is_one(coefficient: Any) -> bool:
    return isinstance(coefficient, (int, float, complex)) and not isinstance(coefficient, bool) and coefficient == 1


def kron(left: Diagonals, right: Diagonals) -> Diagonals:
    """Return the Kronecker product. Diagonals of one offset add, and their supports are disjoint.

    The support is the product of the two supports. It is computed also when
    both operands hold every position inside their matrices, since the product
    of two such diagonals leaves positions inside the product matrix empty.
    """
    size = right.shape[0]
    candidates = (np.asarray(left.offsets, dtype=np.int64)[:, None] * size
                  + np.asarray(right.offsets, dtype=np.int64)).reshape(-1)
    offsets, rows = np.unique(candidates, return_inverse=True)
    rows = rows.reshape(-1)
    # A stored position of a factor that is no entry lands inside the product matrix, on a diagonal that
    # another pair of offsets fills, so it must add nothing there, also as a derivative.
    values = sum_rows(rows, jnp.kron(entry_values(left), entry_values(right)), offsets.size)
    return _adopting(offsets, values, _merged_support(rows, np.kron(_support(left), _support(right)), offsets.size))


def matmul(left: Diagonals, right: Diagonals) -> Diagonals:
    """Return the matrix product.

    Column ``j`` of the diagonal ``a + b`` of the product gathers
    ``left[a][j - b] * right[b][j]`` for every pair of offsets, and a position
    outside the matrix gives zero.
    """
    size = left.shape[0]
    pairs = [(row, column, a + b) for row, a in enumerate(left.offsets)
             for column, b in enumerate(right.offsets) if abs(a + b) < size]
    if not pairs:
        return _adopting((), jnp.zeros((0, size), dtype=jnp.complex128), np.zeros((0, size), dtype=bool))
    left_rows, right_rows, candidates = (np.asarray(part) for part in zip(*pairs))
    offsets, rows = np.unique(candidates, return_inverse=True)
    rows = rows.reshape(-1)
    shifted = np.arange(size) - np.asarray(right.offsets, dtype=np.int64)[right_rows][:, None]
    inside = (shifted >= 0) & (shifted < size)
    shifted = np.clip(shifted, 0, size - 1)
    # A product is an entry where both factors have one. The support is computed also when both operands
    # hold every position inside the matrix, since a product of two such diagonals can leave positions empty.
    entries = inside & _support(left)[left_rows[:, None], shifted] & _support(right)[right_rows]
    # Each factor is masked before the product: a value that is no entry, such as a NaN, must not reach a derivative.
    products = jnp.where(
        entries, entry_values(left)[left_rows[:, None], shifted] * entry_values(right)[right_rows], 0.0)
    values = jnp.zeros((offsets.size, size), dtype=jnp.complex128).at[rows].add(products)
    return _adopting(offsets, values, _merged_support(rows, entries, offsets.size))


def embedded(matrix: Diagonals, subsystems: Sequence[int], dims: Sequence[int]) -> Diagonals:
    """Return an operator on ``subsystems``, in their tensor order, as an operator on the space of ``dims``.

    The operator acts as the identity on every other subsystem. An entry
    changes the level of each subsystem that it acts on, and its offset in the
    full space is the sum of those changes times the strides of the
    subsystems. So one local offset can map to several offsets: on the first
    and the last subsystem of ``(2, 3, 2)``, the local offset +1 holds the
    changes (0, +1) and (+1, -1), which are the offsets +1 and +5.
    """
    dims = tuple(int(dim) for dim in dims)
    subsystems = tuple(subsystems)
    size, local_dims = prod(dims), tuple(dims[index] for index in subsystems)
    strides = np.asarray([prod(dims[index + 1:]) for index in subsystems], dtype=np.int64)
    local_offsets = np.asarray(matrix.offsets, dtype=np.int64)
    if not local_offsets.size:
        return _adopting((), jnp.zeros((0, size), dtype=jnp.complex128), np.zeros((0, size), dtype=bool))
    if not subsystems:
        # A 1 x 1 operator on no subsystem is its scalar times the identity.
        values = jnp.broadcast_to(entry_values(matrix), (1, size))
        # The main diagonal of the full space holds every position or none.
        return _adopting((0,), values, None if _support(matrix).all() else np.zeros((1, size), dtype=bool))
    # The offsets of the full space, from the level changes of every entry of the local support.
    diagonal, local_column = np.nonzero(_support(matrix))
    local_row = local_column - local_offsets[diagonal]
    changes = (np.stack(np.unravel_index(local_column, local_dims))
               - np.stack(np.unravel_index(local_row, local_dims)))
    offsets = np.unique(strides @ changes)
    # Each position of the full space reads the local entry between the levels of its row and its column.
    columns = np.arange(size)
    rows = columns - offsets[:, None]
    inside = (rows >= 0) & (rows < size)
    column_levels = np.unravel_index(columns, dims)
    row_levels = np.unravel_index(np.clip(rows, 0, size - 1), dims)
    for index in range(len(dims)):
        if index not in subsystems:
            inside &= row_levels[index] == column_levels[index]
    local_column = np.ravel_multi_index([column_levels[index] for index in subsystems], local_dims)
    local_row = np.ravel_multi_index([row_levels[index] for index in subsystems], local_dims)
    source = np.searchsorted(local_offsets, local_column - local_row)
    source = np.minimum(source, local_offsets.size - 1)
    inside &= local_offsets[source] == local_column - local_row
    local_column = np.broadcast_to(local_column, inside.shape)
    support = inside & _support(matrix)[source, local_column]
    return _adopting(offsets, _picked(matrix.values, source, local_column, support), support)


def apply(matrix: Diagonals, columns: Any) -> Any:
    """Return the product of the matrix and a dense array of column vectors, without the dense matrix."""
    size = matrix.shape[0]
    source = np.arange(size) + np.asarray(matrix.offsets, dtype=np.int64).reshape(-1, 1)
    valid = (source >= 0) & (source < size)
    weights = _picked(entry_values(matrix), np.arange(len(matrix.offsets))[:, None], source, valid)
    picked = jnp.asarray(columns).at[np.where(valid, source, size)].get(mode="fill", fill_value=0)
    return jnp.einsum("rn,rnm->nm", weights, picked)
