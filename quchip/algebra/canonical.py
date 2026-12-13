"""The solver-neutral operator matrix that crosses every algebra boundary."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any, Literal, TypeAlias

import numpy as np
from scipy import sparse

from quchip.algebra import diagonals
from quchip.utils.jax_utils import array_namespace, concrete_array_module, contains_tracer, is_jax_namespace
from quchip.utils.values import capture_solve_input

CanonicalLayout: TypeAlias = Literal["dense", "csr", "dia"]


@dataclass(frozen=True)
class CanonicalOperator:
    """Backend-free operator with explicit dense/CSR/DIA values and subsystem metadata.

    For ``dense``, ``values`` is the full 2D matrix. For ``csr``, it is the 1D
    nonzero value array paired with ``indices``/``indptr``. For ``dia``, it is
    a 2D ``(n_diags, n_cols)`` array paired with ``offsets``. ``dims`` must
    multiply to ``shape[0]`` and ``subsystem_labels`` names each subsystem.

    ``support`` belongs to ``dia``. It is a concrete boolean
    array of the shape of ``values`` that marks the stored positions which are
    entries of the operator. None marks every position inside the matrix.
    A masked position contributes neither a value nor a derivative.
    Repeated coordinates add, including those on repeated DIA offsets.
    """

    layout: CanonicalLayout
    values: Any
    shape: tuple[int, int]
    dims: tuple[int, ...]
    subsystem_labels: tuple[str, ...]
    indices: Any | None = None
    indptr: Any | None = None
    offsets: Any | None = None
    tag: str | None = None
    support: Any | None = None

    def __post_init__(self) -> None:
        self._validate()
        if self.layout == "dia":
            self._capture_diagonals()
        for name in ("values", "indices", "indptr", "offsets"):
            object.__setattr__(self, name, capture_solve_input(getattr(self, name)))

    def _capture_diagonals(self) -> None:
        """Own the support and combine repeated static offsets once, before the solver sees them."""
        if self.support is not None:
            if contains_tracer(self.support):
                raise ValueError("The support of a DIA operator must be a concrete boolean array.")
            mask = np.array(self.support, dtype=bool)
            mask.flags.writeable = False
            object.__setattr__(self, "support", mask)
        # A traced offset goes through the dense scatter. Kernel diagonals have unique static offsets.
        if self.values.shape[0] < 2 or contains_tracer(self.offsets):
            return
        offsets = np.asarray(self.offsets, dtype=int)
        if len(set(offsets.tolist())) == offsets.size:
            return
        unique, rows = np.unique(offsets, return_inverse=True)
        shape = (len(unique), self.shape[1])
        entries = array_namespace(self.values).asarray(self._entry_values())
        values = diagonals._sum_entries(shape, (rows,), entries)
        if self.support is not None:
            mask = diagonals._merged_support(rows, self.support, len(unique))
            mask.flags.writeable = False
            object.__setattr__(self, "support", mask)
        object.__setattr__(self, "offsets", unique)
        object.__setattr__(self, "values", values)

    def _entry_values(self) -> Any:
        """Read values through the support. Each layout handles its own padding."""
        if self.support is None:
            return self.values
        return concrete_array_module(self.values).where(self.support, self.values, 0)

    @classmethod
    def _from_kernel_diagonals(
        cls, matrix: diagonals.Diagonals, dims: tuple[int, ...], labels: tuple[str, ...],
    ) -> "CanonicalOperator":
        """Share the support that a kernel layout owns. A public array can still have a writable alias."""
        offsets = np.asarray(matrix.offsets, dtype=int)
        operator = cls.from_dia(diagonals.entry_values(matrix), offsets, shape=matrix.shape, dims=dims,
                                subsystem_labels=labels)
        mask = matrix.support
        if mask is None:
            return operator
        if mask.shape != operator.values.shape:
            # A hand-built layout can repeat offsets. Its masked values have already been summed.
            rows = np.searchsorted(np.asarray(operator.offsets), offsets)
            mask = diagonals._merged_support(rows, mask, operator.values.shape[0])
            mask.flags.writeable = False
        return operator._sharing(support=mask)

    def _validate(self) -> None:
        if self.shape[0] != self.shape[1]:
            raise ValueError(f"CanonicalOperator data must be square, got shape {self.shape}")
        expected_dim = 1
        for d in self.dims:
            expected_dim *= d
        if expected_dim != self.shape[0]:
            raise ValueError(f"Product of dims {self.dims} = {expected_dim} does not match matrix size {self.shape[0]}")
        if len(self.subsystem_labels) != len(self.dims):
            raise ValueError(
                f"subsystem_labels length {len(self.subsystem_labels)} does not match dims length {len(self.dims)}"
            )
        self._validate_payload()
        if self.support is not None and (self.layout != "dia" or self.support.shape != self.values.shape):
            raise ValueError("support belongs to a dia CanonicalOperator and has the shape of its values")

    def _sharing(self, **changes: Any) -> "CanonicalOperator":
        """Return a validated copy with ``changes`` that shares every other buffer, which this operator owns."""
        shared = object.__new__(type(self))
        for item in fields(self):
            object.__setattr__(shared, item.name, changes.get(item.name, getattr(self, item.name)))
        shared._validate()
        return shared

    def _validate_payload(self) -> None:
        if self.layout == "dense":
            if self.values.ndim != 2:
                raise ValueError(f"dense CanonicalOperator values must be 2D, got {self.values.ndim}D")
            if tuple(self.values.shape) != self.shape:
                raise ValueError(f"shape {self.shape} does not match dense payload shape {self.values.shape}")
            if any(part is not None for part in (self.indices, self.indptr, self.offsets)):
                raise ValueError("dense CanonicalOperator must not provide sparse payload fields")
            return

        if self.layout == "csr":
            if self.values is None or self.indices is None or self.indptr is None:
                raise ValueError("csr CanonicalOperator requires values, indices, and indptr")
            if self.offsets is not None:
                raise ValueError("csr CanonicalOperator must not provide offsets")
            if self.values.ndim != 1 or self.indices.ndim != 1 or self.indptr.ndim != 1:
                raise ValueError("csr CanonicalOperator payload arrays must be 1D")
            if self.values.shape[0] != self.indices.shape[0]:
                raise ValueError("csr CanonicalOperator values and indices must have the same length")
            if self.indptr.shape[0] != self.shape[0] + 1:
                raise ValueError("csr CanonicalOperator indptr length must be n_rows + 1")
            return

        if self.layout == "dia":
            if self.values is None or self.offsets is None:
                raise ValueError("dia CanonicalOperator requires values and offsets")
            if self.indices is not None or self.indptr is not None:
                raise ValueError("dia CanonicalOperator must not provide CSR payload fields")
            if self.values.ndim != 2 or self.offsets.ndim != 1:
                raise ValueError("dia CanonicalOperator values must be 2D and offsets must be 1D")
            if self.values.shape[0] != self.offsets.shape[0]:
                raise ValueError("dia CanonicalOperator values rows must match offsets length")
            if self.values.shape[1] != self.shape[1]:
                raise ValueError("dia CanonicalOperator values columns must match matrix width")
            return

        raise ValueError(f"Unknown canonical layout {self.layout!r}")

    @property
    def is_sparse(self) -> bool:
        """True for the ``csr`` / ``dia`` layouts, False for ``dense``."""
        return self.layout in {"csr", "dia"}

    def to_backend(self, backend: str) -> Any:
        """Convert this term's operator without applying its coefficient or changing its units.

        Parameters
        ----------
        backend : {"qutip", "dynamiqs"}
            Target library. QuTiP requires concrete values. Use dynamiqs
            for traced values.

        Returns
        -------
        qutip.Qobj or dynamiqs.QArray
            Operator with the same subsystem dimensions. A Hamiltonian term
            of a resolved model keeps its angular units. For the summed
            Hamiltonian in GHz, use ``chip.hamiltonian().to_backend(backend)``.
        """
        from quchip.algebra.context import _export

        return _export(self, backend)

    @classmethod
    def from_dense(
        cls,
        values: Any,
        *,
        dims: tuple[int, ...],
        subsystem_labels: tuple[str, ...],
        tag: str | None = None,
    ) -> "CanonicalOperator":
        """Build a dense canonical operator."""
        shape = tuple(values.shape)
        return cls(
            layout="dense",
            values=values,
            shape=(shape[0], shape[1]),
            dims=dims,
            subsystem_labels=subsystem_labels,
            tag=tag,
        )

    @classmethod
    def from_csr(
        cls,
        values: Any,
        indices: Any,
        indptr: Any,
        *,
        shape: tuple[int, int],
        dims: tuple[int, ...],
        subsystem_labels: tuple[str, ...],
        tag: str | None = None,
    ) -> "CanonicalOperator":
        """Build a CSR canonical operator."""
        return cls(
            layout="csr",
            values=values,
            indices=indices,
            indptr=indptr,
            shape=shape,
            dims=dims,
            subsystem_labels=subsystem_labels,
            tag=tag,
        )

    @classmethod
    def from_dia(
        cls,
        values: Any,
        offsets: Any,
        *,
        shape: tuple[int, int],
        dims: tuple[int, ...],
        subsystem_labels: tuple[str, ...],
        tag: str | None = None,
        support: Any | None = None,
    ) -> "CanonicalOperator":
        """Build a DIA canonical operator."""
        return cls(
            layout="dia",
            values=values,
            offsets=offsets,
            shape=shape,
            dims=dims,
            subsystem_labels=subsystem_labels,
            tag=tag,
            support=support,
        )

    def with_metadata(
        self,
        *,
        dims: tuple[int, ...] | None = None,
        subsystem_labels: tuple[str, ...] | None = None,
        tag: str | None = None,
    ) -> "CanonicalOperator":
        """Return a metadata-adjusted copy that shares the values."""
        return self._sharing(
            dims=self.dims if dims is None else dims,
            subsystem_labels=self.subsystem_labels if subsystem_labels is None else subsystem_labels,
            tag=self.tag if tag is None else tag,
        )

    def scaled(self, factor: Any, *, tag: str | None = None) -> "CanonicalOperator":
        """Return a scalar multiple in the same layout, which shares the sparse structure."""
        values = self.values * factor
        if type(values) is np.ndarray and values.base is None:
            # The product is a new array that nothing else holds, so it needs no copy.
            values.flags.writeable = False
        else:
            values = capture_solve_input(values)
        return self._sharing(values=values, tag=self.tag if tag is None else tag)

    def _host_csr(self, *, matrix: bool = False) -> sparse.csr_array | sparse.csr_matrix:
        """Read concrete sparse data as SciPy CSR. The arrays can share this operator's read-only buffers."""
        values = np.asarray(self._entry_values(), dtype=complex)
        if self.layout == "csr":
            indices = np.asarray(self.indices, dtype=int)
            indptr = np.asarray(self.indptr, dtype=int)
            csr = sparse.csr_matrix if matrix else sparse.csr_array
            return csr((values, indices, indptr), shape=self.shape)
        offsets = np.asarray(self.offsets, dtype=int)
        dia = sparse.dia_matrix if matrix else sparse.dia_array
        return dia((values, offsets), shape=self.shape).tocsr()

    def _dia_positions(self, values: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return rows, columns and diagonal indices in storage order. Drop zeros only given concrete values."""
        offsets = np.asarray(self.offsets, dtype=int)
        if values is None:
            mask = diagonals.inside(offsets, self.shape[0])
            if self.support is not None:
                mask &= self.support
            diagonal, cols = np.nonzero(mask)
            return cols - offsets[diagonal], cols, diagonal

        # A concrete matrix can store many zeros. Check bounds only at its nonzero entries.
        diagonal, cols = np.nonzero(values)
        rows = cols - offsets[diagonal]
        keep = (rows >= 0) & (rows < self.shape[0])
        if self.support is not None:
            keep &= self.support[diagonal, cols]
        return rows[keep], cols[keep], diagonal[keep]

    def _csr_rows(self, xp: Any) -> Any:
        """Expand row pointers while keeping the nonzero count static under JAX."""
        counts = xp.diff(xp.asarray(self.indptr, dtype=int))
        repeat_kwargs = {"total_repeat_length": self.values.shape[0]} if is_jax_namespace(xp) else {}
        return xp.repeat(xp.arange(self.shape[0], dtype=int), counts, **repeat_kwargs)

    def _summed_csr_entries(self) -> tuple[np.ndarray, np.ndarray, Any]:
        """Sum each stored coordinate before applying a band or charge threshold."""
        rows = self._csr_rows(np)
        cols = np.asarray(self.indices, dtype=int)
        size = self.shape[0]
        keys = rows * size + cols
        values = self.values if contains_tracer(self.values) else np.asarray(self.values)
        if np.all(keys[1:] > keys[:-1]):
            return rows, cols, values
        unique, targets = np.unique(keys, return_inverse=True)
        sums = diagonals._sum_entries((len(unique),), (targets,), values)
        return unique // size, unique % size, sums

    def diagonal(self) -> Any:
        """Return the main diagonal from the stored values, without building a matrix."""
        xp = array_namespace(self.values)
        values = xp.asarray(self._entry_values(), dtype=complex)

        if self.layout == "dense":
            return xp.diagonal(values)

        if self.layout == "dia":
            offsets = xp.asarray(self.offsets, dtype=int)
            return xp.sum(
                xp.where(offsets[:, None] == 0, values, 0),
                axis=0,
            )

        indices = xp.asarray(self.indices, dtype=int)
        rows = self._csr_rows(xp)
        selected = xp.where(indices == rows, values, 0)
        diagonal = xp.zeros(self.shape[0], dtype=values.dtype)
        if is_jax_namespace(xp):
            return diagonal.at[rows].add(selected)
        xp.add.at(diagonal, rows, selected)
        return diagonal

    def to_dense(self) -> Any:
        """Return ``values`` as a dense ``shape``-sized matrix.

        Repeated CSR coordinates add. DIA padding outside the matrix
        contributes nothing. Traced JAX values yield a JAX array. Concrete
        NumPy values yield a NumPy array. Callers that need a guaranteed
        concrete NumPy matrix must wrap the result in
        ``np.asarray(..., dtype=complex)`` themselves.
        """
        payload = next(
            component for component in (self.values, self.indices, self.offsets) if component is not None
        )
        xp = array_namespace(payload)
        parts = (self.values, self.indices, self.indptr, self.offsets)
        if is_jax_namespace(xp) and not contains_tracer(parts):
            # A concrete JAX payload densifies on the host: each device scatter on a new shape compiles.
            host_parts: dict[str, Any] = {name: None if part is None else np.asarray(part)
                                          for name, part in zip(("values", "indices", "indptr", "offsets"), parts)}
            host = replace(self, **host_parts)
            return xp.asarray(host.to_dense())

        if self.layout == "dense":
            return xp.asarray(self.values, dtype=complex)

        if self.layout == "csr":
            values = xp.asarray(self.values, dtype=complex)
            indices = xp.asarray(self.indices, dtype=int)
            rows = self._csr_rows(xp)
            dense = xp.zeros(self.shape, dtype=values.dtype)
            if is_jax_namespace(xp):
                return dense.at[rows, indices].add(values)
            xp.add.at(dense, (rows, indices), values)
            return dense

        offsets = xp.asarray(self.offsets, dtype=int)
        values = xp.asarray(self.values, dtype=complex)
        n_rows, n_cols = self.shape
        col_grid = xp.broadcast_to(xp.arange(n_cols, dtype=int), values.shape)
        row_grid = col_grid - offsets[:, None]
        valid = (row_grid >= 0) & (row_grid < n_rows)
        if self.support is not None:
            valid = valid & self.support
        dense = xp.zeros(self.shape, dtype=values.dtype)
        if is_jax_namespace(xp):
            safe_rows = xp.where(valid, row_grid, 0)
            safe_vals = xp.where(valid, values, 0)
            return dense.at[safe_rows, col_grid].add(safe_vals)
        dense[row_grid[valid], col_grid[valid]] = values[valid]
        return dense

    def fingerprint(self) -> tuple:
        """Batching key: value-sensitive, with an automatic tracer-safe fallback.

        Two crosstalk-rebuilt operators carrying the same coefficients collapse
        to the same key so they batch into one solve slot. Under ``jax.jit``,
        ``values`` is a tracer, possibly hidden inside a backend qarray
        wrapper such as a sparse-DIA dynamiqs ``QArray``.
        :func:`contains_tracer` detects this case, and the key falls back to
        layout + shape/dtype structure only, so ``tobytes()`` is never called
        on a tracer. Two equivalent traced operators in different batch slots
        still produce identical keys.
        """
        mask = () if self.support is None else (self.support.tobytes(),)
        if contains_tracer((self.values, self.indices, self.indptr, self.offsets)):
            return self._structural_fingerprint() + mask
        base: tuple[Any, ...] = (self.layout, tuple(self.shape), tuple(self.dims), tuple(self.subsystem_labels))
        try:
            values_arr = np.ascontiguousarray(np.asarray(self.values))
        except Exception:
            return self._structural_fingerprint() + mask
        base = base + ((values_arr.shape, values_arr.dtype.str, values_arr.tobytes()),)
        if self.layout == "csr":
            idx = np.ascontiguousarray(np.asarray(self.indices, dtype=np.int64))
            indptr = np.ascontiguousarray(np.asarray(self.indptr, dtype=np.int64))
            return base + (idx.tobytes(), indptr.tobytes())
        if self.layout == "dia":
            offsets = np.ascontiguousarray(np.asarray(self.offsets, dtype=np.int64))
            return base + (offsets.tobytes(),) + mask
        return base

    def _structural_fingerprint(self) -> tuple:
        """Tracer-safe fallback key: layout + shape/dtype metadata, never the stored values."""

        def _shape_dtype(a: Any) -> Any:
            if a is None:
                return None
            shape = getattr(a, "shape", None)
            if shape is None:
                shape = tuple(np.shape(a))
            dtype = getattr(a, "dtype", None)
            return (tuple(shape), str(dtype) if dtype is not None else None)

        return (
            self.layout, tuple(self.shape), tuple(self.dims), tuple(self.subsystem_labels), "traced",
            _shape_dtype(self.values), _shape_dtype(self.indices),
            _shape_dtype(self.indptr), _shape_dtype(self.offsets),
        )
