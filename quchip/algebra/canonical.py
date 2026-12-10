"""The solver-neutral operator matrix that crosses every algebra boundary."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal, TypeAlias

import numpy as np

from quchip.utils.jax_utils import array_namespace, contains_tracer, is_jax_namespace
from quchip.utils.values import capture_solve_input

CanonicalLayout: TypeAlias = Literal["dense", "csr", "dia"]


@dataclass(frozen=True)
class CanonicalOperator:
    """Backend-free operator with explicit dense/CSR/DIA values and subsystem metadata.

    For ``dense``, ``values`` is the full 2D matrix. For ``csr``, it is the 1D
    nonzero value array paired with ``indices``/``indptr``. For ``dia``, it is
    a 2D ``(n_diags, n_cols)`` array paired with ``offsets``. ``dims`` must
    multiply to ``shape[0]`` and ``subsystem_labels`` names each subsystem.

    Attributes
    ----------
    layout : {"dense", "csr", "dia"}
        Storage layout of ``values``.
    values : array_like
        Matrix or sparse-layout values.
    shape : tuple of int
        Square operator shape.
    dims : tuple of int
        Subsystem dimensions.
    basis : str
        Basis convention for ``values``.
    subsystem_labels : tuple of str
        Labels matching ``dims``.
    indices, indptr, offsets : array_like or None
        Sparse CSR/DIA metadata.
    tag : str or None
        Optional diagnostic label.
    """

    layout: CanonicalLayout
    values: Any
    shape: tuple[int, int]
    dims: tuple[int, ...]
    basis: str
    subsystem_labels: tuple[str, ...]
    indices: Any | None = None
    indptr: Any | None = None
    offsets: Any | None = None
    tag: str | None = None

    def __post_init__(self) -> None:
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
        for name in ("values", "indices", "indptr", "offsets"):
            object.__setattr__(self, name, capture_solve_input(getattr(self, name)))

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

    @classmethod
    def from_dense(
        cls,
        values: Any,
        *,
        dims: tuple[int, ...],
        basis: str,
        subsystem_labels: tuple[str, ...],
        tag: str | None = None,
    ) -> "CanonicalOperator":
        """Build a dense canonical operator.

        Parameters
        ----------
        values : array_like
            Square dense matrix.
        dims : tuple of int
            Subsystem dimensions.
        basis : str
            Basis convention for ``values``.
        subsystem_labels : tuple of str
            Labels matching ``dims``.
        tag : str or None, optional
            Diagnostic label.
        """
        shape = tuple(values.shape)
        return cls(
            layout="dense",
            values=values,
            shape=(shape[0], shape[1]),
            dims=dims,
            basis=basis,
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
        basis: str,
        subsystem_labels: tuple[str, ...],
        tag: str | None = None,
    ) -> "CanonicalOperator":
        """Build a CSR canonical operator.

        Parameters
        ----------
        values, indices, indptr : array_like
            CSR arrays.
        shape : tuple of int
            Square matrix shape.
        dims : tuple of int
            Subsystem dimensions.
        basis : str
            Basis convention for ``values``.
        subsystem_labels : tuple of str
            Labels matching ``dims``.
        tag : str or None, optional
            Diagnostic label.
        """
        return cls(
            layout="csr",
            values=values,
            indices=indices,
            indptr=indptr,
            shape=shape,
            dims=dims,
            basis=basis,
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
        basis: str,
        subsystem_labels: tuple[str, ...],
        tag: str | None = None,
    ) -> "CanonicalOperator":
        """Build a DIA canonical operator.

        Parameters
        ----------
        values, offsets : array_like
            Stored diagonals and integer offsets.
        shape : tuple of int
            Square matrix shape.
        dims : tuple of int
            Subsystem dimensions.
        basis : str
            Basis convention for ``values``.
        subsystem_labels : tuple of str
            Labels matching ``dims``.
        tag : str or None, optional
            Diagnostic label.
        """
        return cls(
            layout="dia",
            values=values,
            offsets=offsets,
            shape=shape,
            dims=dims,
            basis=basis,
            subsystem_labels=subsystem_labels,
            tag=tag,
        )

    def with_metadata(
        self,
        *,
        dims: tuple[int, ...] | None = None,
        basis: str | None = None,
        subsystem_labels: tuple[str, ...] | None = None,
        tag: str | None = None,
    ) -> "CanonicalOperator":
        """Return a metadata-adjusted copy with unchanged values.

        Parameters
        ----------
        dims : tuple of int or None, optional
            Replacement subsystem dimensions.
        basis : str or None, optional
            Replacement basis convention.
        subsystem_labels : tuple of str or None, optional
            Replacement subsystem labels.
        tag : str or None, optional
            Replacement diagnostic label.
        """
        return replace(
            self,
            dims=self.dims if dims is None else dims,
            basis=self.basis if basis is None else basis,
            subsystem_labels=self.subsystem_labels if subsystem_labels is None else subsystem_labels,
            tag=self.tag if tag is None else tag,
        )

    def scaled(self, factor: Any, *, tag: str | None = None) -> "CanonicalOperator":
        """Return a scalar multiple without changing the operator layout.

        Parameters
        ----------
        factor : scalar
            Multiplier applied to ``values``.
        tag : str or None, optional
            Replacement diagnostic label.
        """
        return replace(
            self,
            values=self.values * factor,
            tag=self.tag if tag is None else tag,
        )

    def _csr_rows(self, xp: Any) -> Any:
        """Expand row pointers while keeping the nonzero count static under JAX."""
        counts = xp.diff(xp.asarray(self.indptr, dtype=int))
        repeat_kwargs = {"total_repeat_length": self.values.shape[0]} if is_jax_namespace(xp) else {}
        return xp.repeat(xp.arange(self.shape[0], dtype=int), counts, **repeat_kwargs)

    def diagonal(self) -> Any:
        """Return the main diagonal from the stored values, without building a matrix."""
        xp = array_namespace(self.values)
        values = xp.asarray(self.values, dtype=complex)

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

        Vectorized and array-namespace-preserving (JAX-safe). Traced JAX
        values yield a JAX array through ``.at[].set`` / ``.add``. Concrete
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
                return dense.at[rows, indices].set(values)
            dense[rows, indices] = values
            return dense

        offsets = xp.asarray(self.offsets, dtype=int)
        values = xp.asarray(self.values, dtype=complex)
        n_rows, n_cols = self.shape
        col_grid = xp.broadcast_to(xp.arange(n_cols, dtype=int), values.shape)
        row_grid = col_grid - offsets[:, None]
        valid = (row_grid >= 0) & (row_grid < n_rows)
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
        if contains_tracer((self.values, self.indices, self.indptr, self.offsets)):
            return self._structural_fingerprint()
        base: tuple[Any, ...] = (
            self.layout, tuple(self.shape), tuple(self.dims),
            str(self.basis), tuple(self.subsystem_labels),
        )
        try:
            values_arr = np.ascontiguousarray(np.asarray(self.values))
        except Exception:
            return self._structural_fingerprint()
        base = base + ((values_arr.shape, values_arr.dtype.str, values_arr.tobytes()),)
        if self.layout == "csr":
            idx = np.ascontiguousarray(np.asarray(self.indices, dtype=np.int64))
            indptr = np.ascontiguousarray(np.asarray(self.indptr, dtype=np.int64))
            return base + (idx.tobytes(), indptr.tobytes())
        if self.layout == "dia":
            offsets = np.ascontiguousarray(np.asarray(self.offsets, dtype=np.int64))
            return base + (offsets.tobytes(),)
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
            self.layout, tuple(self.shape), tuple(self.dims),
            str(self.basis), tuple(self.subsystem_labels), "traced",
            _shape_dtype(self.values), _shape_dtype(self.indices),
            _shape_dtype(self.indptr), _shape_dtype(self.offsets),
        )
