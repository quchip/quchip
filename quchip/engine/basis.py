"""Local energy-basis resolution and explicit transformation records."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial, reduce
from typing import Any, Literal, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from quchip.utils.jax_utils import contains_tracer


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


def _gap_limit(values: Any) -> Any:
    return values.shape[0] * jnp.finfo(values.dtype).eps * (values[-1] - values[0])


def _retained(values: Any, vectors: Any, levels: int) -> tuple[Any, Any, Any]:
    """Keep the lowest eigenpairs and the strictly upper entries of the projected Hamiltonian."""
    upper = jnp.zeros(levels * (levels - 1) // 2, dtype=vectors.dtype)
    return values[:levels], vectors[:, :levels], (upper, _gap_limit(values))


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def _differentiable_eigenpairs(matrix: Any, levels: int) -> tuple[Any, Any, Any]:
    values, vectors = jnp.linalg.eigh(matrix)
    return _retained(values, vectors, levels)


@_differentiable_eigenpairs.defjvp
def _eigenpairs_jvp(
    levels: int, primals: tuple[Any], tangents: tuple[Any]
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Return first-order tangents for the retained Hermitian eigenpairs.

    The rule Hermitianizes ``dH`` and evaluates
    ``dλ_i = <v_i|dH|v_i>`` and
    ``dv_i = Σ_{j≠i} v_j <v_j|dH|v_i> / (λ_i − λ_j)`` over the full
    eigensystem. Gaps at or below ``N eps (λ_max − λ_min)`` contribute zero.
    Here, ``N`` is the dimension and ``eps`` is the eigenvalue dtype precision.
    The tolerance is independent of the energy origin. The nested
    ``where`` also keeps the reciprocal off the masked branch. The diagonal
    connection is zero, fixing the parallel-transport gauge
    ``v_i† dv_i = 0``, and eigenvalue tangents are real.

    For B = V† H V, dB_ij = (V† dH V)_ij + (λ_i − λ_j) (V† dV)_ij.
    The connection cancels the off-diagonal perturbation for a resolved
    gap. At an unresolved gap the connection vanishes, so the perturbation
    survives even though B itself is exactly diagonal.

    The rule is linear in ``dH``, so JAX obtains reverse mode by transposition,
    and ``grad``, ``jacfwd``, and ``hessian`` work through traced device parameters.
    An exact degeneracy uses a zero eigenvector connection instead of a NaN.
    Second derivatives at a degeneracy remain undefined because the outer
    derivative passes through the rule's unmasked ``eigh``.
    """
    (matrix,) = primals
    (dmatrix,) = tangents
    values, vectors = jnp.linalg.eigh(matrix)
    retained = _retained(values, vectors, levels)
    overlaps, dvectors, resolved = _masked_connection(values, vectors, dmatrix, retained[0], retained[1])
    dvalues = jnp.real(jnp.diagonal(overlaps))
    rows, cols = np.triu_indices(levels, 1)
    dupper = jnp.where(resolved[rows, cols], 0, overlaps[rows, cols])
    return retained, (dvalues, dvectors, (dupper, jnp.zeros_like(retained[2][1])))


def _masked_connection(values: Any, vectors: Any, dmatrix: Any, energies: Any, columns: Any) -> tuple[Any, Any, Any]:
    """Return ``<v_j|dH|columns>``, the first-order change of ``columns`` and the resolved gaps.

    ``(values, vectors)`` is the full eigensystem. Each column in ``columns``
    is its eigenvector at the corresponding entry in ``energies``.
    """
    hermitian = 0.5 * (dmatrix + dmatrix.conj().T)
    overlaps = vectors.conj().T @ hermitian @ columns
    gaps = energies[None, :] - values[:, None]
    resolved = jnp.abs(gaps) > _gap_limit(values)
    inverse_gaps = jnp.where(resolved, 1.0 / jnp.where(resolved, gaps, 1.0), 0.0)
    return overlaps, vectors @ (inverse_gaps * overlaps), resolved


@jax.custom_jvp
def differentiable_eigenvector(matrix: Any, energy: Any, values: Any, vectors: Any, vector: Any) -> Any:
    """Return ``vector``, the eigenvector of ``matrix`` at ``energy`` in ``(values, vectors)``.

    The derivative depends on ``dH`` alone, and unrelated eigenvalue ties leave it finite.
    """
    del matrix, energy, values, vectors
    return vector


@differentiable_eigenvector.defjvp
def _eigenvector_jvp(primals: tuple[Any, ...], tangents: tuple[Any, ...]) -> tuple[Any, Any]:
    _, energy, values, vectors, vector = primals
    _, dvectors, _ = _masked_connection(values, vectors, tangents[0], jnp.reshape(energy, (1,)), vector[:, None])
    return vector, dvectors[:, 0]


def lowest_eigenpairs(matrix: Any, levels: int) -> tuple[Any, Any]:
    """Return the lowest ``levels`` eigenpairs without staging a constant matrix."""
    values, vectors, _ = _lowest_eigensystem(matrix, levels)
    return values, vectors


def _lowest_eigensystem(matrix: Any, levels: int) -> tuple[Any, Any, Any]:
    """Apply the same column phases to the energy vectors and the retained operator."""
    if contains_tracer(matrix):
        values, vectors, upper = _differentiable_eigenpairs(matrix, levels)
        xp: Any = jnp
    else:
        values, vectors = np.linalg.eigh(np.asarray(matrix))
        values, vectors = values[:levels], vectors[:, :levels]
        upper = None
        xp = np
    # Fix each phase by its largest authored-basis component (first on ties).
    # The pivot is locally constant; derivatives include the phase adjustment.
    pivots = vectors[xp.argmax(xp.abs(vectors), axis=0), xp.arange(levels)]
    phases = xp.conj(pivots) / xp.abs(pivots)
    if upper is not None:
        rows, cols = np.triu_indices(levels, 1)
        upper = (phases[rows].conj() * upper[0] * phases[cols], upper[1])
    return values, vectors * phases, upper


@dataclass(frozen=True)
class BasisRecord:
    """One device's fixed transformation from its own basis to the solver basis.

    ``kind`` is ``"native"`` or ``"eigen"``, the selected solver-basis policy.
    ``vectors`` holds the solver basis vectors and ``energy_vectors`` the isolated
    energy eigenvectors, both as columns in the device's own basis. ``energies``
    are the retained isolated eigenenergies in GHz, and ``authored_hamiltonian`` is
    the captured Hamiltonian in the device's own basis, in GHz, when retained.
    ``native_dim`` is the dimension of the device's own basis and ``resolved_dim``
    the retained local dimension.
    """

    kind: Literal["native", "eigen"]
    vectors: Any
    energies: Any
    energy_vectors: Any
    native_dim: int
    resolved_dim: int
    authored_hamiltonian: Any = field(default=None, repr=False, compare=False)

    def energy_state(self, level: int) -> Any:
        """Return one captured isolated energy ket in the solver basis.

        ``level`` is zero-based.
        """
        if self.kind == "eigen":
            return np.eye(self.resolved_dim, dtype=complex)[:, level]
        return self.energy_vectors[:, level]

    def energy_to_solver(self) -> Any | None:
        """Return the energy-to-solver map, or None when the bases coincide."""
        if self.kind == "eigen":
            return None
        if not contains_tracer(self.energy_vectors) and np.array_equal(
            self.energy_vectors, np.eye(self.resolved_dim)
        ):
            return None
        return self.energy_vectors

    @property
    def projector(self) -> Any:
        """Projector onto the retained subspace of the device's own basis."""
        return self.vectors @ self.vectors.conj().T

    def transform_operator(self, operator: Any) -> Any:
        """Transform an operator from the device's own basis to the solver basis with the recorded map.

        ``operator`` has shape ``(native_dim, native_dim)``.
        """
        if getattr(operator, "shape", None) != (self.native_dim, self.native_dim):
            raise ValueError(
                f"Operator must have native shape {(self.native_dim, self.native_dim)}, "
                f"got {getattr(operator, 'shape', None)}."
            )
        return self.vectors.conj().T @ operator @ self.vectors

    def level_operator(self) -> Any:
        """Return the energy-level index operator in the resolved solver basis."""
        if self.kind == "eigen":
            return jnp.asarray(np.diag(np.arange(self.resolved_dim, dtype=complex)))
        return self.authored_level_operator()

    def authored_level_operator(self) -> Any:
        """Energy-level index in the device's own basis, on the retained subspace."""
        vectors = self.energy_vectors if contains_tracer(self.energy_vectors) else np.asarray(self.energy_vectors)
        indices = np.arange(vectors.shape[1], dtype=complex)
        return jnp.asarray((vectors * indices) @ vectors.conj().T)


def _diagonal_eigenpairs(hamiltonian: Any, levels: int, label: str | None = None) -> tuple[Any, Any, None]:
    """Return the lowest ``levels`` eigenpairs of a Hamiltonian that is diagonal by construction.

    The coordinate axes are the eigenvectors. Plain evaluation sorts the
    energies, and equal energies keep the order that the device defines.
    Traced energies keep that order, so the energy vectors stay concrete.
    Execution checks that the first ``levels`` levels in that order are the
    lowest, in energy order, and raises an error otherwise.
    """
    axes = np.eye(hamiltonian.shape[0], dtype=complex)
    if not contains_tracer(hamiltonian):
        values = np.real(np.diagonal(np.asarray(hamiltonian)))
        order = np.argsort(values, kind="stable")[:levels]
        return values[order], axes[:, order], None
    energies = jnp.real(jnp.diagonal(hamiltonian))
    kept = energies[:levels]
    reordered = jnp.any(jnp.diff(kept) < 0)
    if levels < len(axes):
        reordered = reordered | (jnp.max(kept) > jnp.min(energies[levels:]))
    jax.debug.callback(partial(_reject_reordered_levels, label), reordered)
    # If the check is skipped, results that read these energies become NaN.
    return jnp.where(reordered, jnp.nan, kept), axes[:, :levels], None


def _reject_reordered_levels(label: str | None, reordered: Any) -> None:
    if np.any(reordered):
        owner = "a diagonal local Hamiltonian" if label is None else f"device {label!r}"
        raise ValueError(
            f"Traced values put the energy levels of {owner} out of index order. "
            "Under JAX tracing, quchip keeps that order, while plain evaluation sorts the levels by energy. "
            "Keep the retained levels lowest and in energy order, for example with fewer levels or with an "
            "eigenbasis truncation below a turnover. Alternatively, evaluate without JAX transformations."
        )


def resolve_local_basis(
    hamiltonian: Any,
    *,
    basis: Literal["native", "eigen"] = "native",
    levels: int | None = None,
    authored_hamiltonian: Any = None,
) -> BasisRecord:
    """Resolve one fixed local solver basis from a static Hamiltonian as defined.

    ``authored_hamiltonian`` is ``hamiltonian`` in the form that the device defines. The
    record keeps it, and its algebra can prove a diagonal matrix.
    """
    record, _ = _resolve_local_eigensystem(
        hamiltonian, basis=basis, levels=levels, authored_hamiltonian=authored_hamiltonian)
    return record


def _resolve_local_eigensystem(
    hamiltonian: Any, *, basis: Literal["native", "eigen"], levels: int | None, authored_hamiltonian: Any,
) -> tuple[BasisRecord, Any]:
    """Resolve the basis and any upper entries needed to differentiate its local Hamiltonian."""
    from quchip.declarative.expr import PhysicsExpr, authored_entry_support
    from quchip.utils.values import copy_value

    shape = getattr(hamiltonian, "shape", None)
    if shape is None or len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError(f"Local Hamiltonian must be square, got shape {shape}.")
    native_dim = shape[0]
    support = authored_entry_support(authored_hamiltonian)
    diagonal = (support is not None and support.shape == (native_dim, native_dim)
                and not np.any(support & ~np.eye(native_dim, dtype=bool)))
    labels = authored_hamiltonian.labels if isinstance(authored_hamiltonian, PhysicsExpr) else ()
    label = labels[0] if len(labels) == 1 else None
    eigenpairs = partial(_diagonal_eigenpairs, label=label) if diagonal else _lowest_eigensystem
    authored = (authored_hamiltonian if isinstance(authored_hamiltonian, PhysicsExpr)
                else copy_value(authored_hamiltonian, readonly=True))
    if basis == "native":
        if levels is not None:
            raise ValueError("levels is only valid when basis='eigen'.")
        energies, energy_vectors, upper = copy_value(eigenpairs(hamiltonian, native_dim), readonly=True)
        return BasisRecord(
            kind="native",
            vectors=copy_value(np.eye(native_dim, dtype=hamiltonian.dtype), readonly=True),
            energies=energies,
            energy_vectors=energy_vectors,
            native_dim=native_dim,
            resolved_dim=native_dim,
            authored_hamiltonian=authored,
        ), upper
    if basis != "eigen":
        raise ValueError(f"basis must be 'native' or 'eigen', got {basis!r}.")
    if levels is None:
        raise ValueError("levels is required when basis='eigen'.")
    if levels < 1 or levels > native_dim:
        raise ValueError(f"levels must be between 1 and {native_dim}, got {levels}.")
    energies, vectors, upper = copy_value(eigenpairs(hamiltonian, levels), readonly=True)
    return BasisRecord(
        kind="eigen",
        vectors=vectors,
        energies=energies,
        energy_vectors=vectors,
        native_dim=native_dim,
        resolved_dim=levels,
        authored_hamiltonian=authored,
    ), upper


def resolve_device_basis(
    device: Any,
    *,
    basis: Literal["native", "eigen"],
    levels: int | None = None,
) -> BasisRecord:
    """Resolve a device from the exact static Hamiltonian that it defines.

    Concrete device values give a concrete record, also inside a JAX trace.
    """
    from quchip.declarative.expr import materialize_array

    with jax.ensure_compile_time_eval():
        authored = device.unresolved_hamiltonian()
        matrix = materialize_array(authored)
        return resolve_local_basis(matrix, basis=basis, levels=levels, authored_hamiltonian=authored)
