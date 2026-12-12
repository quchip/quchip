"""Check the phases of local Lindblad operators in the retained energy coordinates."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from quchip.algebra.array import array_kernel
from quchip.declarative.excitation import authored_excitation_changes
from quchip.declarative.expr import PhysicsExpr, bound_values, materialize_expr
from quchip.devices.base import BaseDevice
from quchip.devices.energy_basis import EnergyBasisRelaxation
from quchip.devices.spaces import FockSpace
from quchip.engine.frames import IncompatibleFrameError
from quchip.utils.jax_utils import contains_tracer, raise_if
from quchip.utils.memory import dense_bytes, require_memory


def _ordered_fock(device: Any, basis: Any) -> bool:
    """Whether the native oscillator levels are already in retained energy order."""
    if type(device.local_space()) is not FockSpace or contains_tracer(basis.energy_vectors):
        return False
    vectors = np.asarray(basis.energy_vectors)
    return np.count_nonzero(vectors) == basis.resolved_dim and bool(np.all(vectors.diagonal() == 1))


def _restrict(matrix: np.ndarray, index: int, space: Any) -> tuple[np.ndarray, np.ndarray]:
    """Keep a local entry iff its row and column have a common retained spectator state."""
    if space is None:
        return matrix, np.arange(len(matrix))
    levels = space.levels[:, index]
    kept, columns = np.unique(levels, return_inverse=True)
    _, rows = np.unique(space.levels.sum(axis=1) - levels, return_inverse=True)
    present = np.zeros((rows.max() + 1, len(kept)), bool)
    present[rows, columns] = True
    return np.where(present.T @ present, matrix[np.ix_(kept, kept)], 0), kept


def _weights(matrix, levels):
    rows, cols = np.nonzero(matrix)
    return levels[cols] - levels[rows]


def lowering_bands(chip: Any, port: Any, resolution: Any) -> dict[int, float]:
    """Return the signed charges and strengths of a port using its device's lowering hook."""
    label, = port.resolve_targets(chip)
    device, basis = chip[label], resolution.bases[label]
    if type(device).lowering_operator is BaseDevice.lowering_operator and _ordered_fock(device, basis):
        return {1: 1.}
    kernel = array_kernel()
    with jax.ensure_compile_time_eval():
        operator = port._authored_operator(chip)
        matrix = kernel.to_array(materialize_expr(operator, kernel, local_bases=resolution.bases))
    vectors = basis.energy_vectors
    if contains_tracer((matrix, vectors)):
        raise IncompatibleFrameError(
            f"Port {port.label!r} has no proven frame phase with a traced lowering operator or basis. Use frame='lab'."
        )
    vectors = np.asarray(vectors)
    projected = vectors.conj().T @ np.asarray(matrix) @ vectors
    values, levels = _restrict(projected, chip.device_index(label), resolution.space)
    weights = _weights(values, levels)
    entries = np.abs(values[np.nonzero(values)])
    return {int(w): float(entries[weights == w].max()) for w in np.unique(weights)}


def _covariant(matrices, rates, levels, *, isotropic=False):
    """Check the weighted Gram matrix of the traceless entries, one row at a time.

    Write L = c I + B with tr(B) = 0. Its identity part contributes
    [c* B − c B†, ρ]/2. This shift must be diagonal, and the coefficients
    multiplying B ρ B† must vanish between different charges. Isotropic
    noise has zero shift and a scalar Gram matrix on traceless matrices,
    so this stronger proof works before any change of basis.
    """
    d = len(levels)
    if d == 1:
        return True
    if isotropic and len(matrices) < d**2 - 1:
        return False
    require_memory(dense_bytes(d, d, copies=5 * len(matrices)), task="Local collapse frame check",
                   remedy="Use frame='lab'.")
    values = np.stack(matrices, axis=-1)
    diagonal = np.arange(d)
    traces = values[diagonal, diagonal].sum(axis=0)
    # Multiplying the shift by d avoids dividing trace components.
    gauge = (values * (rates * traces.conj())).sum(axis=-1)
    shift = gauge - gauge.conj().T
    if not isotropic:
        shift[diagonal, diagonal] = 0
    if np.any(shift):
        return False
    # Diagonal differences span the traceless diagonal coordinates. In
    # this basis an isotropic Gram matrix has diagonal block s (I + 11ᵀ).
    values[diagonal, diagonal] -= values[0, 0].copy()
    i, j = np.nonzero(np.any(values, axis=-1))
    weights = levels[j] - levels[i]
    if len(np.unique(weights)) > len(matrices):
        return False
    if isotropic and len(i) != d**2 - 1:
        return False
    vectors = values[i, j]
    scale = (rates * np.abs(values[0, 1])**2).sum() if isotropic else 0.
    for index, row in enumerate(vectors):
        products = (vectors * (rates * row.conj())).sum(axis=-1)
        if isotropic:
            expected = np.where((weights == 0) & (weights[index] == 0), scale, 0.)
            expected[index] += scale
            if not np.array_equal(products, expected):
                return False
        elif np.any(products[weights != weights[index]]):
            return False
    return True


def _rate_factor(expression, rate):
    """Group equal traced factors, keeping independently variable rates separate."""
    if not contains_tracer(rate):
        return None, float(rate)
    if isinstance(expression, PhysicsExpr) and expression.kind == "mul":
        left, right = expression.args
        for scalar, factor in ((left, right), (right, left)):
            if scalar.kind == "literal" and not contains_tracer(scalar.args[0]) and factor.kind == "parameter":
                return id(bound_values(expression)[factor.args[0]]), float(scalar.args[0])
    return id(rate), 1.


def check_local_channels(chip, resolution, groups, *, fallback):
    """Check deterministic covariance and return any restriction on individual trajectories."""
    kernel = array_kernel()
    trajectory_error = None
    for index, contributions in groups.items():
        device = chip.devices[index]
        label = device.label
        basis = resolution.bases[label]
        moving = contains_tracer(basis.energy_vectors)
        by_rate = defaultdict(list)
        for contribution, rate, local in contributions:
            owner, operator = contribution.owner, contribution.operator
            # Each of these hooks defines a single charge in energy coordinates,
            # even if V† (V L V†) V would acquire roundoff in other bands.
            if (isinstance(owner, EnergyBasisRelaxation)
                    and type(owner).dissipation is EnergyBasisRelaxation.dissipation
                    and type(owner)._collapse_channels_with_paths is BaseDevice._collapse_channels_with_paths):
                continue
            if (isinstance(operator, PhysicsExpr) and operator.kind == "op"
                    and operator.args[0] in ("a", "adag", "n", "I")
                    and _ordered_fock(device, basis)):
                continue
            error = IncompatibleFrameError(
                f"Collapse channel {contribution.source_label!r}/{contribution.channel_name!r} on {label!r} "
                "has bands with different phases in the selected frame, or a traced value prevents a proof. "
                "Use frame='lab'."
            )
            require_memory(dense_bytes(basis.native_dim, basis.native_dim, copies=5),
                           task="Local collapse frame check", remedy="Use frame='lab'.")
            if local is not None and basis.kind == "native":
                raw = kernel.to_array(local)
            else:
                with jax.ensure_compile_time_eval():
                    raw = kernel.to_array(materialize_expr(operator, kernel, local_bases=resolution.bases))
            if moving or contains_tracer(raw):
                changes = authored_excitation_changes(operator, (label,), kernel, resolution.bases)
                if changes is not None and len(changes) <= 1:
                    continue
            if contains_tracer(raw):
                raise error
            raw = np.asarray(raw, dtype=complex)
            if moving:
                projected = raw
            else:
                vectors = np.asarray(basis.energy_vectors)
                projected = vectors.conj().T @ raw @ vectors
            matrix, levels = _restrict(projected, index, resolution.space)
            if not moving and len(np.unique(_weights(matrix, levels))) <= 1:
                continue
            key, scale = _rate_factor(contribution.rate, rate)
            by_rate[key].append((raw, matrix, scale, error))
        for group in by_rate.values():
            originals, matrices, rates, errors = zip(*group)
            weights = np.asarray(rates)
            if ((not moving and _covariant(matrices, weights, levels))
                    or _covariant(originals, weights, np.arange(basis.native_dim), isotropic=True)):
                trajectory_error = (
                    f"Collapse channels on {label!r} are stationary only in combination. "
                    "Trajectory solvers require each channel to have one phase. Use frame='lab'."
                )
            elif moving and not fallback and basis.native_dim == basis.resolved_dim:
                # In a complete tie the eigenvector connection vanishes. Check
                # that the axes still agree and that every level is tied.
                vectors = basis.energy_vectors
                invalid = (jnp.any(basis.energies != basis.energies[0])
                           | jnp.any(vectors != jnp.diag(jnp.diag(vectors))))
                if not all(len(np.unique(_weights(m, levels))) <= 1 for m in matrices):
                    raise errors[0]
                raise_if(invalid, lambda error=errors[0]: error)
            else:
                raise errors[0]
    return trajectory_error
