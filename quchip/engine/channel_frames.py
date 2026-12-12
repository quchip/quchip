"""Check the phases of local Lindblad operators in the retained energy coordinates."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from fractions import Fraction
from math import fsum
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse

from quchip.algebra.array import array_kernel
from quchip.declarative.basis import eigenvalue_gap_limit
from quchip.declarative.excitation import authored_excitation_changes
from quchip.declarative.expr import (
    PhysicsExpr, additive_terms, bound_values, declared_excitation_changes, is_energy_diagonal,
    materialize_expr, same_bound_expression,
)
from quchip.devices.base import BaseDevice
from quchip.devices.energy_basis import EnergyBasisRelaxation
from quchip.devices.spaces import FockSpace
from quchip.engine.bands import canonical_to_coo
from quchip.engine.frames import IncompatibleFrameError
from quchip.utils.jax_utils import contains_tracer, raise_if
from quchip.utils.memory import dense_bytes, require_memory


def _ordered_fock(device: Any, basis: Any) -> bool:
    """Whether the native oscillator levels are already in retained energy order."""
    if type(device.local_space()) is not FockSpace or contains_tracer(basis.energy_vectors):
        return False
    vectors = np.asarray(basis.energy_vectors)
    return np.count_nonzero(vectors) == basis.resolved_dim and bool(np.all(vectors.diagonal() == 1))


def _stored_operator(operator, bases, local=None):
    kernel = array_kernel()
    with jax.ensure_compile_time_eval():
        if local is None:
            local = materialize_expr(operator, kernel, local_bases=bases)
        return kernel.to_canonical_operator(local)


def _entries(stored):
    """Read the kernel's sparse entries directly. Unknown values need a structural proof."""
    if contains_tracer(stored.values):
        return None
    rows, cols, values = canonical_to_coo(stored)
    return {(int(i), int(j)): complex(v) for i, j, v in zip(rows, cols, np.asarray(values)) if v != 0}


def _project(entries, basis, bases, index, space):
    """Keep an entry iff its endpoints share a retained spectator state."""
    levels = range(basis.resolved_dim)
    if not contains_tracer(basis.energy_vectors):
        vectors = np.asarray(basis.energy_vectors)
        if np.count_nonzero(vectors) == basis.resolved_dim:
            rows, cols = np.nonzero(vectors)
            # Permutations just relabel entries. Column phases commute with the frame.
            order = dict(zip(rows, cols))
            entries = {(order[i], order[j]): v for (i, j), v in entries.items() if i in order and j in order}
        elif entries:
            require_memory(dense_bytes(*vectors.shape, copies=5), task="Local collapse frame check",
                           remedy="Use frame='lab'.")
            coordinates = tuple(zip(*entries))
            native = sparse.coo_array((list(entries.values()), coordinates), shape=(len(vectors),) * 2)
            matrix = vectors.conj().T @ (native @ vectors)
            projected = {(i, j): matrix[i, j] for i, j in zip(*np.nonzero(matrix))}
            entries = _aligned_jump(entries, projected, basis, bases) if len(_weights(projected)) > 1 else projected
    if space is None:
        return entries, levels
    # The space contains full sectors, so a common spectator total suffices.
    spectators = defaultdict(set)
    for level, total in zip(space.levels[:, index], space.levels.sum(axis=1)):
        spectators[level].add(total - level)
    levels = tuple(spectators)
    return {(i, j): v for (i, j), v in entries.items() if spectators[i] & spectators[j]}, levels


def _weights(entries):
    return {j - i for i, j in entries}


def _exact_scale(values, unit):
    """Match a scaled operator by reconstructing every supplied component exactly."""
    if not np.all(unit):
        return None
    # Dividing by the largest entry can round the last bit of the scale.
    # Each candidate must reproduce every component exactly.
    pivot = np.argmax(np.abs(unit))
    scale = complex(values[pivot]) / complex(unit[pivot])
    for real in (scale.real, np.nextafter(scale.real, -np.inf), np.nextafter(scale.real, np.inf)):
        for imag in (scale.imag, np.nextafter(scale.imag, -np.inf), np.nextafter(scale.imag, np.inf)):
            factor = complex(real, imag)
            if np.array_equal(factor * unit, values):
                return factor
    return None


def _single_transition(raw, h, basis):
    """Prove a rank-one transition by the two actions H L and L H in native coordinates.

    Equal energy differences can span different numbers of levels. Check
    each endpoint separately on a resolved spectrum. Exact products of
    the supplied components distinguish a reverse transition from roundoff.
    """
    if h is None or basis.native_dim != basis.resolved_dim or contains_tracer(basis.energies):
        return False
    if any(h.get((j, i)) != z.conjugate() for (i, j), z in h.items()):
        return False
    energies = np.asarray(basis.energies)
    if np.any(np.diff(energies) <= eigenvalue_gap_limit(energies)):
        return False

    def parts(z):
        return Fraction(z.real), Fraction(z.imag)

    def product(x, y):
        a, b = x
        c, d = y
        return a * c - b * d, a * d + b * c

    p, q = next(iter(raw))
    column = {i: parts(z) for (i, j), z in raw.items() if j == q}
    row = {j: parts(z) for (i, j), z in raw.items() if i == p}
    if len(column) * len(row) != len(raw):
        return False
    for (i, j), z in raw.items():
        if i not in column or j not in row or product(parts(z), row[q]) != product(column[i], row[j]):
            return False
    # A single column and row now determine the whole jump.
    for vector, pivot, transpose in ((column, p, False), (row, q, True)):
        action = defaultdict(lambda: (0, 0))
        for (i, j), z in h.items():
            if transpose:
                i, j = j, i
            if j in vector:
                real, imag = product(parts(z), vector[j])
                action[i] = action[i][0] + real, action[i][1] + imag
        if any(product(action[i], vector[pivot]) != product(action[pivot], vector.get(i, (0, 0)))
               for i in action.keys() | vector.keys()):
            return False
    return True


def _aligned_jump(raw, projected, basis, bases):
    """Recognize a multiple of H or |i><j| in native coordinates before testing roundoff bands."""
    values = np.asarray(list(raw.values()))
    h = _entries(_stored_operator(basis.authored_hamiltonian, bases))
    if h is not None and h.keys() == raw.keys():
        factor = _exact_scale(values, np.asarray([h[key] for key in raw]))
        if factor is not None:
            return {(i, i): factor * value for i, value in enumerate(basis.energies)}
    vectors = np.asarray(basis.energy_vectors)
    i, j = max(projected, key=lambda key: abs(projected[key]))
    left, right = vectors[:, i], vectors[:, j].conj()
    if np.count_nonzero(left) * np.count_nonzero(right) == len(raw):
        rows, columns = zip(*raw)
        factor = _exact_scale(values, left[list(rows)] * right[list(columns)])
        if factor is not None:
            return {(i, j): factor}
    if _single_transition(raw, h, basis):
        return {(i, j): projected[i, j]}
    return projected


def port_operator(operator, bases):
    """Read the coupling and recognize a scalar identity without multiplying V†V."""
    stored = _stored_operator(operator, bases)
    with jax.ensure_compile_time_eval():
        if not contains_tracer(stored.values) and np.count_nonzero(stored.values) == stored.shape[0]:
            diagonal = np.asarray(stored.diagonal())
            if diagonal[0] != 0 and np.all(diagonal == diagonal[0]):
                return stored, float(abs(diagonal[0]))
    return stored, None


def local_port_bands(chip: Any, contribution: Any, resolution: Any, cutoff: int | None) -> Mapping[int, float | None]:
    """Signed charges and strengths of a local port, including every supplied nonzero entry."""
    port, operator = contribution.owner, contribution.operator
    label = chip.devices[contribution.support[0]].label
    device, basis = chip[label], resolution.bases[label]
    if (port.operator is None and not any(term.projection is not None for term in chip.effective_terms)
            and type(device).lowering_operator is BaseDevice.lowering_operator
            and _ordered_fock(device, basis)):
        return {1: 1.}
    stored, identity = port_operator(operator, resolution.bases)
    if identity is not None:
        return {0: identity}
    raw = _entries(stored)
    if raw is not None and not raw and port.operator is not None:
        raise ValueError(f"Port {port.label!r} requires a nonzero coupling operator.")
    if raw is None or contains_tracer(basis.energy_vectors):
        changes = declared_excitation_changes(operator)
        if changes is not None:
            return dict.fromkeys(changes)
        raise IncompatibleFrameError(
            f"Port {port.label!r} has no proven frame phase with a traced operator or basis. Use frame='lab'."
        )
    entries, _ = _project(raw, basis, resolution.bases, chip.device_index(label), None)
    bands: dict[int, float] = {}
    for (i, j), value in entries.items():
        if cutoff is None or max(i, j) <= cutoff:
            bands[j - i] = max(bands.get(j - i, 0.), abs(value))
    return bands


def _inner(u, v, rates):
    """Sum γ u conj(v), forming each complex product before weighting it.

    Applying γ to just one component first can break exact cancellations,
    for example between jumps with factors (3+4i) and 5 at a common rate.
    """
    real = u.real * v.real + u.imag * v.imag
    imag = u.imag * v.real - u.real * v.imag
    return complex(fsum(rates * real), fsum(rates * imag))


def _covariant(matrices, rates, levels, *, isotropic=False):
    """Check the weighted Gram matrix of traceless entries without forming it.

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
    keys = set().union(*matrices) | {(i, i) for i in levels}
    require_memory(dense_bytes(len(keys), len(matrices), copies=5), task="Local collapse frame check",
                   remedy="Use frame='lab'.")
    values = {k: np.array([m.get(k, 0j) for m in matrices]) for k in keys}
    # Multiplying the shift by d avoids dividing trace components.
    traces = sum(values[i, i] for i in levels)
    zero = np.zeros(len(matrices))
    for (i, j), row in values.items():
        if (i != j or isotropic) and _inner(row, traces, rates) != _inner(traces, values.get((j, i), zero), rates):
            return False
    # Diagonal differences span the traceless diagonal coordinates. In
    # this basis an isotropic Gram matrix has diagonal block s (I + 11ᵀ).
    first = values[levels[0], levels[0]]
    for i in levels:
        values[i, i] = values[i, i] - first
    values = {k: v for k, v in values.items() if np.any(v)}
    if len(_weights(values)) > len(matrices):
        return False
    if isotropic and len(values) != d**2 - 1:
        return False
    scale = _inner(values[0, 1], values[0, 1], rates) if isotropic else 0.
    for (i, j), left in values.items():
        for (r, c), right in values.items():
            if isotropic or j - i != c - r:
                target = scale * (int(i == j and r == c) + int(i == r and j == c))
                if _inner(left, right, rates) != target:
                    return False
    return True


def _expression_index(known, expression):
    for index, other in enumerate(known):
        if same_bound_expression(expression, other):
            return index
    known.append(expression)
    return len(known) - 1


def _rate_factor(expression, rate):
    """Group equal traced factors, keeping independently variable rates separate."""
    if not contains_tracer(rate):
        return None, float(rate)
    if isinstance(expression, PhysicsExpr) and expression.kind == "mul":
        left, right = expression.args
        for scalar, factor in ((left, right), (right, left)):
            if scalar.kind == "literal" and not contains_tracer(scalar.args[0]):
                return factor.with_bindings(bound_values(expression)), float(scalar.args[0])
    return expression, 1.


def _defined_weight(operator, basis, bases, ordered):
    """Prove a single charge before projecting a numerical matrix."""
    if is_energy_diagonal(operator, bases):
        return 0
    if not contains_tracer(basis.energy_vectors) and same_bound_expression(operator, basis.authored_hamiltonian):
        return 0
    if not isinstance(operator, PhysicsExpr):
        return None
    changes = declared_excitation_changes(operator)
    if changes is not None and len(changes) <= 1:
        return next(iter(changes), 0)
    if operator.kind == "scale":
        return _defined_weight(operator.args[1], basis, bases, ordered)
    if operator.kind in ("add", "sub", "matmul"):
        left, right = (_defined_weight(arg, basis, bases, ordered) for arg in operator.args)
        if left is None or right is None:
            return None
        if operator.kind == "matmul":
            return left + right if basis.native_dim == basis.resolved_dim else None
        return left if left == right else None
    if ordered and operator.kind == "op":
        return {"a": 1, "adag": -1, "n": 0, "sigma_plus": -1, "sigma_minus": 1, "sigma_z": 0}.get(operator.args[0])
    return None


def _balanced(operators, rates, basis, bases, ordered):
    """Prove cancellation between signed single-band terms, e.g. D[A+B]+D[A−B]."""
    terms = []
    weights = {}
    signs = defaultdict(lambda: np.zeros(len(operators)))
    for j, operator in enumerate(operators):
        for sign, term in additive_terms(operator):
            bound = term.with_bindings(bound_values(operator))
            weight = _defined_weight(bound, basis, bases, ordered)
            if weight is None:
                return False
            index = _expression_index(terms, bound)
            weights[index] = weight
            signs[index][j] += sign
    return all(_inner(u, v, rates) == 0 for i, u in signs.items() for j, v in signs.items()
               if i < j and weights[i] != weights[j])


def check_local_channels(chip, resolution, groups, *, fallback):
    """Check deterministic covariance and return any restriction on individual trajectories."""
    trajectory_error = None
    for index, contributions in groups.items():
        device = chip.devices[index]
        label = device.label
        basis = resolution.bases[label]
        moving = contains_tracer(basis.energy_vectors)
        ordered = _ordered_fock(device, basis)
        factors = []
        by_rate = defaultdict(list)
        for contribution, rate, local in contributions:
            owner, operator = contribution.owner, contribution.operator
            # The hooks define a single charge even if V† (V L V†) V acquires roundoff.
            if (isinstance(owner, EnergyBasisRelaxation)
                    and type(owner).dissipation is EnergyBasisRelaxation.dissipation
                    and type(owner)._collapse_channels_with_paths is BaseDevice._collapse_channels_with_paths):
                continue
            if _defined_weight(operator, basis, resolution.bases, ordered) is not None:
                continue
            if (moving and not fallback and label in resolution.local_variations
                    and same_bound_expression(operator, basis.authored_hamiltonian)):
                # V† H V is diagonal through first order at resolved gaps. At a
                # tie its tangent can rotate relative to other retained levels,
                # even when the jump has only one phase at the evaluation point.
                _, limit = resolution.local_variations[label]
                raise_if(jnp.any(jnp.diff(basis.energies) <= limit), lambda: IncompatibleFrameError(
                    "A moving dephasing operator equal to the local Hamiltonian needs resolved energy gaps "
                    "in a rotating frame. Use frame='lab'."
                ))
                continue
            error = IncompatibleFrameError(
                f"Collapse channel {contribution.source_label!r}/{contribution.channel_name!r} on {label!r} "
                "has bands with different phases in the selected frame, or a traced value prevents a proof. "
                "Use frame='lab'."
            )
            raw = _entries(_stored_operator(operator, resolution.bases, local if basis.kind == "native" else None))
            matrix = None
            if raw is None:
                if operator.kind not in ("add", "sub"):
                    changes = authored_excitation_changes(operator, (label,), array_kernel(), resolution.bases)
                    if changes is not None and len(changes) <= 1:
                        continue
            else:
                matrix, levels = _project(raw, basis, resolution.bases, index, resolution.space)
                if not moving and len(_weights(matrix)) <= 1:
                    continue
            factor, scale = _rate_factor(contribution.rate, rate)
            key = _expression_index(factors, factor)
            by_rate[key].append((raw, matrix, scale, operator, error))
        for group in by_rate.values():
            originals, matrices, rates, operators, errors = zip(*group)
            weights = np.asarray(rates)
            if None in originals:
                if not _balanced(operators, weights, basis, resolution.bases, ordered):
                    raise errors[0]
            elif moving or not _covariant(matrices, weights, levels):
                if not _covariant(originals, weights, range(basis.native_dim), isotropic=True):
                    if not moving or fallback or basis.native_dim != basis.resolved_dim:
                        raise errors[0]
                    # A complete tie has a zero eigenvector connection.
                    if not all(len(_weights(m)) <= 1 for m in matrices):
                        raise errors[0]
                    vectors = basis.energy_vectors
                    invalid = (jnp.any(basis.energies != basis.energies[0])
                               | jnp.any(vectors != jnp.diag(jnp.diag(vectors))))
                    raise_if(invalid, lambda error=errors[0]: error)
                    continue
            trajectory_error = (
                f"Collapse channels on {label!r} are stationary only in combination. "
                "Trajectory solvers require each channel to have one phase. Use frame='lab'."
            )
    return trajectory_error
