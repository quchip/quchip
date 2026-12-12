"""Device-target elimination: adiabatic reduction of a far-detuned mode.

A mode that touches one survivor (leaf) contributes a kept Hamiltonian correction, plus
inherited channels when the removed components dissipate. Surviving devices keep their
parameters and local bases as defined. A mode can touch two or more survivors: a bus /
tunable-coupler (bridge), or several survivors at the same time. Each pair receives a
mediated exchange edge. The retained Hamiltonian keeps the part of the exchange
that the edge cannot represent. Direct couplings keep their parameters, channels and controls.

For capacitive legs, a fixed eliminated mode emits a :class:`~quchip.chip.couplings.Capacitive`.
A frequency-controlled mode (or a direct edge that is already modulable) emits a
:class:`~quchip.chip.couplings.TunableCapacitive`. Other interactions emit a first-transition
exchange edge, and the kept correction holds the remaining elements.
"""
# The generic P/Q partitioning kernels are in `quchip.analysis.sw`. This module owns
# the fold, which reads a route's reduced parameters into a rebuilt chip and
# retargets stranded control lines.

from __future__ import annotations

import warnings
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import partial, reduce
from itertools import combinations, product
from math import prod
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from quchip.algebra.array import array_kernel
from quchip.utils.jax_utils import concrete_array_module, contains_tracer, squared_magnitude
from quchip.utils.values import DeferredValue
from quchip.chip.couplings import Capacitive, TunableCapacitive
from quchip.chip.effective import (
    EffectiveTerms,
    OperatorProjection,
    in_device_order,
    lineage,
    lineage_labels,
    replace_effective_terms,
    retained_support,
)
from quchip.declarative.dissipation import CollapseChannel
from quchip.chip.ports import Port
from quchip.engine.bands import embed_on_support
from quchip.engine.assembly import analysis_matrix_ghz, resolve_system
from quchip.analysis.sw import (
    EliminationError,
    exact_eigensystem,
    bare_hamiltonian,
    bare_index,
    basis_row,
    mode_blocks,
    cross_block_gap,
)
from quchip.declarative.excitation import authored_excitation_changes, excitation_sectors
from quchip.engine.excitation import excitation_structure
from quchip.engine.network import line_exposure
from quchip.transformations.methods import (
    DeviceReductionContext,
    _sw_dressed_transition,
    REDUCTION_METHODS,
)
from quchip.transformations.plumbing import (
    StrandedLine,
    inherited_notes,
    plan_stranded_lines,
    reattach_equipment,
    rebuild_chip,
)
from quchip.transformations.result import EliminationResult, LazyEffectiveParams, ReductionMap
from quchip.control.drive import FluxDrive
from quchip.declarative.expr import PhysicsExpr, materialize_expr
from quchip.declarative.models import CouplingModel
from quchip.declarative.parameters import Scalar, parameter
from quchip.devices.protocols import FrequencyControlled
from quchip.devices.spaces import FockSpace
from quchip.utils.labeling import LabelKeyedDict, resolve_label
from quchip.utils.stack import user_stacklevel
from quchip.utils.warning_categories import QuchipWarning

if TYPE_CHECKING:
    from quchip.chip.chip import Chip
    from quchip.chip.coupling_base import BaseCoupling


class _MediatedExchange(CouplingModel, type_key="quchip.chip.transformations.eliminate_device._MediatedExchange"):
    """First-transition exchange. All other retained elements stay in EffectiveTerms."""

    g: Scalar = parameter(unit="GHz")

    def interaction(self, a: Any, b: Any, p: Any) -> Any:
        return p.g * self.parametric_interaction(a, b, p)

    def parametric_interaction(self, a: Any, b: Any, p: Any) -> Any:
        from quchip.declarative.expr import as_operator_expr

        backend = array_kernel()
        operator = (backend.tensor(a.device.sigma_plus, b.device.sigma_minus)
                    + backend.tensor(a.device.sigma_minus, b.device.sigma_plus))
        return as_operator_expr(operator, labels=(a.label, b.label),
                                dims=(a.space.dimension, b.space.dimension), name="exchange")


def _retained_port_labels(chip: "Chip") -> set[str]:
    """Labels of ports whose operators an earlier reduction put in retained coordinates."""
    return {
        key.removeprefix("port:")
        for terms in chip.effective_terms if terms.projection is not None
        for key in terms.projection.override_keys() if key.startswith("port:")
    }


def _line_has_coupled_response(chip: "Chip", labels: tuple[str, ...], retained_ports: set[str]) -> bool:
    """Return whether a line meets a mode that also emits through other ports."""
    network = chip.port_network
    assert network is not None
    line = set(labels)
    ports_by_target: dict[str, set[str]] = {}
    for port in chip.ports:
        if port.label not in retained_ports:
            for target in port.resolve_targets(chip):
                ports_by_target.setdefault(target, set()).add(port.label)
    groups = [*ports_by_target.values(), *(set(mode.ports) for mode in network._mode_responses)]
    return any(len(ports) > 1 and not line.isdisjoint(ports) for ports in groups)


def _response_validity(chip: "Chip", mode_label: str, ports: set[str]) -> dict[str, Any]:
    """Compare the return path through a retained pole with the damping of the kept targets of other ports.

    In the vacuum drift ``A`` of the reduced chip, the omitted pole ``p``
    changes ``D_k = h_k + i2π(f_k - f)`` of a kept mode ``k`` by
    ``-A_kp A_pk / D_p``. The value is the largest ratio of this self-energy
    to ``h_k = -Re A_kk`` at ``2π f_k = -Im A_kk``. It is ``None`` when the
    chip has no vacuum one-excitation model.
    """
    from quchip.engine.linear_response import vacuum_drift

    model = vacuum_drift(chip)
    if model is None:
        return {"self_energy_over_width": None, "is_valid": None}
    labels, drift = model
    xp = concrete_array_module(drift)
    pole = labels.index(mode_label)
    targets = {target for port in chip.ports if port.label not in ports for target in port.resolve_targets(chip)}
    ratios = []
    for k, label in enumerate(labels):
        if label not in targets:
            continue
        coupling = xp.abs(drift[k, pole] * drift[pole, k])
        denominator = xp.abs(1j * xp.imag(drift[k, k]) - drift[pole, pole]) * -xp.real(drift[k, k])
        safe = xp.where(denominator > 0, denominator, 1.)
        ratios.append(xp.where(coupling > 0, xp.where(denominator > 0, coupling / safe, xp.inf), 0.))
    ratio: Any = xp.max(xp.stack(ratios)) if ratios else 0.0
    return {"self_energy_over_width": ratio, "is_valid": ratio < 0.1}


def _operator_terms(expr: PhysicsExpr) -> Iterator[PhysicsExpr]:
    """Yield the operator products that ``expr`` sums, without their scalar coefficients."""
    if expr.kind in ("add", "sub"):
        for arg in expr.args:
            yield from _operator_terms(arg)
    elif expr.kind == "scale":
        yield from _operator_terms(expr.args[1])
    elif expr.kind in ("tensor", "matmul"):
        for left, right in product(_operator_terms(expr.args[0]), _operator_terms(expr.args[1])):
            yield PhysicsExpr(expr.kind, (left, right), expr.labels)
    elif expr.kind == "embed":
        for inner in _operator_terms(expr.args[0]):
            yield PhysicsExpr("embed", (inner, *expr.args[1:]), expr.labels)
    else:
        yield expr


def _holds_parameter(expr: PhysicsExpr) -> bool:
    """Return whether a parameter enters ``expr`` other than through a device's energy levels."""
    if expr.kind == "level":
        return False
    return expr.kind == "parameter" or any(
        _holds_parameter(arg) for arg in expr.args if isinstance(arg, PhysicsExpr)
    )


def _level_dependent(chip: "Chip", operator: Any, labels: tuple[str, ...], label: str, bases: Any) -> bool:
    """Return whether the energy-diagonal part of ``operator`` on ``labels`` can depend on the level of ``label``.

    Such a part shifts the energies of ``label`` by the state of the other
    devices, so it changes the Schrieffer-Wolff denominators. A diagonal that
    stays traced counts as dependent.
    """
    from quchip.engine.assembly import project_on_support, support_semantic_transform

    support = tuple(chip.device_index(name) for name in labels)
    backend = array_kernel()
    with jax.ensure_compile_time_eval():
        local = materialize_expr(operator, backend, local_bases=bases)
        matrix = _array(backend.to_array(project_on_support(chip, local, support, bases, backend)))
        transform = support_semantic_transform(labels, bases)
        if transform is not None:
            matrix = transform.conj().T @ matrix @ transform
        dims = tuple(bases[name].resolved_dim for name in labels)
        xp = concrete_array_module(matrix)
        diagonal = xp.diagonal(matrix).reshape(dims)
    if contains_tracer(diagonal):
        return True
    diagonal = np.moveaxis(np.asarray(diagonal), labels.index(label), 0)
    return bool(not np.all(np.isfinite(diagonal)) or np.any(diagonal != diagonal[:1]))


def _coupling_level_dependent(chip: "Chip", coupling: "BaseCoupling", label: str, bases: Any) -> bool:
    """Check each operator product without scalar coefficients, including cancelled couplings."""
    operator = coupling.interaction_hamiltonian()
    terms = tuple(_operator_terms(operator)) if isinstance(operator, PhysicsExpr) else (operator,)
    labels = (coupling.device_a_label, coupling.device_b_label)
    return any((isinstance(term, PhysicsExpr) and _holds_parameter(term))
               or _level_dependent(chip, term, labels, label, bases) for term in terms)


def _holds_hamiltonian(terms: EffectiveTerms) -> bool:
    """Return whether effective terms carry a Hamiltonian that can be nonzero."""
    return contains_tracer(terms.hamiltonian) or bool(np.any(np.asarray(terms.hamiltonian) != 0.0))


def _local_patch(chip: "Chip", mode_label: str,
                 bases: Any) -> tuple[tuple[str, ...], tuple[EffectiveTerms, ...]]:
    """Return the devices that a local reduction of ``mode_label`` reads, and the effective Hamiltonians it absorbs.

    The core is the mode and every device that shares a coupling, an effective
    Hamiltonian or a port with it. The generator acts only on the core. The
    patch adds the far device of every coupling, and the full support of every
    effective Hamiltonian, whose energy-diagonal part depends on a core level.
    With that, the patch generator equals the full-chip generator. The patch
    also holds every device that the operators of the mode's ports act on.
    It absorbs the single-device effective Hamiltonians on its devices, and
    the others that touch the core inside the part that the generator needs.
    Devices are returned in chip order.
    """
    statics = [terms for terms in chip.effective_terms if _holds_hamiltonian(terms)]
    core = {mode_label}
    for coupling in chip.couplings:
        if mode_label in (coupling.device_a_label, coupling.device_b_label):
            core.update((coupling.device_a_label, coupling.device_b_label))
    for terms in statics:
        if mode_label in terms.labels:
            core.update(terms.labels)
    ports = [port for port in chip.ports if mode_label in port.resolve_targets(chip)]
    for port in ports:
        core.update(port.resolve_targets(chip))
    # The reduction excludes network-generated Hamiltonians. The full network
    # regenerates them from transformed ports, so line-only neighbours cannot
    # change this generator or its energy denominators.
    patch = set(core)
    for coupling in chip.couplings:
        ends = (coupling.device_a_label, coupling.device_b_label)
        inner = [label for label in ends if label in core]
        outer = [label for label in ends if label not in patch]
        if len(inner) == 1 and outer and _coupling_level_dependent(chip, coupling, inner[0], bases):
            patch.update(outer)
    for terms in statics:
        inner = [label for label in terms.labels if label in core]
        if inner and not patch.issuperset(terms.labels) and any(
            _level_dependent(chip, terms.expression(), terms.labels, label, bases) for label in inner
        ):
            patch.update(terms.labels)
    required = set(patch)
    for port in ports:
        patch.update(retained_support(chip, tuple(port.resolve_targets(chip)), f"port:{port.label}"))
    absorbed = tuple(terms for terms in statics if patch.issuperset(terms.labels) and (
        len(terms.labels) == 1 or (not core.isdisjoint(terms.labels) and required.issuperset(terms.labels))))
    return tuple(device.label for device in chip.devices if device.label in patch), absorbed


def _patch_chip(chip: "Chip", clone: "Chip", labels: tuple[str, ...],
                absorbed: tuple[EffectiveTerms, ...]) -> "Chip":
    """Build the patch as a chip with its internal couplings and ports and the Hamiltonians it absorbs.

    Channels, coordinate maps and field wiring stay with the full chip. The
    numerical patch reads independent copies of its local ports, because its
    Hamiltonian excludes the terms generated by the field network.
    """
    from quchip.transformations.partition import build_component_chip

    network = None
    if chip.port_network is not None:
        from quchip.chip.port_network import PortNetwork

        members = set(labels)
        ports = [port.copy() for port in chip.ports if members.issuperset(port.resolve_targets(chip))]
        if ports:
            network = PortNetwork.from_ports(ports, label=chip.port_network.label)
    carrier = [device.label for device in chip.devices if device.label != labels[0]][:1] if len(labels) == 1 else []
    group = [device.label for device in chip.devices if device.label in (*labels, *carrier)]
    patch = build_component_chip(chip, clone, 0, group, [], network)
    replace_effective_terms(patch, tuple(
        replace(terms, channels=(), projection=None,
                excitation_changes=None if terms.excitation_changes is None else {}, omitted_responses={})
        for terms in absorbed
    ))
    return patch


def _hamiltonian_interactions(chip: "Chip", resolution: Any, approximation: Any) -> Iterator[tuple[Any, Any]]:
    """Yield the kept static terms in energy coordinates, skipping effective terms without a Hamiltonian.

    An effective term can hold only carried channels, on many devices. It adds
    no energy or coupling, so projecting it would only cost memory.
    """
    from quchip.engine.assembly import resolved_energy_interactions

    static = tuple(terms for terms in chip.effective_terms if _holds_hamiltonian(terms))
    return resolved_energy_interactions(chip, resolution, approximation, effective_terms=static)


def _one_excitation_elements(chip: "Chip", resolution: Any, labels: tuple[str, ...], approximation: Any,
                             *, pairs: bool = False) -> tuple[dict[str, Any], dict[tuple[str, str], Any]]:
    """Read single-excitation gaps and exchange elements from local terms, without network terms or a full-space matrix.

    The gap of a device is ``E(1) - E(0)`` on the diagonal of the Hamiltonian,
    as the SW denominators read it. With ``pairs``, the element of two devices
    ``(a, b)`` in chip order is ``<1_a|H|1_b>``, summed over the terms on both.
    Values are in GHz.
    """
    frequencies = {label: resolution.bases[label].energies[1] - resolution.bases[label].energies[0]
                   for label in labels}
    elements: dict[tuple[str, str], Any] = {}
    indices = {chip.device_index(label): label for label in labels}
    for operator, support in _hamiltonian_interactions(chip, resolution, approximation):
        dims = tuple(resolution.dims[index] for index in support)
        rows = {index: prod(dims[axis + 1:]) for axis, index in enumerate(support)}
        for index in support:
            if index in indices:
                row = rows[index]
                label = indices[index]
                frequencies[label] = frequencies[label] + _real(operator[row, row] - operator[0, 0])
        if pairs:
            for first, second in combinations(sorted(index for index in support if index in indices), 2):
                key = (indices[first], indices[second])
                elements[key] = elements.get(key, 0.0) + operator[rows[first], rows[second]]
    return frequencies, elements


def _bare_transition_frequencies(chip: "Chip", resolution: Any, labels: tuple[str, ...],
                                 approximation: Any) -> dict[str, Any]:
    """Read single-excitation diagonal gaps from local terms, without network terms or a full-space matrix."""
    return _one_excitation_elements(chip, resolution, labels, approximation)[0]


# A transported operator whose dense matrix needs this many bytes or more makes a local step warn.
_TRANSPORT_WARNING_BYTES = 2**28


def _transport_note(chip: "Chip", mode_label: str) -> str:
    """Describe the widest operator support after a local step, and warn when its dense matrix is large.

    An operator on a device passes through every captured map that it meets
    (PHYSICS.md §10.6), so this support sets the size of the drives,
    observables and channels on that device.
    """
    dims = dict(zip((d.label for d in chip.devices), chip.authored_dims))
    supports = {d.label: retained_support(chip, (d.label,)) for d in chip.devices}
    label = max(supports, key=lambda name: prod(dims[x] for x in supports[name]))
    support = supports[label]
    states = prod(dims[x] for x in support)
    if 16 * states**2 >= _TRANSPORT_WARNING_BYTES:
        warnings.warn(
            f"eliminate({mode_label!r}, local=True): an operator on {label!r} now acts on {len(support)} "
            f"devices ({states:,} states, {16 * states**2 / 2**20:,.0f} MiB as a dense matrix). "
            "eliminate_spectators() chooses an order that keeps it smaller.",
            QuchipWarning, stacklevel=user_stacklevel(),
        )
    return (f"An operator on {label!r} acts on {list(support)} in retained coordinates ({states} states), "
            "the widest of any device.")


def _local_dressed_transition(chip: "Chip", resolution: Any, mode_label: str, lowering: Any,
                              approximation: Any) -> tuple[Any, Any]:
    """Read the SW section from local terms on the states connected to vacuum and one mode excitation.

    These states need not lie in the elimination generator's patch. Each
    interaction supplies its possible local outcomes with all other levels
    fixed. Selection uses dimensions and proved conservation, never parameter
    values. All local terms supply the intermediate states' diagonal energies.
    """
    from quchip.utils.memory import dense_bytes, level_table_bytes, require_memory

    dims = resolution.dims
    mode_axis = chip.device_index(mode_label)
    terms = tuple(_hamiltonian_interactions(chip, resolution, approximation))
    conserving = excitation_structure(chip, approximation, resolution=resolution).conserves
    ground = (0,) * len(dims)
    excited = tuple(int(index == mode_axis) for index in range(len(dims)))
    states = dict.fromkeys((ground, excited))
    for _operator, support in terms:
        for reference in (ground, excited):
            total = sum(reference[index] for index in support)
            for local_levels in product(*(range(dims[index]) for index in support)):
                if conserving and sum(local_levels) != total:
                    continue
                state = list(reference)
                for index, level in zip(support, local_levels):
                    state[index] = level
                states[tuple(state)] = None
    size = len(states)
    require_memory(dense_bytes(size, size, copies=12) + level_table_bytes(size, len(dims)),
                   task=f"Local SW transition (dimension {size})",
                   remedy="Use interactions on smaller local supports or reduce the model.")
    levels = np.asarray(tuple(states), dtype=np.int64)
    energies = tuple(resolution.bases[device.label].energies for device in chip.devices)
    xp = concrete_array_module(energies, tuple(operator for operator, _ in terms), lowering)

    def block(operator: Any, support: tuple[int, ...]) -> Any:
        local_dims = tuple(dims[index] for index in support)
        rows = np.ravel_multi_index(tuple(levels[:, support].T), local_dims)
        outside = [index for index in range(len(dims)) if index not in support]
        other = levels[:, outside]
        equal = np.all(other[:, None, :] == other[None, :, :], axis=2)
        return xp.asarray(operator)[rows[:, None], rows[None, :]] * equal

    diagonal = xp.zeros(size)
    for index, values in enumerate(energies):
        diagonal = diagonal + xp.asarray(values)[levels[:, index]]
    h = xp.diag(diagonal).astype(complex)
    for operator, support in terms:
        h = h + block(operator, support)
    if conserving:
        totals = levels.sum(axis=1)
        h = xp.where(totals[:, None] == totals[None, :], h, 0.0)
    return _sw_dressed_transition(h, block(lowering, (mode_axis,)), np.array([0, 1]))


def _single_device_parts(matrix: Any, dims: tuple[int, ...]) -> tuple[Any, list[Any], Any]:
    """Split a product-space matrix into its mean, its traceless single-device parts and the rest.

    The mean is the normalized trace. The part on a device is the normalized
    partial trace onto that device minus the mean. The rest has no
    single-device content, so each of its partial traces onto one device is
    zero.
    """
    xp = concrete_array_module(matrix)
    total = prod(dims)
    mean = xp.trace(matrix) / total
    parts = []
    rest = matrix - mean * xp.eye(total)
    for axis, dim in enumerate(dims):
        before, after = prod(dims[:axis]), prod(dims[axis + 1:])
        reduced = xp.einsum("iajibj->ab", matrix.reshape(before, dim, after, before, dim, after)) * (dim / total)
        part = reduced - mean * xp.eye(dim)
        parts.append(part)
        rest = rest - xp.kron(xp.kron(xp.eye(before), part), xp.eye(after))
    return mean, parts, rest


def _unique_label(base: str, taken: set[str]) -> str:
    label, suffix = base, 1
    while label in taken:
        label = f"{base}_{suffix}"
        suffix += 1
    taken.add(label)
    return label


def _magnitude(matrix: Any) -> float | None:
    """Return the largest entry magnitude of a concrete matrix, or ``None`` for a traced one."""
    return None if contains_tracer(matrix) else float(np.max(np.abs(np.asarray(matrix))))


def _local_effective_terms(chip: "Chip", mode_label: str, taken: set[str], *, absorbed: tuple[EffectiveTerms, ...],
                           joined: tuple[EffectiveTerms, ...],
                           patch: tuple[str, ...], survivors: tuple[str, ...], survivor_dims: tuple[int, ...],
                           correction: Any, energy_dims: tuple[int, ...], vectors: tuple[Any, ...],
                           scale: float | None, carried: list[Any], projection: OperatorProjection | None,
                           notes: tuple[str, ...], conserving: bool) -> tuple[EffectiveTerms, ...]:
    """Return the chip's effective terms after a local reduction.

    ``correction`` is in the survivors' energy coordinates. Its single-device
    parts are stored on their own devices, and the rest on the patch
    survivors. Small single-device shifts are retained. Each carried
    channel joins the terms of its support. The new map is stored once, on the
    terms of the patch survivors. Its parents are the maps of the ``joined``
    terms, which reach the patch. Earlier terms keep their Hamiltonians unless
    the patch absorbs them. They lose the channels that this step carries and
    the maps that become parents. Maps of other regions stay in place.
    """
    absorbed_ids, joined_ids = {id(terms) for terms in absorbed}, {id(terms) for terms in joined}
    taken = taken | {terms.label for terms in chip.effective_terms}
    head_label = _unique_label(f"retained_{mode_label}", taken)
    kept: list[EffectiveTerms] = []
    dropped_notes: list[str] = []
    for terms in chip.effective_terms:
        holds = id(terms) not in absorbed_ids and _holds_hamiltonian(terms)
        channels = () if not set(patch).isdisjoint(terms.labels) else terms.channels
        own_map = None if id(terms) in joined_ids else terms.projection
        if not holds and not channels and own_map is None:
            dropped_notes.extend(f"{terms.label}: {note}" for note in terms.notes)
            continue
        if own_map is not terms.projection or len(channels) != len(terms.channels):
            declared, names = terms.excitation_changes, {channel.name for channel in channels}
            terms = replace(terms, channels=channels, projection=own_map, excitation_changes=None
                            if declared is None else
                            {name: changes for name, changes in declared.items() if name in names},
                            omitted_responses={name: responses for name, responses
                                               in terms.omitted_responses.items() if name in names})
        kept.append(terms)
    xp = concrete_array_module(correction)
    tolerance = None if scale is None or contains_tracer(correction) else float(np.spacing(scale))
    mean, parts, rest = _single_device_parts(correction, energy_dims)
    added = []
    for index, (label, dim, part, vector) in enumerate(zip(survivors, survivor_dims, parts, vectors)):
        if index == 0:
            part = part + mean * xp.eye(energy_dims[0])
        added.append(EffectiveTerms((label,), (dim,), vector @ part @ vector.conj().T,
                                    label=_unique_label(f"retained_{mode_label}_{label}", taken),
                                    excitation_changes={} if conserving else None))
    if len(survivors) == 1:
        remainder = np.zeros((prod(survivor_dims),) * 2, dtype=complex)
    else:
        if tolerance is not None:
            omitted = np.where(np.maximum(np.abs(rest), np.abs(rest.T)) <= tolerance, rest, 0.0)
            rest = rest - omitted
            error = float(np.linalg.norm(omitted, ord="fro"))
            if error:
                dropped_notes.append(
                    f"Local Hamiltonian entries at or below the patch's {tolerance:.6g} GHz floating-point "
                    f"spacing were omitted; their Frobenius norm is {error:.6g} GHz."
                )
        lift = _kron(*vectors)
        remainder = lift @ rest @ lift.conj().T
    # Carried channels can cross any earlier map, so their level changes hold
    # only when every map conserves the total level index.
    lineage_conserves = conserving and all(
        t.excitation_changes is not None for t in chip.effective_terms if t.projection is not None
    )
    groups: dict[tuple[str, ...], list[Any]] = {}
    for channel, labels, dims, changes, omitted in carried:
        groups.setdefault(labels, []).append((channel, dims, changes, omitted))
    own = groups.pop(survivors, [])
    for labels, members in groups.items():
        dims = members[0][1]
        added.append(EffectiveTerms(
            labels, dims, np.zeros((prod(dims),) * 2, dtype=complex), tuple(channel for channel, *_ in members),
            label=_unique_label(f"retained_{mode_label}_{'_'.join(labels)}", taken),
            excitation_changes={channel.name: changes for channel, _, changes, _ in members if changes is not None}
            if lineage_conserves else None,
            omitted_responses={channel.name: omitted for channel, _, _, omitted in members if omitted},
        ))
    head = EffectiveTerms(
        survivors, survivor_dims, remainder, tuple(channel for channel, *_ in own), label=head_label,
        projection=projection, notes=(*dropped_notes, *notes),
        excitation_changes={channel.name: changes for channel, _, changes, _ in own if changes is not None}
        if lineage_conserves else None,
        omitted_responses={channel.name: omitted for channel, _, _, omitted in own if omitted},
    )
    return (*kept, *added, head)


def _embed_patch_map(embedding: Any, labels: tuple[str, ...], dims: tuple[int, ...],
                     target_labels: tuple[str, ...], target_dims: tuple[int, ...],
                     source: tuple[tuple[str, int], ...], target: tuple[tuple[str, int], ...]) -> Any:
    """Extend a patch map by the identity on the other devices, in chip order.

    ``source`` and ``target`` list every device of the full source and
    reduced chips with its dimension.
    """
    xp = concrete_array_module(embedding)
    spectators = tuple((label, dim) for label, dim in source if label not in labels)
    size = prod(dim for _, dim in spectators)
    full = xp.kron(xp.asarray(embedding), xp.eye(size, dtype=complex))
    rows = labels + tuple(label for label, _ in spectators)
    columns = target_labels + tuple(label for label, _ in spectators)
    shape = dims + tuple(dim for _, dim in spectators) + target_dims + tuple(dim for _, dim in spectators)
    order = tuple(rows.index(label) for label, _ in source)
    order += tuple(len(rows) + columns.index(label) for label, _ in target)
    full = xp.transpose(full.reshape(shape), order)
    return full.reshape(prod(dim for _, dim in source), prod(dim for _, dim in target))


# A concrete reduction runs on the host, where it compiles no device programs;
# a traced one stays in JAX.
def _array(value: Any) -> Any:
    return concrete_array_module(value).asarray(value, dtype=complex)


def _kron(*factors: Any) -> Any:
    xp = concrete_array_module(factors)
    return reduce(xp.kron, (xp.asarray(factor) for factor in factors))


def _real(value: Any) -> Any:
    return concrete_array_module(value).real(value)


def _unit_exchange_element(edge: CouplingModel, bases: Any, backend: Any) -> Any:
    """Return the edge's ``<1_a 0_b|H|0_a 1_b>`` per unit strength, in its endpoints' energy coordinates.

    A capacitive edge, ``strength * Q_a Q_b``, gives ``conj(<0|Q_a|1>) <0|Q_b|1>``.
    Each factor comes from the charge operator that the edge's interaction
    receives, one endpoint at a time, so no two-device product space is formed.
    The factor is 1 for Duffing and resonator endpoints. The first-transition
    exchange edge acts between the lowest energy levels and gives 1.
    """
    if isinstance(edge, _MediatedExchange):
        return 1.0
    elements = []
    for ops in edge._endpoint_ops():
        charge = _array(backend.to_array(materialize_expr(ops.charge, backend)))
        vectors = bases[ops.label].energy_vectors
        elements.append(vectors[:, 0].conj() @ charge @ vectors[:, 1])
    return elements[0].conj() * elements[1]


@jax.custom_jvp
def _degenerate_path(lead: Any, trail: Any) -> Any:
    """Return 0 for a path through a degenerate state when a leg element is zero, and NaN otherwise.

    The derivative in one leg element is NaN while the other element is
    nonzero, since that change opens a resonant path. It is 0 when both
    elements are zero, so a state that neither survivor couples to keeps
    finite gradients.
    """
    return jnp.where(lead * trail == 0.0, 0.0, jnp.nan).astype(jnp.result_type(lead, trail))


@_degenerate_path.defjvp
def _degenerate_path_jvp(primals: tuple[Any, Any], tangents: tuple[Any, Any]) -> tuple[Any, Any]:
    lead, trail = primals
    lead_slope = jnp.where(trail == 0.0, 0.0, jnp.nan)
    trail_slope = jnp.where(lead == 0.0, 0.0, jnp.nan)
    return _degenerate_path(lead, trail), lead_slope * tangents[0] + trail_slope * tangents[1]


def _coupler_frequency_derivative(h: Any, labels: list[str], dims: tuple[int, ...], mode_label: str,
                                  label_a: str, label_b: str) -> Any:
    """Return the second-order ``dJ_ab/df_c`` of the bridge, in the coordinates of ``h``.

    Each eliminated product state ``|m>`` with ``k_m >= 1`` quanta in the
    removed mode contributes
    ``k_m <1_a|h|m><m|h|1_b> (1/(E_a - E_m)^2 + 1/(E_b - E_m)^2) / 2``, with
    ``E_i = h_ii``: the derivative of the second-order exchange when every
    level ``k`` of the mode moves by ``k df_c`` at fixed matrix elements.
    A zero product contributes zero, also through a zero denominator. A
    nonzero product over a zero denominator gives NaN, since the derivative
    is not defined there. At a zero denominator the derivative in a zero leg
    element is NaN when the other leg element is nonzero, and 0 when both are
    zero. The rule has two limits. At such a point the NaN also reaches the
    derivatives in the other parameters of ``h``, also where they are zero.
    Where both leg elements vanish, the rule gives 0, which is right for a
    state that the survivors do not couple to and not for one parameter that
    sets both legs.
    """
    xp = concrete_array_module(h)
    _, q_mask = mode_blocks(dims, labels, mode_label)
    eliminated = np.flatnonzero(q_mask)
    quanta = np.indices(dims).reshape(len(dims), -1)[labels.index(mode_label)][eliminated]
    row_a, row_b = bare_index(labels, dims, label_a), bare_index(labels, dims, label_b)
    energies = xp.real(xp.diagonal(h))
    lead, trail = h[row_a, eliminated], h[eliminated, row_b]
    paths = lead * trail
    total: Any = 0.0
    for row in (row_a, row_b):
        gap = energies[row] - energies[eliminated]
        degenerate = gap == 0.0
        weight = 1.0 / xp.where(degenerate, 1.0, gap) ** 2
        if xp is np:
            singular = np.where(paths == 0.0, 0.0, np.nan)
        else:
            # Only degenerate states reach the rule.
            singular = _degenerate_path(xp.where(degenerate, lead, 0.0), xp.where(degenerate, trail, 0.0))
        total = total + xp.where(degenerate, singular, paths * weight)
    return xp.sum(quanta * total) / 2.0


def _in_edge_units(element: Any, unit: Any, *, derivative: bool = False) -> Any:
    """Return the real edge strength that reproduces ``element`` from the edge's ``unit`` element.

    A survivor whose charge operator has no ``0-1`` element gives a zero
    ``unit``. The edge then carries no strength, and the retained correction
    keeps the whole element. A pole in the coupler derivative remains
    undefined even for this edge.
    """
    xp = concrete_array_module(element, unit)
    nonzero = unit != 0.0
    strength = xp.real(element / xp.where(nonzero, unit, 1.0))
    if derivative:
        # Multiplying by zero keeps a NaN from a pole in the value or its
        # tangent. Selecting a constant zero would hide the forward tangent.
        return (strength * xp.where(nonzero, 1., 0.))[()]
    return xp.where(nonzero, strength, xp.where(xp.isnan(element), xp.nan, 0.0))[()]


def reduce_device(chip: "Chip", target: Any, method: str, *, local: bool = False) -> EliminationResult:
    """Adiabatically eliminate a far-detuned device and fold its effect into the survivors.

    See :func:`~quchip.transformations.dispatch.eliminate` for the full
    description of the physics and the meaning of ``method``. The source chip
    is never mutated. With ``local``, the generator acts on the patch around
    the device, and the removed mode's reference section also reads spectator
    transitions from local Hamiltonian terms, without assembling the full
    product space.
    """
    # The registry guarantees that `target` names a device on `chip`, and
    # `eliminate` already validated `method`.
    mode_label = resolve_label(target)
    if local and method != "sw":
        raise NotImplementedError(
            "local=True implements method='sw' only. The exact route diagonalizes the whole chip, so its "
            "dressed states are not local."
        )
    touching = [c for c in chip.couplings if mode_label in (c.device_a_label, c.device_b_label)]
    survivors = []
    for c in touching:
        other = c.device_b_label if c.device_a_label == mode_label else c.device_a_label
        survivors.append((other, c))
    is_multi = len({label for label, _ in survivors}) >= 2
    mode_device: Any = chip[mode_label]
    affected_ports = [
        port
        for port in chip.ports
        if mode_label in port.resolve_targets(chip)
    ]
    # A port that an earlier reduction transformed already acts on every
    # survivor of that reduction and reaches this mode only through its
    # dressing; it is transformed again like an inherited channel. The mode's
    # own ports form the reduced boundary and keep its reflection.
    retained_ports = _retained_port_labels(chip)
    carried_ports = [port for port in affected_ports if port.label in retained_ports]
    boundary_ports = [port for port in affected_ports if port.label not in retained_ports]
    reflection_plane: str | None = None
    upstream_ports: tuple[str, ...] = ()
    downstream_ports: tuple[str, ...] = ()
    if affected_ports:
        from quchip.engine.linear_response import is_linear_mode

        if boundary_ports and not is_linear_mode(mode_device, array_kernel()):
            raise NotImplementedError(
                "Network-connected elimination currently supports a linear Fock-mode target; "
                f"{mode_label!r} is {type(mode_device).__name__}. Keep the boundary mode."
            )
        if not survivors:
            raise NotImplementedError(
                f"Cannot eliminate port-coupled mode {mode_label!r} without a coupled survivor."
            )
        if any(
            device.resolved_dimension(chip.basis) != device.local_space().dimension
            for device in chip.devices if device.label != mode_label
        ):
            raise NotImplementedError(
                "Network-connected elimination does not yet lift a transformed port from a "
                "projected survivor basis back into its own local space."
            )
        unsupported = [
            port.label
            for port in boundary_ports
            if port.resolve_targets(chip) != (mode_label,) or port.operator is not None
        ]
        if unsupported:
            raise NotImplementedError(
                "Network-connected linear-mode elimination currently transforms the mode's "
                "default lowering ports and ports an earlier reduction transformed; "
                f"unsupported ports: {unsupported}."
            )
    if boundary_ports:
        assert chip.port_network is not None
        lines = [line_exposure(chip.port_network, port.label) for port in boundary_ports]
        planes = [plane for plane, _, _ in lines]
        shared = [port.label for port, plane in zip(boundary_ports, planes, strict=True) if planes.count(plane) > 1]
        if shared:
            raise NotImplementedError(f"Ports {shared} of {mode_label!r} share a directional line. Keep the mode.")
        reflection_plane, upstream_ports, downstream_ports = lines[0]
        non_fock = [
            label
            for label, _ in survivors
            if not isinstance(chip[label].local_space(), FockSpace)
        ]
        if non_fock:
            raise NotImplementedError(
                "Network-connected linear-mode elimination requires Fock-space survivors so "
                f"the effective lowering channel is explicit; unsupported: {non_fock}."
            )

    # A control line wired to the eliminated mode (or to a coupling that
    # touches it) has no image in the reduced model unless a registered rule
    # converts it (transformations/retarget.py). plan_stranded_lines() looks the rules up
    # *before* any fold work, so a missing rule fails fast.
    result_kind = "edge" if is_multi else "leaf-fold"
    equipment = chip.control_equipment
    def classify(line: Any) -> StrandedLine | None:
        from quchip.control.drive import CouplingDrive

        rule_target: Any
        if isinstance(line, CouplingDrive):
            edge_coupling: Any = line._target
            doomed = mode_label in (edge_coupling.device_a_label, edge_coupling.device_b_label)
            rule_target = edge_coupling
            what = f"coupling '{edge_coupling.label}' (touches mode '{mode_label}')"
        else:
            doomed = line._target is not None and line._target.label == mode_label
            rule_target = mode_device
            what = f"mode '{mode_label}'"
        if not doomed:
            return None
        return StrandedLine(
            rule_target=rule_target,
            missing_rule_message=(
                f"Control line '{line.label}' ({type(line).__name__}) targets the "
                f"eliminated {what}, and no retarget rule converts it to the reduced chip. "
                f"Unwire the line first (chip.unwire('{line.label}')), or keep the target."
            ),
        )

    survivor_lines, retarget_plan = plan_stranded_lines(chip, equipment, classify, result_kind)

    reduction = REDUCTION_METHODS[method]

    effective_params: dict[str, Any] = LabelKeyedDict()
    validity: dict[str, Any] = LabelKeyedDict()
    # The route reads one static model; the remainder below is assembled at
    # the same approximation so the retained correction is exactly what the
    # route resolved (PHYSICS.md §10.5).
    approximation = reduction.source_approximation(chip)
    dropped_items = ["ring-up transients"]
    if approximation.filters_terms and survivors:
        dropped_items.insert(0, "counter-rotating terms excluded by the source approximation on the couplings")
    notes = [
        f"Adiabatic elimination (method='{method}'): steady-state (vacuum) reduction.",
        "Dropped: " + ", ".join(dropped_items) + reduction.dropped_suffix(),
    ]

    # Build the reduced chip from cloned survivors (mode + its couplings removed).
    survivor_labels = [d.label for d in chip.devices if d.label != mode_label]
    reduced = chip.clone()
    kept_couplings = [c for c in reduced.couplings if mode_label not in (c.device_a_label, c.device_b_label)]
    reduced_devices = [reduced[lbl] for lbl in survivor_labels]

    mode = chip[mode_label]
    mode_is_frequency_controlled = isinstance(mode, FrequencyControlled) or any(
        isinstance(line, FluxDrive) for line, _ in retarget_plan
    )
    # The retained model reads `numeric`: the whole chip, or the patch whose
    # generator equals the full-chip generator (PHYSICS.md §10.6).
    numeric, chip_bases, lone = chip, None, False
    absorbed: tuple[EffectiveTerms, ...] = ()
    if local:
        resolution = resolve_system(chip, array_kernel())
        chip_bases = resolution.bases
        patch, absorbed = _local_patch(chip, mode_label, chip_bases)
        numeric = _patch_chip(chip, reduced, patch, absorbed)
        lone = len(patch) == 1
        notes.append(
            f"Reduced locally from the patch {list(patch)}. Devices, couplings and effective Hamiltonians "
            "outside it are unchanged, and chi describes the patch alone. Retained channels that act on the "
            "patch follow its map."
        )
    numeric_mode = numeric[mode_label]
    numeric_touching = [c for c in numeric.couplings if mode_label in (c.device_a_label, c.device_b_label)]
    # One resolution of the local bases serves the Hamiltonian, the excitation analysis and the projections.
    numeric_resolution = resolve_system(numeric, array_kernel())
    h, labels, dims = bare_hamiltonian(numeric, approximation=approximation, include_network=False,
                                       resolution=numeric_resolution)
    # A structurally conserving model has no matrix elements between
    # total-excitation sectors; removing their round-off keeps both routes,
    # and every captured map, inside the sectors.
    conserves = excitation_structure(numeric, approximation, resolution=numeric_resolution).conserves
    sectors = excitation_sectors(dims) if conserves else None
    if sectors is not None:
        h = concrete_array_module(h).where(sectors[:, None] == sectors[None, :], h, 0.0)
    conserving = sectors is not None
    if local and conserving and boundary_ports:
        # A retained pole serves the vacuum response of the whole reduced chip.
        conserving = excitation_structure(chip, approximation, resolution=resolution).conserves
    if len(boundary_ports) > 1 and not conserving:
        raise NotImplementedError(
            f"Eliminating {mode_label!r} with ports {[port.label for port in boundary_ports]} requires an "
            "excitation-conserving model such as RWA(). Keep the mode."
        )
    coupled_response = len(boundary_ports) > 1 or (
        len(boundary_ports) == 1 and conserving
        and _line_has_coupled_response(chip, upstream_ports + downstream_ports, retained_ports)
    )
    # Survivor pairs are keyed in the chip's device order everywhere — the
    # pair extraction, the exact route, and the fold loop below — so the two
    # sides of every ("J", a, b) lookup agree no matter what order the legs
    # were scanned in. Coupling-scan order and device order genuinely differ
    # on real chips (a center mode declared before its outer neighbors).
    scanned = {lbl for lbl, _ in survivors}
    touching_labels = [lbl for lbl in labels if lbl in scanned]

    p_mask, _ = mode_blocks(dims, labels, mode_label)
    min_gap = cross_block_gap(h, p_mask)

    ctx = DeviceReductionContext(
        mode_label=mode_label,
        survivor_labels=touching_labels,
        labels=labels,
        dims=dims,
        h=h,
        p_mask=p_mask,
        sectors=sectors,
    )
    pair_params = reduction.pair_parameters(ctx)
    device_order = tuple(device.label for device in chip.devices)

    source_occupation = partial(_source_occupation, tuple(labels), tuple(dims), device_order)

    incoming_frequencies = {
        label: _real(h[bare_index(labels, dims, label), bare_index(labels, dims, label)] - h[0, 0])
        for label in labels
    }

    source_bases = numeric_resolution.bases
    # The SW generator has no support outside the same patch used by local
    # reduction. Operators on those spectators commute with the rotation.
    unchanged_labels: tuple[str, ...] = ()
    if method == "sw" and not local:
        generator_labels, _ = _local_patch(numeric, mode_label, source_bases)
        unchanged_labels = tuple(label for label in labels if label not in generator_labels
                                 and source_bases[label].native_dim == source_bases[label].resolved_dim)

    def transform_operator(operator: Any, support_labels: tuple[str, ...]) -> tuple[Any, Any]:
        local = _array(array_kernel().to_array(materialize_expr(operator, array_kernel())))
        transform = _kron(*(source_bases[label].energy_vectors for label in support_labels))
        local = transform.conj().T @ local @ transform
        support = tuple(labels.index(label) for label in support_labels)
        local_dims = [dims[index] for index in support]
        native = array_kernel().from_array(local, dims=[local_dims, local_dims])
        embedded = embed_on_support(array_kernel(), native, support, dims)
        return local, reduction.transform_operator(ctx, _array(array_kernel().to_array(embedded)))

    # Every collapse operator as the source chip resolves it, including the
    # captured coordinates of an earlier reduction. A local reduction reads
    # only the removed components and the mode's ports, from the full chip.
    if local:
        contributions = chip.collapse_records(
            chip_bases, owners=(chip[mode_label], *touching, *affected_ports),
        )
        contribution_labels = tuple(device.label for device in chip.devices)
        removed_owners = {id(chip[mode_label]), *(id(coupling) for coupling in touching)}
    else:
        contributions = numeric.collapse_records(source_bases)
        contribution_labels = tuple(labels)
        removed_owners = {id(numeric_mode), *(id(coupling) for coupling in numeric_touching)}
    affected_port_labels = {port.label for port in affected_ports}
    port_sources: dict[str, tuple[Any, tuple[str, ...]]] = {}
    for contribution in contributions:
        owner = contribution.owner
        if isinstance(owner, Port) and owner.label in affected_port_labels:
            port_sources[owner.label] = (contribution.operator,
                                         tuple(contribution_labels[index] for index in contribution.support)
                                         or contribution_labels)
    transformed_ports = {
        label: transform_operator(operator, support_labels)[1]
        for label, (operator, support_labels) in port_sources.items()
    }
    mode_lowering: Any | None = None
    if boundary_ports:
        mode_lowering, _ = transform_operator(boundary_ports[0]._authored_operator(chip), (mode_label,))

    for survivor_label in touching_labels:
        freq_after = _real(pair_params[survivor_label]["freq_after"])
        lamb_shift = freq_after - incoming_frequencies[survivor_label]

        chi_value: Any
        if is_multi:
            # A mode coupling several survivors is a bus/coupler, not a readout mode.
            chi_value = 0.0
        else:
            mode_index = labels.index(mode_label)
            survivor_index = labels.index(survivor_label)

            def _chi() -> Any:
                from quchip.analysis.chip_analysis import kerr_entry

                values, _, labeling = exact_eigensystem(h, dims, sectors)
                return kerr_entry(
                    mode_index, survivor_index, dims=dims, eigenvalues=values, labeling=labeling,
                )

            chi_value = DeferredValue(_chi)
        effective_params[survivor_label] = LazyEffectiveParams({
            "lamb_shift": lamb_shift,
            "purcell_rate": 0.0,
            "freq_after": freq_after,
            "chi": chi_value,
            "kappa": 0.0,
        })
    # Resolved exchange element <1_s|H|1_mode> of each touching survivor, in
    # the energy coordinates the route reads. It differs from the authored
    # strength when a charge operator has a non-unit or complex 0-1 element.
    mode_row = bare_index(labels, dims, mode_label)
    leg_element = {label: ctx.h[bare_index(labels, dims, label), mode_row] for label in touching_labels}
    for survivor_label, coupling in survivors:
        delta = incoming_frequencies[survivor_label] - incoming_frequencies[mode_label]
        g_over_delta = abs(leg_element[survivor_label] / delta)
        validity[coupling.label] = {
            "g_over_delta": g_over_delta,
            "is_valid": g_over_delta < 0.1,
            "min_block_gap": min_gap,
        }
    label_margins = reduction.label_margins(ctx)
    if label_margins is not None:
        validity[f"{mode_label}_labeling"] = label_margins

    exchange_by_pair: dict[tuple[str, str], dict[str, Any]] = LabelKeyedDict()
    if is_multi:
        # The full matrix remains authoritative; an explicit mediated edge
        # supplies its exchange component and a target for converted flux drives.
        # Authored direct edges retain their parameters, channels and controls.
        capacitive_legs = all(isinstance(edge, (Capacitive, TunableCapacitive)) for _, edge in survivors)
        edge_type: type[CouplingModel]
        if not capacitive_legs:
            edge_type, strength_name = _MediatedExchange, "g"
        elif mode_is_frequency_controlled:
            edge_type, strength_name = TunableCapacitive, "g_0"
        else:
            edge_type, strength_name = Capacitive, "g"
        pairs = list(combinations(touching_labels, 2))
        single_pair = len(pairs) == 1
        used_labels = set(survivor_labels) | {edge.label for edge in kept_couplings}
        # schedule() resolves a coupling label before a line label, so an emitted edge must not take a line's label.
        line_labels = {line.label for line in equipment.lines} if equipment is not None else set()
        for label_a, label_b in pairs:
            fresh_label = f"elim_{mode_label}" if single_pair else f"elim_{mode_label}_{label_a}_{label_b}"
            edge_label = fresh_label
            suffix = 1
            while edge_label in used_labels:
                edge_label = f"{fresh_label}_{suffix}"
                suffix += 1
            if edge_label in line_labels:
                raise EliminationError(
                    f"The emitted edge '{edge_label}' of '{label_a}' and '{label_b}' would take the label of the "
                    f"control line '{edge_label}', and schedule('{edge_label}') on the reduced chip would reach the "
                    f"edge instead of the line. Rename the line first."
                )

            # Strengths use the units of an edge authored between the
            # survivors: each resolved element is divided by the emitted
            # edge's own element per unit strength.
            unit = _unit_exchange_element(
                edge_type(reduced[label_a], reduced[label_b], **{strength_name: 1.0}, label=edge_label),
                source_bases, array_kernel(),
            )
            before = ctx.h[bare_index(labels, dims, label_a), bare_index(labels, dims, label_b)]
            mediated_strength = _in_edge_units(pair_params[("J", label_a, label_b)] - before, unit)
            dj_domega_c = _in_edge_units(
                _coupler_frequency_derivative(ctx.h, labels, dims, mode_label, label_a, label_b), unit,
                derivative=True,
            )
            if not contains_tracer(dj_domega_c) and np.isnan(float(dj_domega_c)):
                notes.append(
                    f"dJ_domega_c of edge '{edge_label}' is undefined (NaN): an eliminated state that couples "
                    f"'{label_a}' to '{label_b}' is degenerate with one of them."
                )
            zz = reduction.residual_zz(ctx, pair_params, label_a, label_b)
            pathways = reduction.pathways(ctx, pair_params, label_a, label_b)
            if pathways is not None:
                pathways = [(source_occupation(index), amount) for index, amount in pathways]

            mediated = edge_type(reduced[label_a], reduced[label_b], **{strength_name: mediated_strength},
                                 label=edge_label)
            kept_couplings.append(mediated)
            used_labels.add(edge_label)

            exchange_by_pair[(label_a, label_b)] = {
                "j_eff": mediated_strength,
                "dJ_domega_c": dj_domega_c,
                "between": (label_a, label_b),
                "coupling": edge_label,
                "zz": zz,
                "pathways": pathways,
            }

        notes.append(
            "Each edge carries the representable part of the mediated exchange. The retained Hamiltonian "
            "keeps the remainder. dJ_domega_c is the quasistatic second-order derivative at fixed matrix "
            "elements, including with method='exact'."
        )
        effective_params["exchange"] = (
            next(iter(exchange_by_pair.values())) if single_pair else exchange_by_pair
        )

    # Retained energy coordinates lift to the survivors' authored coordinates.
    numeric_survivors = [label for label in labels if label != mode_label]
    lift = _kron(*(source_bases[label].energy_vectors for label in numeric_survivors))
    port_replacements: dict[str, Port] = {}
    if affected_ports:
        # The transformed boundary acts on every survivor that the reduction
        # reads: it mixes the eliminated mode into all retained coordinates it couples to.
        port_targets = tuple(numeric_survivors) if len(numeric_survivors) > 1 else numeric_survivors[0]
        survivor_dims = tuple(chip[label].local_space().dimension for label in numeric_survivors)
        for port in affected_ports:
            port_operator: Any = lift @ transformed_ports[port.label] @ lift.conj().T
            source_operator, source_labels = port_sources[port.label]
            port_changes = None if sectors is None else authored_excitation_changes(
                source_operator, source_labels, array_kernel(), source_bases if chip_bases is None else chip_bases,
            )
            if port_changes is not None:
                # Declared so the frame check keeps one band when the payload is traced.
                port_operator = PhysicsExpr.from_matrix(
                    port_operator, labels=tuple(numeric_survivors), dims=survivor_dims,
                    name="transformed_port", excitation_changes=port_changes,
                )
            replacement = Port(
                port_targets,
                rate=port.rate_value(chip),
                operator=port_operator,
                phase=port.phase,
                label=port.label,
            )
            # The transformed field of a boundary port lacks the response that the reduction keeps.
            replacement._omitted_responses = (tuple(sorted({*port._omitted_responses, mode_label}))
                                              if port.label not in retained_ports else port._omitted_responses)
            port_replacements[port.label] = replacement
        notes.append(
            f"Transformed port(s) {sorted(port_replacements)} through the {method} reduction; "
            "the PortNetwork scattering and existing reference sections are retained."
        )
        if carried_ports:
            notes.append(
                f"Port(s) {sorted(port.label for port in carried_ports)} from an earlier reduction reach "
                f"{mode_label!r} only through its dressing; like inherited channels, they drop their direct "
                f"scattering through {mode_label!r}, of order rate·|<0|L|1>|²/Δ."
            )

    kept_numeric = set(numeric_survivors)
    numeric_final = rebuild_chip(
        numeric,
        devices=[reduced[label] for label in numeric_survivors],
        couplings=[c for c in kept_couplings if kept_numeric.issuperset((c.device_a_label, c.device_b_label))],
        port_replacements=port_replacements,
        effective_terms=(),
    )
    # Keep every computed correction in the retained product coordinates.
    # Scalar summaries and convenient exchange edges are only a decomposition
    # of this matrix; they must not determine which elements survive.
    retained_h = reduction.retained_hamiltonian(ctx)
    final_resolved = numeric_final.resolve(frame="lab", approximation=approximation)
    final_matrix = _array(analysis_matrix_ghz(final_resolved, include_network=False))
    final_lift = _kron(*(final_resolved.bases[label].vectors for label in numeric_survivors))
    correction = lift @ retained_h @ lift.conj().T - final_lift @ final_matrix @ final_lift.conj().T
    inherited_channels = []
    channel_changes: dict[str, frozenset[int]] = {}
    source_lift = _kron(*(source_bases[label].energy_vectors for label in labels))
    step_embedding = source_lift @ reduction.embedding(ctx) @ lift.conj().T
    # A local map keeps each earlier map that reaches the patch as a parent,
    # in the order they apply. Maps of other regions act on other devices, so
    # they stay on their own effective terms and the partition keeps them with
    # their devices. The map carries each channel that acts on the patch.
    # Devices outside the patch keep their coordinates, so the channel keeps
    # its own support.
    map_support = patch if local else labels
    joined = tuple(t for t in chip.effective_terms
                   if t.projection is not None and not lineage_labels(t.projection).isdisjoint(map_support))
    parents = lineage(tuple(t.projection for t in joined if t.projection is not None))
    step = OperatorProjection(tuple(labels), tuple(numeric.authored_dims), tuple(numeric_survivors),
                              tuple(numeric_final.authored_dims), step_embedding, parents=parents) if local else None
    carried: list[tuple[CollapseChannel, tuple[str, ...], tuple[int, ...], frozenset[int] | None,
                        tuple[str, ...]]] = []
    channel_responses: dict[str, tuple[str, ...]] = {}

    def omitted_by(support_labels: tuple[str, ...], omitted: tuple[str, ...]) -> tuple[str, ...]:
        # A channel on the removed mode keeps only its adiabatic part, so its
        # time-domain field lacks the kept pole or section.
        return tuple(sorted({*omitted, mode_label})) if boundary_ports and mode_label in support_labels else omitted

    def carry(operator: Any, support_labels: tuple[str, ...], support_dims: tuple[int, ...], rate: Any,
              name: str, changes: frozenset[int] | None, omitted: tuple[str, ...]) -> None:
        assert step is not None
        matrix, carried_labels, carried_dims = in_device_order(
            chip, *step._embed(_array(operator), support_labels, support_dims),
        )
        carried.append((CollapseChannel(matrix, rate, name), carried_labels, carried_dims, changes,
                        omitted_by(support_labels, omitted)))

    # Internal loss of the eliminated mode as the damping of <a> near vacuum,
    # -2 Re <0|D†[L](a)|1> per channel: lowering counts +rate, raising -rate,
    # pure dephasing +rate.
    internal_rate: Any = 0.0

    def add_internal_loss(operator: Any, support_labels: tuple[str, ...], rate: Any, *, bases: Any = None) -> None:
        nonlocal internal_rate
        if mode_lowering is None or mode_label not in support_labels:
            return
        if bases is None:
            jump = operator
            support_dims = tuple(source_bases[label].resolved_dim for label in support_labels)
        else:
            transform = _kron(*(bases[label].energy_vectors for label in support_labels))
            jump = _array(array_kernel().to_array(materialize_expr(operator, array_kernel())))
            jump = transform.conj().T @ jump @ transform
            support_dims = tuple(bases[label].resolved_dim for label in support_labels)
        lowering = _kron(*(mode_lowering if label == mode_label else np.eye(dim)
                           for label, dim in zip(support_labels, support_dims)))
        number = jump.conj().T @ jump
        adjoint = jump.conj().T @ lowering @ jump - 0.5 * (number @ lowering + lowering @ number)
        row = bare_index(list(support_labels), support_dims, mode_label)
        internal_rate = internal_rate - 2.0 * rate * _real(adjoint[0, row])

    def inherit_channel(channel: CollapseChannel, support_labels: tuple[str, ...], name: str,
                        omitted: tuple[str, ...], *, owned: bool) -> None:
        # The loss diagnostics sum the channels that the removed mode declares.
        # After an earlier exact step, such a channel acts in retained
        # coordinates on several devices, so its support does not identify it.
        diagnosed = owned and set(support_labels) <= set(labels)
        rate = materialize_expr(channel.rate, array_kernel())
        changes = None
        if sectors is not None:
            changes = authored_excitation_changes(channel.operator, support_labels, array_kernel(),
                                                  source_bases if chip_bases is None else chip_bases)
        if local:
            carry(array_kernel().to_array(materialize_expr(channel.operator, array_kernel())), support_labels,
                  tuple(chip[label].local_space().dimension for label in support_labels), rate, name, changes,
                  omitted)
            add_internal_loss(channel.operator, support_labels, rate, bases=chip_bases)
        if local and not diagnosed:
            return
        in_energy, transformed = transform_operator(channel.operator, support_labels)
        if not local:
            add_internal_loss(in_energy, support_labels, rate)
            inherited_channels.append(CollapseChannel(
                lift @ transformed @ lift.conj().T,
                rate, name,
            ))
            if changes is not None:
                channel_changes[name] = changes
            responses = omitted_by(support_labels, omitted)
            if responses:
                channel_responses[name] = responses
        if diagnosed:
            p_index = np.flatnonzero(ctx.p_mask)
            ground = basis_row(p_index, labels, dims)
            excited = bare_index(list(support_labels), tuple(dims[labels.index(label)] for label in support_labels),
                                  mode_label)
            for survivor in touching_labels:
                row = basis_row(p_index, labels, dims, survivor)
                effective_params[survivor]["purcell_rate"] += rate * squared_magnitude(transformed[ground, row])
                effective_params[survivor]["kappa"] += rate * squared_magnitude(in_energy[0, excited])

    mode_owner = chip[mode_label] if local else numeric_mode
    for contribution in contributions:
        operator, rate, support = contribution.operator, contribution.rate, contribution.support
        owner_label, name, owner = contribution.source_label, contribution.channel_name, contribution.owner
        if id(owner) in removed_owners or isinstance(owner, EffectiveTerms):
            support_labels = (tuple(contribution_labels[index] for index in support) if support
                              else contribution_labels)
            inherit_channel(CollapseChannel(operator, rate, name), support_labels,
                            name if owner is mode_owner else f"{owner_label}.{name}",
                            owner.omitted_responses.get(name, ()) if isinstance(owner, EffectiveTerms) else (),
                            owned=owner is mode_owner)
    if local:
        # Retained channels are stored in the coordinates before this step.
        for terms in chip.effective_terms:
            if terms.channels and not set(patch).isdisjoint(terms.labels):
                declared = None if sectors is None else terms.excitation_changes
                for channel in terms.channels:
                    add_internal_loss(terms.channel_expression(channel), terms.labels,
                                      materialize_expr(channel.rate, array_kernel()), bases=chip_bases)
                    carry(channel.operator, terms.labels, terms.dims, channel.rate, f"{terms.label}.{channel.name}",
                          None if declared is None else declared.get(channel.name),
                          terms.omitted_responses.get(channel.name, ()))
    projection = None if lone and not joined else (step if step is not None else OperatorProjection.capture(
        numeric, tuple(numeric_survivors), tuple(numeric_final.authored_dims), step_embedding,
        unchanged_labels=unchanged_labels,
    )).with_current_operators(tuple(f"port:{label}" for label in port_replacements))
    order = "second-order" if method == "sw" else "exact projected"
    notes.append(f"Retained the full {order} Hamiltonian correction and each transformed channel "
                 "from the removed components; inherited decay remains collective and separate "
                 "from intrinsic survivor noise.")
    taken = {d.label for d in reduced_devices} | {c.label for c in kept_couplings}
    if local:
        effective_terms = _local_effective_terms(
            chip, mode_label, taken, absorbed=absorbed, joined=joined, patch=tuple(patch),
            survivors=tuple(numeric_survivors),
            survivor_dims=tuple(numeric_final.authored_dims),
            correction=lift.conj().T @ correction @ lift, energy_dims=tuple(dims[labels.index(label)]
                                                                            for label in numeric_survivors),
            vectors=tuple(source_bases[label].energy_vectors for label in numeric_survivors),
            scale=_magnitude(h), carried=carried, projection=projection, notes=tuple(notes),
            conserving=sectors is not None,
        )
    else:
        # The step's channels cross every earlier map, so their level changes
        # hold only when each of those maps declares that it conserves them.
        lineage_conserves = sectors is not None and all(
            t.excitation_changes is not None for t in chip.effective_terms if t.projection is not None
        )
        terms = EffectiveTerms(tuple(numeric_survivors), tuple(numeric_final.authored_dims), correction,
                               tuple(inherited_channels), label=_unique_label(f"retained_{mode_label}", taken),
                               projection=projection, notes=(*inherited_notes(numeric), *notes),
                               excitation_changes=channel_changes if lineage_conserves else None,
                               omitted_responses=channel_responses)
        effective_terms = (terms,)
    final = rebuild_chip(chip, devices=reduced_devices, couplings=kept_couplings,
                         port_replacements=port_replacements,
                         effective_terms=effective_terms)
    if boundary_ports:
        if local:
            frequency, weight = _local_dressed_transition(chip, resolution, mode_label, mode_lowering, approximation)
        else:
            lowering = _kron(*(mode_lowering if label == mode_label else np.eye(dim)
                               for label, dim in zip(labels, dims)))
            frequency, weight = reduction.dressed_transition(ctx, lowering)
    if coupled_response:
        from quchip.chip.port_network import ModeResponse

        network = final.port_network
        assert network is not None
        network._mode_responses += (ModeResponse(
            mode_label, tuple(port.label for port in boundary_ports), frequency, weight, weight * internal_rate,
        ),)
        notes.append(
            f"Kept the coupled response of {mode_label!r} at its original ports. "
            "Vacuum VNA sweeps compose its dressed pole with the network, including later scattering. "
            "Time-domain dynamics use only the transformed port operators. "
            "The pole omits survivor damping and correlations with the discarded internal-loss bath. "
            "Dissipation remains dispersive."
            + (" SW keeps second-order energies only." if method == "sw" else "")
            + " Pumped, finite-power, noisy and excited-reference field responses, time-domain "
            "coherent inputs at its ports, and time-domain output fields and measurement records "
            "that carry its emission require the full boundary mode."
        )
        validity[f"{mode_label}_response"] = _response_validity(
            final, mode_label, {port.label for port in boundary_ports})
    if len(boundary_ports) == 1 and not coupled_response:
        # The transformed port carries survivor emission. The section keeps
        # the removed mode's scattering on the external plane.
        network = final.port_network
        assert network is not None and reflection_plane is not None
        shared_line = bool(upstream_ports or downstream_ports)
        kept_upstream = tuple(label for label in upstream_ports if label not in retained_ports)
        kept_downstream = tuple(label for label in downstream_ports if label not in retained_ports)
        inbound = bool(kept_downstream) and not kept_upstream
        section_kind = "transmission" if shared_line else "reflection"
        section_label = f"{mode_label}_{section_kind}"
        suffix = 1
        while section_label in {component.label for component in network.components}:
            section_label = f"{mode_label}_{section_kind}_{suffix}"
            suffix += 1
        external_rate = weight * boundary_ports[0].rate_value(chip)
        if shared_line:
            section = network.mode_transmission(
                section_label, freq=frequency, external_rate=external_rate, internal_rate=weight * internal_rate,
            )
            beyond = kept_upstream if inbound else kept_downstream
            targets = [target for port in chip.ports if port.label in beyond for target in port.resolve_targets(chip)]
            ratio: Any = 0.0
            if targets:
                outside = tuple(dict.fromkeys(target for target in targets if target not in incoming_frequencies))
                if outside:
                    incoming_frequencies.update(_bare_transition_frequencies(chip, resolution, outside, approximation))
                xp = concrete_array_module(external_rate, tuple(incoming_frequencies.values()))
                detunings = xp.asarray([incoming_frequencies[target] - incoming_frequencies[mode_label]
                                        for target in targets])
                ratio = external_rate / (2.0 * xp.pi * xp.min(xp.abs(detunings)))
            validity[section_label] = {"kappa_over_delta": ratio, "is_valid": ratio < 0.1}
        else:
            section = network.mode_reflection(
                section_label, freq=frequency, external_rate=external_rate, internal_rate=weight * internal_rate,
                reference_freq=incoming_frequencies[touching_labels[0]],
            )
        network._insert_reference_section(reflection_plane, section, reverse=inbound)
        location = f"on plane {reflection_plane!r}"
        if shared_line:
            leg = "inbound" if inbound else "outbound"
            location = f"on the {leg} leg of plane {reflection_plane!r}"
        note = (
            f"Kept the {section_kind} of {mode_label!r} as reference section {section_label!r} {location}. "
            "It uses the dressed transition and mode-weighted external and internal rates. "
            "The section drops damping from survivor channels, of order (g/Δ)²γ_s. "
            "Purcell dispersion leaves a scattering residual of order (g/Δ)²κ_e/(2π|Δ|). "
        )
        if method == "sw":
            note += ("SW misses frequency shifts beyond second order, of order g⁴/Δ³ with one survivor "
                     "and 2g_1g_2J/(Δ_1Δ_2) when a coupling J joins two survivors. ")
        note += ("The section's internal-loss bath is vacuum. Monitored records of the line through it and of "
                 "channels on the mode lack its response and require the full boundary mode.")
        if shared_line:
            note += (
                " Either leg preserves the weak-probe response from the line input. "
                "Near kept-port frequencies beyond the section, kappa_over_delta estimates the dispersive "
                "field-error scale from incoming frequencies. Dressed shifts can exceed this scale; "
                "is_valid is not an accuracy guarantee."
            )
        notes.append(note)
    source_factors = tuple(
        _array(source_bases[label].vectors).conj().T @ _array(source_bases[label].energy_vectors) for label in labels
    )
    target_to_solver = final_lift.conj().T @ lift

    def numeric_map() -> Any:
        return _kron(*source_factors) @ reduction.embedding(ctx) @ target_to_solver.conj().T

    if chip_bases is None:
        mapping = ReductionMap(
            source_labels=tuple(labels), source_dims=tuple(dims),
            target_labels=tuple(survivor_labels), target_dims=tuple(final_resolved.dims),
            _embedding=DeferredValue(numeric_map),
        )
    else:
        # The patch map acts as the identity on the other devices. The full
        # map is formed only when it is read.
        source_dims = tuple((d.label, chip_bases[d.label].resolved_dim) for d in chip.devices)
        target_dims = tuple((label, dim) for label, dim in source_dims if label != mode_label)
        mapping = ReductionMap(
            source_labels=tuple(label for label, _ in source_dims), source_dims=tuple(d for _, d in source_dims),
            target_labels=tuple(label for label, _ in target_dims), target_dims=tuple(d for _, d in target_dims),
            _embedding=DeferredValue(lambda: _embed_patch_map(
                numeric_map(), tuple(labels), tuple(dims), tuple(numeric_survivors), tuple(final_resolved.dims),
                source_dims, target_dims,
            )),
        )
    reattach_equipment(
        chip,
        final,
        equipment,
        survivor_lines,
        retarget_plan,
        mode_label=mode_label,
        result_kind=result_kind,
        edges=exchange_by_pair if is_multi else None,
        notes=notes,
    )
    if local:
        notes.append(_transport_note(final, mode_label))
    attribution = reduction.pathway_source(ctx)
    element_pathways: _ElementPathways | None = None
    if attribution is not None:
        element_pathways = _ElementPathways(attribution, tuple(labels), tuple(dims), device_order,
                                            dict(zip(device_order, chip.dims)), mode_label)

    return EliminationResult(chip=final, effective_params=effective_params, validity=validity,
                             notes=notes, mapping=mapping, _element_pathways=element_pathways)


def _source_occupation(labels: tuple[str, ...], dims: tuple[int, ...], device_order: tuple[str, ...],
                       index: int, levels: dict[str, int] | None = None) -> tuple[int, ...]:
    """Product state ``index`` of the reduction space in the source chip's device order.

    Devices outside a local patch take their ``levels``, by default the ground state.
    """
    reduced_levels = dict(zip(labels, (int(level) for level in np.unravel_index(index, dims))))
    return tuple(reduced_levels.get(label, (levels or {}).get(label, 0)) for label in device_order)


@dataclass(frozen=True, eq=False)
class _ElementPathways:
    """Attribute an element of the retained Hamiltonian to virtual states, as an object that pickle can save."""

    attribution: Any
    labels: tuple[str, ...]
    dims: tuple[int, ...]
    device_order: tuple[str, ...]
    level_counts: dict[str, int]
    mode_label: str

    def __call__(self, final_levels: Any, initial_levels: Any) -> list[tuple[tuple[int, ...], Any]]:
        states = [_retained_levels(state, self.level_counts, self.mode_label)
                  for state in (final_levels, initial_levels)]
        # The generator acts on the reduction space alone, so devices outside it keep their levels.
        outside = [label for label in self.device_order if label not in self.labels]
        if any(states[0].get(label, 0) != states[1].get(label, 0) for label in outside):
            return []
        rows = [int(np.ravel_multi_index(tuple(state.get(label, 0) for label in self.labels), self.dims))
                for state in states]
        return [(_source_occupation(self.labels, self.dims, self.device_order, index, states[0]), amount)
                for index, amount in self.attribution(*rows)]


def _retained_levels(state: Any, dims: dict[str, int], mode_label: str) -> dict[str, int]:
    """Read a level mapping of a retained product state, checking its labels and levels."""
    levels: dict[str, int] = {}
    for key, level in dict(state).items():
        label = resolve_label(key)
        if label not in dims:
            raise ValueError(f"pathways() names {label!r}, which is not a device of the source chip.")
        if not 0 <= int(level) < dims[label]:
            raise ValueError(f"Level {int(level)} of {label!r} is outside its {dims[label]} levels.")
        levels[label] = int(level)
    if levels.get(mode_label, 0):
        raise ValueError(f"{mode_label!r} is eliminated, so a retained element keeps it in its ground state.")
    return levels
