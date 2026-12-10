"""The drive operators, observables and initial states of a partitioned solve, split by component.

When observables are split across components, the user's own indices pass through unchanged, and
any injected factor is appended after them. A scalar local value colliding with one or more
factors is re-indexed to 0, with each factor appended after it in encounter order.
"""
# When split_e_ops splits observables, keys are resolved and validated while
# local observables and cross-component factors are grouped. Factor indices are
# assigned afterward, so collisions never depend on dict iteration order. A user
# key whose value is already a list keeps index=None in its LocalEop. The key
# plan is always keyed by the resolved label (or label pair), matching how
# `PartitionedSimulationResult` normalizes lookups. The key plan is never keyed
# by the raw user key, which can be an object rather than its label.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from quchip.utils.labeling import resolve_label

if TYPE_CHECKING:
    from quchip.chip.chip import Chip
    from quchip.transformations.partition import PartitionResult


@dataclass(frozen=True)
class LocalEop:
    """Where one user e_ops key landed: component, component-dict key, optional list index.

    ``count`` is the length of the user's own list when correlator factors follow it in the same component entry.
    """

    component: int
    key: Any
    index: int | None = None
    count: int | None = None


@dataclass(frozen=True)
class CrossEop:
    """A cross-component correlator: its two local factors, multiplied at recombine time."""

    a: LocalEop
    b: LocalEop


def split_drive_ops(part: PartitionResult, chip: "Chip", drive_ops: list) -> list[list]:
    """Route drive ops to their owning component (edge targets through an endpoint)."""
    per: list[list] = [[] for _ in part.components]
    for op in drive_ops:
        label = op.target_label
        if label in chip.coupling_map:
            label = chip.coupling_map[label].device_a_label
        per[part.owner_of(label)].append(op)
    return per


@dataclass
class _LabelGroup:
    """Local observables and correlator factors sharing one (component, label) slot.

    ``local`` is the plain (non-cross) entry for this slot, if any, as
    ``(resolved_key, value)``. ``factors`` are cross-component correlator
    halves that also land on this slot, each as ``(resolved_key, side, op)``
    with ``side`` one of ``"a"``/``"b"``.
    """

    local: tuple[Any, Any] | None = None
    factors: list[tuple[Any, str, Any]] = field(default_factory=list)


def split_e_ops(part: PartitionResult, e_ops: dict | None) -> tuple[list[dict], dict]:
    """Group local observables and cross-component factors before assigning indices."""
    per: list[dict] = [dict() for _ in part.components]
    plan: dict[Any, LocalEop | CrossEop] = {}
    if not e_ops:
        return per, plan

    groups: dict[tuple[int, str], _LabelGroup] = {}
    cross_owners: dict[tuple[str, str], tuple[int, int]] = {}
    seen: dict[Any, Any] = {}

    def group(component: int, label: str) -> _LabelGroup:
        return groups.setdefault((component, label), _LabelGroup())

    for key, value in e_ops.items():
        if isinstance(key, tuple):
            label_a, label_b = (resolve_label(k) for k in key)
            resolved: Any = (label_a, label_b)
        else:
            label_a = label_b = resolve_label(key)
            resolved = label_a
        if resolved in seen:
            raise ValueError(
                f"e_ops keys {seen[resolved]!r} and {key!r} both resolve to {resolved!r}; "
                "pass one merged entry instead of two keys for the same target."
            )
        seen[resolved] = key

        if not isinstance(key, tuple):
            group(part.owner_of(label_a), label_a).local = (resolved, value)
            continue
        comp_a, comp_b = part.owner_of(label_a), part.owner_of(label_b)
        if comp_a == comp_b:
            per[comp_a][resolved] = value
            plan[resolved] = LocalEop(component=comp_a, key=resolved)
            continue
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError(
                f"Cross-component e_ops key {key!r} needs a 2-element (op_a, op_b) value; "
                f"got {value!r}"
            )
        op_a, op_b = value
        group(comp_a, label_a).factors.append((resolved, "a", op_a))
        group(comp_b, label_b).factors.append((resolved, "b", op_b))
        cross_owners[resolved] = (comp_a, comp_b)

    factor_index: dict[tuple[Any, str], int | None] = {}
    for (component, label), entries in groups.items():
        local, factors = entries.local, entries.factors
        if not factors:
            assert local is not None
            resolved, value = local
            per[component][label] = value
            plan[resolved] = LocalEop(component=component, key=label)
            continue
        if local is None and len(factors) == 1:
            key, side, op = factors[0]
            per[component][label] = op
            factor_index[(key, side)] = None
            continue

        values = []
        if local is not None:
            resolved, value = local
            values = list(value) if isinstance(value, list) else [value]
            plan[resolved] = LocalEop(
                component=component, key=label, index=None if isinstance(value, list) else 0,
                count=len(values) if isinstance(value, list) else None,
            )
        for key, side, op in factors:
            factor_index[(key, side)] = len(values)
            values.append(op)
        per[component][label] = values

    for (label_a, label_b), (comp_a, comp_b) in cross_owners.items():
        key = (label_a, label_b)
        plan[key] = CrossEop(
            a=LocalEop(component=comp_a, key=label_a, index=factor_index[(key, "a")]),
            b=LocalEop(component=comp_b, key=label_b, index=factor_index[(key, "b")]),
        )
    return per, plan


def split_state_mapping(part: PartitionResult, mapping: Any) -> list[dict]:
    """Distribute a device-keyed state mapping over components."""
    per: list[dict] = [dict() for _ in part.components]
    for key, value in mapping.items():
        label = resolve_label(key)
        per[part.owner_of(label)][label] = value
    return per
