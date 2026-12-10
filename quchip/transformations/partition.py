"""Exact subsystem partitioning into connected components of a chip's independence graph.

Two device labels share a component when *any* structural object couples them.
Such an object is a coupling edge, classical drive crosstalk between their
lines, or the captured maps of one effective contribution, which can mix the
devices they act on. All decisions use only labels and object presence, never
parameter values, which can be JAX tracers.

The independence graph only recognizes line-mixing as ``Crosstalk`` entries. It
does not see a user-defined :class:`~quchip.control.signal.SignalTransform`
that mixes drive lines in another way. Such mixing must be expressed as
``Crosstalk`` so the affected devices land in one component.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from quchip.chip.effective import lineage_labels
from quchip.chip.partition import connected_components, internal_couplings, sub_chip
from quchip.utils.labeling import resolve_label

if TYPE_CHECKING:
    from quchip.chip.chip import Chip
    from quchip.control.signal import SignalTransform


def line_device_labels(chip: "Chip", line: Any) -> tuple[str, ...]:
    """Device labels a control line acts on (edge lines resolve to both endpoints)."""
    from quchip.control.drive import CouplingDrive

    target = line.target_label
    if target is None:
        return ()
    if isinstance(line, CouplingDrive):
        coupling = chip.coupling_map[target]
        return (coupling.device_a_label, coupling.device_b_label)
    return (target,)


def independence_edges(chip: "Chip", resolved: Any | None = None) -> list[tuple[str, str]]:
    """Label pairs that must share one solve.

    A clique over N labels is emitted as an (N-1)-edge star, giving identical
    connected components with fewer edges.
    """
    resolved = chip._resolve() if resolved is None else resolved
    supports = list(resolved.dynamical_supports)
    # A captured map can mix the devices it acts on even when no term couples
    # them, so its contribution and those devices stay in one solve.
    for terms in chip.effective_terms:
        if terms.projection is not None:
            reach = set(terms.labels) | lineage_labels(terms.projection)
            supports.append(tuple(device.label for device in chip.devices if device.label in reach))
    edges: list[tuple[str, str]] = []
    for support in supports:
        edges.extend((support[0], other) for other in support[1:])
    equipment = chip.control_equipment
    if equipment is not None:
        line_devices = {line.label: line_device_labels(chip, line) for line in equipment.lines}
        for xt in chip.crosstalks:
            for a in line_devices.get(xt.source, ()):
                for b in line_devices.get(xt.victim, ()):
                    edges.append((a, b))
    return edges


@dataclass(frozen=True)
class PartitionComponent:
    """One independent block: its device labels (chip order) and its solve-ready sub-chip."""

    labels: tuple[str, ...]
    chip: "Chip"


@dataclass(frozen=True)
class PartitionResult:
    """Connected components of a chip's independence graph, as solve-ready sub-chips.

    ``chip_order`` is the parent chip's original device-label order (its
    ``chip.devices`` order). It is *not* the concatenation of the
    ``components`` labels, which follows connected-component discovery order.
    The two can interleave differently when the chip's device order does not
    already group each component's members together. Anything that reconstructs
    a joint state from the per-component pieces (for example
    :class:`~quchip.results.partitioned.PartitionedSimulationResult`) must
    permute into ``chip_order`` to match the joint solve.
    """

    components: tuple[PartitionComponent, ...]
    chip_order: tuple[str, ...]
    notes: tuple[str, ...] = ()
    _owner: dict = field(default_factory=dict, repr=False, init=False)

    def __post_init__(self) -> None:
        for i, comp in enumerate(self.components):
            for label in comp.labels:
                self._owner[label] = i

    @property
    def is_trivial(self) -> bool:
        return len(self.components) == 1

    def owner_of(self, device: Any) -> int:
        label = resolve_label(device)
        if label not in self._owner:
            raise ValueError(f"Device '{label}' is not in this partition. Known: {sorted(self._owner)}")
        return self._owner[label]

    def __len__(self) -> int:
        return len(self.components)

    def __iter__(self):
        return iter(self.components)


def _split_network(chip: "Chip", groups: list[list[str]]) -> list[Any]:
    """Restrict the chip's field network to each device group, or explain why that changes the physics."""
    network = chip.port_network
    if network is None:
        return [None] * len(groups)
    per_group: list[Any] = []
    covered: set[str] = set()
    for group in groups:
        members = set(group)
        labels = [port.label for port in network.ports if set(port.resolve_targets(chip)).issubset(members)]
        if not labels:
            per_group.append(None)
            continue
        try:
            restricted = network.restrict(labels)
        except ValueError as error:
            raise ValueError(f"{error} Those ports belong to different device groups") from error
        covered.update(component.label for component in restricted.components)
        per_group.append(restricted)
    leftover = sorted({component.label for component in network.components} - covered)
    if leftover:
        raise ValueError(
            f"PortNetwork components {leftover} are not reachable from one device group's ports; "
            "restricting the field network would change the SLH dynamics"
        )
    return per_group


def _transform_drive_labels(transform: "SignalTransform") -> tuple[str, ...]:
    """Drive labels a signal transform references."""
    return transform.referenced_lines()


def _distribute_control_lines(
    clone: "Chip", groups: list[list[str]], owner: dict[str, int]
) -> tuple[list[list[Any]], list[str]]:
    """Bucket each control line by its target device's owning group; note lines with no target."""
    lines_per: list[list[Any]] = [[] for _ in groups]
    notes: list[str] = []
    equipment = clone.control_equipment
    if equipment is None:
        return lines_per, notes
    for line in equipment.lines:
        target_labels = line_device_labels(clone, line)
        if not target_labels:
            notes.append(f"control line '{line.label}' has no target; dropped from the partition")
            continue
        lines_per[owner[target_labels[0]]].append(line)
    return lines_per, notes


def build_component_chip(
    chip: "Chip", clone: "Chip", index: int, group: list[str], lines: list[Any], network: Any
) -> "Chip":
    """Assemble one component's solve-ready sub-chip: its devices, internal couplings, frame, equipment."""
    from quchip.control.equipment import ControlEquipment

    member_set = set(group)
    sub = sub_chip(
        clone, [clone[label] for label in group], internal_couplings(clone, member_set),
        label=f"{chip.label}[{index}]" if chip.label else None, port_network=network,
        effective_terms=[terms for terms in clone.effective_terms if set(terms.labels) <= member_set],
    )
    equipment = clone.control_equipment
    if equipment is not None and lines:
        line_labels = {ln.label for ln in lines}
        chain = [
            t for t in equipment.signal_chain
            if all(lbl in line_labels for lbl in _transform_drive_labels(t))
        ]
        sub.connect(ControlEquipment(lines=lines, signal_chain=chain).copy(sub.device_map, sub.coupling_map))
    return sub


def partition_chip(
    chip: "Chip",
    *,
    resolved: Any | None = None,
    extra_supports: tuple[tuple[str, ...], ...] = (),
    clone_trivial: bool = True,
) -> PartitionResult:
    """Split a chip into independent sub-chips along its independence graph.

    Exact: the joint solve of the original chip factorizes as the tensor
    product of the component solves. Public results contain independent models
    even with one component.
    """
    # Internal dispatch can reuse a trivial component when it will immediately
    # return to the joint solve.

    labels = [d.label for d in chip.devices]
    chip_order = tuple(labels)
    resolved = chip._resolve() if resolved is None else resolved
    edges = independence_edges(chip, resolved)
    for support in extra_supports:
        edges.extend((support[0], other) for other in support[1:])
    groups = connected_components(labels, edges)
    if len(groups) == 1:
        return PartitionResult(
            components=(PartitionComponent(labels=chip_order, chip=chip.clone() if clone_trivial else chip),),
            chip_order=chip_order,
        )
    try:
        networks = _split_network(chip, groups)
    except ValueError as error:
        return PartitionResult(
            components=(PartitionComponent(labels=chip_order, chip=chip.clone() if clone_trivial else chip),),
            chip_order=chip_order,
            notes=(f"Kept a joint solve because {error}.",),
        )

    clone = chip.clone()
    owner: dict[str, int] = {}
    for i, group in enumerate(groups):
        for label in group:
            owner[label] = i

    lines_per, notes = _distribute_control_lines(clone, groups, owner)
    components = tuple(
        PartitionComponent(
            labels=tuple(group), chip=build_component_chip(chip, clone, i, group, lines_per[i], networks[i])
        )
        for i, group in enumerate(groups)
    )

    return PartitionResult(components=components, chip_order=chip_order, notes=tuple(notes))
