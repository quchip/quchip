"""Sub-chips: a chip on some of the devices of another chip, with its calculation settings.

:func:`sub_chip` builds the chip that partitioned solves, local fits, reductions
and clones start from, and :func:`internal_couplings` picks the couplings
inside a set of devices. :func:`connected_components` groups labels along
edges.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable, Sequence

if TYPE_CHECKING:
    from quchip.chip.chip import Chip


def connected_components(labels: Sequence[str], edges: Iterable[tuple[str, str]]) -> list[list[str]]:
    """Union-find components, each in ``labels`` order, ordered by first member."""
    parent = {label: label for label in labels}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    groups: dict[str, list[str]] = {}
    for label in labels:
        groups.setdefault(find(label), []).append(label)
    return list(groups.values())


def internal_couplings(chip: "Chip", labels: Iterable[str]) -> list[Any]:
    """Return the couplings of ``chip`` whose two devices are both in ``labels``."""
    members = set(labels)
    return [c for c in chip.couplings if c.device_a_label in members and c.device_b_label in members]


def sub_chip(source: "Chip", devices: Sequence[Any], couplings: Iterable[Any], *, label: str | None,
             port_network: Any = None, effective_terms: Sequence[Any] = ()) -> "Chip":
    """Build a chip on ``devices`` with the calculation settings of ``source``.

    The new chip keeps the approximation, basis, backend choice, space policy
    and string-state order of ``source``. A per-device frame keeps the entries
    of ``devices``. Partitioned solves, local fits, reductions and clones each
    choose the couplings, port network, effective terms and control equipment.
    """
    from quchip.chip.chip import Chip as _Chip
    from quchip.chip.states import copy_state_configuration
    from quchip.utils.values import copy_value

    kept = {device.label for device in devices}
    frame: Any = (
        {key: value for key, value in source.frame.items() if key in kept}
        if isinstance(source.frame, dict) else source.frame
    )
    chip = _Chip(
        devices=list(devices),
        couplings=list(couplings) or None,
        label=label,
        frame=copy_value(frame),
        approximation=source.approximation,
        basis=source.basis,
        backend=source._backend,
        port_network=port_network,
        effective_terms=effective_terms,
        space=source.space,
    )
    copy_state_configuration(source, chip)
    return chip
