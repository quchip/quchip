"""Explicit local approximation for fitted observables.

With ``evaluator="local"``, each target uses its device(s) and their directly
coupled neighbors. The approximation omits more distant devices and their
indirect effects. Hilbert-space limits do not select this approximation
automatically.
"""

from __future__ import annotations

from typing import Any

from quchip.chip import Chip, PortNetwork
from quchip.chip.partition import internal_couplings, sub_chip
from quchip.utils.labeling import resolve_label


def build_local_subsystem(chip: Chip, labels: tuple[str, ...]) -> Chip:
    """Build a reduced ``Chip`` that holds only the given device labels.

    A coupling is kept only if both endpoint labels are in ``labels``. The
    reduced chip inherits the basis, frame, RWA, and backend settings from the
    parent. Keeping all devices clones the full model. A port whose targets
    are all in ``labels`` is kept with its field subgraph, via
    :meth:`~quchip.chip.port_network.PortNetwork.restrict`.

    A chip with effective terms raises ``NotImplementedError``, and so does a
    network that cannot be cut at the subsystem without changing its
    interactions: a port that targets kept and discarded devices, or a kept
    port whose field subgraph or boundary scattering reaches a discarded port.
    Matrix-form boundary scattering raises unless the subsystem keeps all or
    none of its planes.
    """
    keep = set(labels)
    unknown = keep - chip.device_map.keys()
    if unknown:
        raise ValueError(f"Unknown local subsystem devices: {sorted(unknown)}")
    if keep == chip.device_map.keys():
        return chip.clone()
    if chip.effective_terms:
        raise NotImplementedError(
            "Local fit extraction cannot discard retained effective terms; evaluate the full chip."
        )
    devices = [device.copy() for device in chip.devices if device.label in keep]
    device_map = {device.label: device for device in devices}
    couplings = [coupling.copy(device_map) for coupling in internal_couplings(chip, keep)]
    return sub_chip(chip, devices, couplings, label=None, port_network=_local_port_network(chip, keep))


def _local_port_network(chip: Chip, keep: set[str]) -> PortNetwork | None:
    """Restrict the chip's network to the ports whose targets are all kept."""
    network = chip.port_network
    if network is None:
        return None
    ports = []
    for port in network.ports:
        targets = set(port.resolve_targets(chip))
        if targets <= keep:
            ports.append(port.label)
        elif targets & keep:
            raise NotImplementedError(
                f"Local fit extraction cannot keep port {port.label!r}, which also targets devices "
                f"outside {sorted(keep)}. Evaluate the full chip to retain its network interactions."
            )
    if not ports:
        return None
    try:
        return network.restrict(ports)
    except ValueError as error:
        raise NotImplementedError(
            f"Local fit extraction cannot cut the PortNetwork at {sorted(keep)}: {error} "
            "Evaluate the full chip to retain its network interactions."
        ) from error


def device_labels_for_local_eval(chip: Chip, label: Any) -> tuple[str, ...]:
    """Return the seed device(s) and every directly coupled neighbor.

    ``label`` can be a single device/label or a tuple of device/labels. All
    entries are normalized through
    :func:`~quchip.utils.labeling.resolve_label`. The returned tuple is sorted
    for determinism.
    """
    seeds = {resolve_label(part) for part in label} if isinstance(label, tuple) else {resolve_label(label)}
    labels = set(seeds)
    for coupling in chip.couplings:
        if coupling.device_a_label in seeds:
            labels.add(coupling.device_b_label)
        if coupling.device_b_label in seeds:
            labels.add(coupling.device_a_label)
    return tuple(sorted(labels))
