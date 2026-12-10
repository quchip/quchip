"""Look up the exposed ports of a weak-probe response, and give their reference-plane transfers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from quchip.engine.linear_response import try_build_weak_probe_problem
from quchip.utils.labeling import resolve_label


@dataclass(frozen=True)
class PortTransfers:
    """Reference-plane transfers of the selected ports at given probe frequencies."""

    chip: Any
    labels: tuple[str, ...]

    def __call__(self, frequencies: Any) -> tuple[Any, Any]:
        # The route does not depend on the probe frequencies, so the rebuilt problem exists.
        rebuilt_problem = try_build_weak_probe_problem(self.chip, frequencies, plane_labels=self.labels)
        assert rebuilt_problem is not None
        rebuilt = rebuilt_problem[0]
        indices = list(rebuilt.plane_indices)
        return rebuilt.outbound_transfer[:, indices], rebuilt.inbound_transfer[:, indices]


def resolve_exposure(chip: Any, value: Any) -> str:
    """Find an external network port by object or label."""
    label = resolve_label(value)
    network = chip.port_network
    if network is None:
        raise ValueError("VNA requires a chip with a PortNetwork.")
    available = [exposure.label for exposure in network.external_ports]
    if label not in available:
        raise ValueError(f"Unknown VNA port {label!r}. Available network ports: {available}.")
    return label
