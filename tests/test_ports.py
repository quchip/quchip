"""Physical microwave ports and internal/external loss ownership."""

from __future__ import annotations

import numpy as np
import pytest

from quchip import Chip, CollapseChannel, Port, PortNetwork, Resonator


def test_in_place_port_operator_mutation_invalidates_resolution_cache() -> None:
    """Mutating a public dense port operator cannot return stale resolved physics."""
    resonator = Resonator(freq=6.0, levels=2, label="r")
    operator = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    chip = Chip(
        [resonator],
        port_network=PortNetwork.from_ports(
            [Port(resonator, rate=0.02, operator=operator, label="p")]
        ),
    )
    first = chip.resolve(frame="lab")

    operator[0, 1] = 0.5
    second = chip.resolve(frame="lab")

    assert second is not first
    port_term = next(term for term in second.collapse_terms if term.source == "p")
    np.testing.assert_allclose(port_term.operator.to_dense(), operator)


def test_port_collapse_ownership_does_not_depend_on_display_labels() -> None:
    """A same-labelled component channel cannot hide the port's own collapse term."""

    class CollidingResonator(Resonator):
        def dissipation(self, op, p):
            return super().dissipation(op, p) + (
                CollapseChannel(op.a, 0.01, "external_coupling"),
            )

    resonator = CollidingResonator(freq=6.0, levels=3, label="shared")
    port = Port(resonator, rate=0.02, label="shared")

    resolved = Chip(
        [resonator],
        port_network=PortNetwork.from_ports([port]),
    ).resolve(frame="lab")

    assert len(resolved.collapse_terms) == 2
    assert resolved.slh.external_channels[0].collapse_term.rate == pytest.approx(0.02)
