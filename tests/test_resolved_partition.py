"""Resolved Hamiltonian bands and shared field networks determine the partition."""

from __future__ import annotations

import numpy as np
import pytest

from quchip import Chip, Coupling, Exact, PortNetwork, RWA, Resonator


def test_coupling_dropped_by_rwa_does_not_connect_resolved_partitions() -> None:
    """A sideband removed by RWA leaves two independent modes."""
    def pair(approximation):
        first = Resonator(freq=5.0, levels=2, label="a")
        second = Resonator(freq=5.4, levels=2, label="b")
        sideband = Coupling(
            first, second, g=0.02, label="sideband",
            op_a=lambda device: device.lowering_operator() + device.raising_operator(),
            op_b=lambda device: device.number_operator(),
        )
        return Chip([first, second], [sideband], approximation=approximation)

    rwa_chip, exact_chip = pair(RWA()), pair(Exact())
    with pytest.warns(UserWarning, match="vanishes entirely"):
        rwa_resolved = rwa_chip.resolve()
    assert rwa_resolved.dynamical_supports == ()
    assert len(rwa_chip.partition()) == 2
    assert exact_chip.resolve().dynamical_supports == (("a", "b"),)
    assert exact_chip.partition().is_trivial


def test_partition_stays_joint_when_a_field_subgraph_spans_groups() -> None:
    """A passive rotation mixing two groups' fields keeps one solve, with the reason recorded."""
    first = Resonator(freq=5.0, levels=2, label="a")
    second = Resonator(freq=5.4, levels=2, label="b")
    network = PortNetwork(scattering=np.asarray([[0.0, 1.0], [1.0, 0.0]]), label="swap")
    network.port("a_port", target=first, rate=0.02)
    network.port("b_port", target=second, rate=0.03)
    chip = Chip([first, second], port_network=network)

    assert chip.resolve().dynamical_supports == ()
    partition = chip.partition()
    assert partition.is_trivial
    assert "different device groups" in partition.notes[0]
