"""Visualization coverage: the chip graph, the port network and the expectation traces, with review regressions."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

import quchip as qc
from quchip.results import SimulationResult
from quchip.viz.chip import _collect_topology, _coupling_node_id, _device_node_id, _drive_node_id

pytestmark = pytest.mark.viz


@pytest.fixture
def correlator_result() -> SimulationResult:
    """A free-evolution 2-qubit result whose e_ops include a tuple-keyed ZZ correlator.

    The initial state is an uncorrelated product state with q0 fixed in
    |0> (``<Z_q0> = +1``) and q1 in an equal superposition
    (``<Z_q1> = 0``), so ``<Z_q0> != <Z_q0 Z_q1>`` already at ``t=0``,
    independent of subsequent dynamics.
    """
    q0 = qc.DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=2, label="q0")
    q1 = qc.DuffingTransmon(freq=5.3, anharmonicity=-0.25, levels=2, label="q1")
    coupling = qc.Capacitive(q0, q1, g=0.01, label="qq")
    chip = qc.Chip([q0, q1], couplings=[coupling], frame="rotating")
    e_ops = chip.e_ops(q0="Z", q1="Z", correlators={("q0", "q1"): ("Z", "Z")})
    initial_state = chip.superposition({q0: 0, q1: 0}, {q0: 0, q1: 1})
    return qc.simulate(
        chip, [], np.linspace(0.0, 10.0, 11), initial_state=initial_state, e_ops=e_ops,
        )


def test_plot_graph_can_show_dressed_values(tmp_path: Path) -> None:
    """The dressed graph labels device frequencies and full-pull cross-Kerr values."""
    q = qc.DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = qc.Resonator(freq=7.0, levels=4, label="r")
    chip = qc.Chip([q, r], [qc.Capacitive(q, r, g=0.05, label="qr")])

    path = chip.plot_graph(str(tmp_path / "dressed.html"), values="dressed")
    content = Path(path).read_text()

    assert f"f01={float(chip.freq(q)):.6f} GHz" in content
    assert f"K={float(chip.kerr_matrix()[q, r]):.3g} GHz" in content
    assert "g=0.05 GHz" not in content


def test_plot_graph_can_show_bare_and_dressed_values(tmp_path: Path) -> None:
    """The combined view retains declared values alongside dressed observables."""
    q = qc.DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = qc.Resonator(freq=7.0, levels=4, label="r")
    chip = qc.Chip([q, r], [qc.Capacitive(q, r, g=0.05, label="qr")])

    path = chip.plot_graph(str(tmp_path / "both.html"), values="both")
    content = Path(path).read_text()

    assert "bare=5.000 GHz" in content
    assert f"f01={float(chip.freq(q)):.6f} GHz" in content
    assert "g=0.05 GHz" in content
    assert f"K={float(chip.kerr_matrix()[q, r]):.3g} GHz" in content


def test_collect_topology_represents_coupling_as_junction_node() -> None:
    """Every coupling gets its own namespaced junction node splitting the device-device edge."""
    q0 = qc.DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = qc.DuffingTransmon(freq=5.3, anharmonicity=-0.25, levels=3, label="q1")
    coupling = qc.TunableCapacitive(q0, q1, g_0=0.01, label="tc")
    chip = qc.Chip([q0, q1], couplings=[coupling])

    nodes, edges = _collect_topology(chip)

    junction_id = _coupling_node_id("tc")
    assert junction_id in nodes
    assert nodes[junction_id]["kind"] == "coupling"
    assert nodes[_device_node_id("q0")]["label"] == "q0\n5.000 GHz"
    assert "g=0.01 GHz" in nodes[junction_id]["label"]
    assert "f01=" not in nodes[_device_node_id("q0")]["label"]
    assert "K=" not in nodes[junction_id]["label"]
    edge_pairs = {(start, end) for start, end, _data in edges}
    assert (_device_node_id("q0"), junction_id) in edge_pairs
    assert (junction_id, _device_node_id("q1")) in edge_pairs


def test_collect_topology_attaches_edge_pump_to_coupling_junction() -> None:
    """A ParametricDrive (edge pump) attaches to its coupling's junction node, not a device."""
    q0 = qc.DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = qc.DuffingTransmon(freq=5.3, anharmonicity=-0.25, levels=3, label="q1")
    coupling = qc.TunableCapacitive(q0, q1, g_0=0.01, label="tc")
    chip = qc.Chip([q0, q1], couplings=[coupling])
    chip.wire(qc.ParametricDrive(coupling, label="pump"))

    nodes, edges = _collect_topology(chip)

    drive_id = _drive_node_id("pump")
    junction_id = _coupling_node_id("tc")
    assert drive_id in nodes
    assert (drive_id, junction_id) in {(start, end) for start, end, _data in edges}
    assert None not in nodes
    assert not any(start is None or end is None for start, end, _data in edges)


def test_collect_topology_excludes_edge_pump_when_couplings_excluded() -> None:
    """Excluding couplings from the render also drops their dependent edge-pump controls."""
    q0 = qc.DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = qc.DuffingTransmon(freq=5.3, anharmonicity=-0.25, levels=3, label="q1")
    coupling = qc.TunableCapacitive(q0, q1, g_0=0.01, label="tc")
    chip = qc.Chip([q0, q1], couplings=[coupling])
    chip.wire(qc.ParametricDrive(coupling, label="pump"))

    nodes, _edges = _collect_topology(chip, exclude={"coupling"})

    assert _coupling_node_id("tc") not in nodes
    assert _drive_node_id("pump") not in nodes


def test_collect_topology_crosstalk_never_resurrects_an_omitted_edge_pump() -> None:
    """A crosstalk edge onto an omitted edge pump is dropped rather than recreating the pump node."""
    q0 = qc.DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = qc.DuffingTransmon(freq=5.3, anharmonicity=-0.25, levels=3, label="q1")
    coupling = qc.TunableCapacitive(q0, q1, g_0=0.01, label="tc")
    chip = qc.Chip([q0, q1], couplings=[coupling])
    drive = qc.ChargeDrive(target=q0, label="d0")
    pump = qc.ParametricDrive(coupling, label="pump")
    chip.connect(qc.ControlEquipment(
        lines=[drive, pump],
        signal_chain=[qc.Crosstalk(source="pump", victim="d0", beta=0.1, theta=0.0, delay=0.0)],
    ))

    nodes, edges = _collect_topology(chip, exclude={"coupling"})

    pump_id = _drive_node_id("pump")
    assert pump_id not in nodes
    assert not any(pump_id in (start, end) for start, end, _data in edges)
    assert _drive_node_id("d0") in nodes


def test_plot_expectation_correlator_key_not_misread_as_index_selector(correlator_result: SimulationResult) -> None:
    """The correlator trace, not q0's single-device trace, is what gets plotted for the tuple key."""
    fig = qc.plot_expectation(correlator_result, keys=[("q0", "q1")])
    correlator_values = np.real(np.asarray(correlator_result.observable_traces[("q0", "q1")].values))
    q0_values = np.real(np.asarray(correlator_result.observable_traces["q0"].values))
    plotted = fig.axes[0].lines[0].get_ydata()
    np.testing.assert_allclose(plotted, correlator_values)
    assert not np.allclose(plotted, q0_values)
    plt.close(fig)


def _fridge_chip() -> tuple[qc.Chip, qc.PortNetwork]:
    resonator = qc.Resonator(freq=6.0, levels=4, label="r")
    network = qc.PortNetwork(label="fridge")
    port = network.port("coupler", target=resonator, rate=0.04)
    circulator = network.circulator("circ")
    isolator = network.isolator("iso")
    loss = network.attenuator("cold_loss", eta=0.1)
    cable = network.delay("cable", duration=3.2)
    hemt = network.amplifier("hemt", gain=100.0, added_noise=2.0)
    network.link(loss, circulator.port(1))
    network.link(port, circulator.port(2))
    network.link(circulator.port(3), isolator, cable, hemt)
    network.expose("drive", at=loss.port(1))
    network.expose("readout", at=hemt.port(2))
    return qc.Chip([resonator], port_network=network), network


def test_plot_port_network_draws_every_component_and_plane() -> None:
    chip, network = _fridge_chip()

    fig = qc.viz.plot_port_network(chip)
    texts = {text.get_text() for text in fig.findobj(matplotlib.text.Text)}

    assert isinstance(fig, Figure)
    assert {"coupler", "circ", "iso", "cold_loss", "cable", "hemt", "drive", "readout"} <= texts
    assert any("port -> r" in text for text in texts)
    assert {"load", "vacuum_1", "vacuum_2"} <= texts
    assert any("3.2" in text for text in texts)

    quiet = qc.viz.plot_port_network(network, show_hidden=False)
    quiet_texts = {text.get_text() for text in quiet.findobj(matplotlib.text.Text)}
    assert not ({"load", "vacuum_1", "vacuum_2"} & quiet_texts)

    _, ax = plt.subplots()
    assert qc.viz.plot_port_network(chip, ax=ax) is ax.figure
    plt.close("all")


def test_plot_port_network_draws_asymmetric_planes_with_two_arrows() -> None:
    """A plane exposed with separate input and output terminals gets one arrow per leg."""
    resonator = qc.Resonator(freq=6.0, levels=4, label="r")
    network = qc.PortNetwork(label="line")
    port = network.port("p", target=resonator, rate=0.02)
    circ = network.circulator("circ")
    pad = network.attenuator("pad", eta=0.5)
    network.link(port, circ.port(2))
    network.link(pad, circ.port(1))
    network.expose("through", input=pad.port(1).input, output=circ.port(3).output)
    fig = qc.viz.plot_port_network(network)
    arrows = [a for a in fig.findobj(matplotlib.text.Annotation) if a.arrow_patch is not None]
    styles = sorted(type(a.arrow_patch.get_arrowstyle()).__name__ for a in arrows)
    assert styles.count("CurveB") == 2
    assert styles.count("CurveAB") == 2

    same_component = qc.PortNetwork(label="one")
    circ = same_component.circulator("circ")
    same_component.link(same_component.port("p", target=resonator, rate=0.02), circ.port(2))
    same_component.expose("split", input=circ.port(1).input, output=circ.port(3).output)
    fig = qc.viz.plot_port_network(same_component)
    arrows = [a for a in fig.findobj(matplotlib.text.Annotation) if a.arrow_patch is not None]
    assert sorted(type(a.arrow_patch.get_arrowstyle()).__name__ for a in arrows) == ["CurveAB", "CurveB", "CurveB"]
