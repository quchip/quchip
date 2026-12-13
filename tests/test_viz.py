"""Visualization coverage: the chip graph, the port network and the expectation traces, with review regressions."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

import quchip as qc
from quchip.results import SimulationResult
from quchip.viz.chip import _collect_topology, _drive_node_id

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
