"""Explicit numerical choices preserve requested physics and reject silent omissions."""

import numpy as np
import pytest

from quchip import Chip, DuffingTransmon, QuantumSequence
from quchip.dynamics.solve import solve_problem


def _sequence(backend="qutip", *, noisy=False):
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=2, label="q", T1=20.0 if noisy else None)
    return QuantumSequence(Chip([q], frame="rotating", backend=backend))


@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_explicit_schrodinger_solver_cannot_discard_dissipation(backend):
    """Selecting ket evolution explicitly must not silently remove declared decay."""
    problem = _sequence(backend, noisy=True).build_problem([0.0, 1.0], solver="sesolve")
    with pytest.raises(ValueError, match="dissipation"):
        solve_problem(problem)


def test_dissipation_exclusion_retains_network_hamiltonian():
    """Excluding jumps leaves series-composition Hamiltonian terms exactly intact."""
    from quchip import PortNetwork, Resonator

    first, second = Resonator(freq=5.0, levels=2, label="a"), Resonator(freq=5.0, levels=2, label="b")
    network = PortNetwork(label="line")
    a = network.port("a_port", target=first, rate=0.04)
    b = network.port("b_port", target=second, rate=0.09)
    network.cascade(a, b)
    network.expose("feedline", input=a.input, output=b.output)
    seq = QuantumSequence(Chip([first, second], port_network=network, frame="lab"))
    normal = seq.build_problem([0.0, 1.0])
    closed = seq.build_problem([0.0, 1.0], dissipation=False)
    assert any(term.origin == "network" for term in closed.engine_result.static_terms)
    np.testing.assert_allclose(
        closed.engine_result.hamiltonian().matrix(), normal.engine_result.hamiltonian().matrix(), atol=1e-12,
    )
    assert normal.engine_result.collapse_terms
    assert closed.engine_result.collapse_terms == ()
    assert any(term.source == "feedline" for term in normal.engine_result.collapse_terms)


def test_partitioned_simulation_propagates_dissipation_choice():
    """Independent component solves cannot accidentally re-enable requested exclusions."""
    devices = [DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=2, label=label, T1=20.0) for label in ("a", "b")]
    seq = QuantumSequence(Chip(devices, frame="rotating"))
    result = seq.simulate(tlist=[0.0, 1.0], initial_state={"a": 1, "b": 1}, dissipation=False)
    assert result.dissipation is False
    for component in result.components:
        assert component.dissipation is False
    for device in devices:
        np.testing.assert_allclose(result.population(device, 1), 1.0, atol=1e-8)
