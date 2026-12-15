"""Composable SLH field boundaries and their resolved physics."""

from __future__ import annotations

from typing import Any

import json

import numpy as np
import pytest
from scipy import sparse

from quchip import Chip, ExcitationCutoff, PortNetwork, QuantumSequence, Resonator
from quchip.algebra.canonical import CanonicalOperator
from quchip.engine.ir import CollapseTerm, ResolvedSLH
from quchip.engine.network import _component_matrix, compiled_network, composed_slh, generated_hamiltonian


def _lowering(levels: int) -> np.ndarray:
    return np.diag(np.sqrt(np.arange(1, levels)), 1).astype(complex)


def test_attached_network_edits_update_future_calculations_and_parameter_paths() -> None:
    """Network authoring stays live while earlier resolved channels stay captured."""
    resonator = Resonator(freq=6.0, levels=3, label="r")
    network = PortNetwork(label="feedline")
    left = network.port("left", target=resonator, rate=0.01)
    chip = Chip([resonator])
    assert not chip.ports
    chip.connect_network(network)
    before = chip.resolve().slh
    clone = chip.clone()

    right = network.port("right", target=resonator, rate=0.04)

    assert chip.ports == (left, right)
    assert chip.port("right") is right
    assert chip.parameters["port.right.rate"] == 0.04
    assert chip.settings["ports"] == (("left", ("r",)), ("right", ("r",)))
    after = chip.resolve().slh
    assert [channel.key for channel in before.external_channels] == ["left"]
    assert [channel.key for channel in after.external_channels] == ["left", "right"]
    np.testing.assert_allclose(after.L[1].to_dense(), np.sqrt(0.04) * _lowering(3))
    assert [port.label for port in clone.ports] == ["left"]

    rebound = chip.with_params({"port.right.rate": 0.09})
    assert rebound.port("right").rate == 0.09
    assert right.rate == 0.04
    assert Chip.from_dict(chip.to_dict()).parameters["port.right.rate"] == 0.04
    assert chip.disconnect_network() is network
    assert chip.ports == ()


def test_direct_scattering_mapping_uses_output_input_order() -> None:
    """Scattering mappings use the documented output-input key order."""
    resonator = Resonator(freq=6.0, levels=3, label="r")
    network = PortNetwork(label="feedline", scattering={("right", "left"): 1.0, ("left", "right"): 1.0})
    network.port("left", target=resonator, rate=0.01)
    network.port("right", target=resonator, rate=0.04)

    resolved = Chip([resonator], port_network=network).resolve().slh

    np.testing.assert_allclose(compiled_network(network).scattering, [[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_allclose(resolved.S, [[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_allclose(resolved.L[0].to_dense(), np.sqrt(0.04) * _lowering(3))
    np.testing.assert_allclose(resolved.L[1].to_dense(), np.sqrt(0.01) * _lowering(3))


def test_concrete_nonunitary_scattering_is_rejected() -> None:
    """A concrete scalar scattering boundary must be unitary."""
    resonator = Resonator(freq=6.0, levels=2, label="r")
    network = PortNetwork(scattering=[[0.9]], label="lossy")
    network.port("readout", target=resonator, rate=0.01)

    with pytest.raises(ValueError, match="unitary"):
        Chip([resonator], port_network=network).resolve()


def test_delay_section_after_a_circulator_decorates_only_the_reached_legs() -> None:
    """Reference sections apply per propagation path; interior sections are rejected."""
    resonator = Resonator(freq=6.0, levels=2, label="r")
    network = PortNetwork(label="fridge")
    port = network.port("chip_port", target=resonator, rate=0.04)
    circulator = network.circulator("circ")
    line = network.delay("line", duration=1.5)
    network.link(port, circulator.port(2))
    network.link(circulator.port(3), line)
    network.expose("drive", at=circulator.port(1))
    network.expose("readout", at=line.port(2))
    chip = Chip([resonator], port_network=network)

    resolved = chip.resolve().slh
    drive_plane, readout_plane = (channel.reference for channel in resolved.external_channels)

    assert drive_plane.inbound == () and drive_plane.outbound == ()
    assert [element.label for element in readout_plane.inbound] == ["line"]
    assert [element.label for element in readout_plane.outbound] == ["line"]
    rebound = chip.with_params({"network.component.line.duration": 2.5}).resolve().slh
    assert rebound.external_channels[1].reference.outbound[0].duration == 2.5


def test_attenuator_is_a_reciprocal_two_sided_vacuum_dilation() -> None:
    """A linked attenuator attenuates both directions through hidden vacuum channels."""
    resonator = Resonator(freq=6.0, levels=2, label="r")
    network = PortNetwork(label="line")
    port = network.port("chip_port", target=resonator, rate=0.04)
    loss = network.attenuator("cold_loss", eta=0.64)
    network.link(port, loss)
    network.expose("readout", at=loss.port(2))

    resolved = Chip([resonator], port_network=network).resolve().slh
    coupling = np.sqrt(0.04) * _lowering(2)

    assert [channel.key for channel in resolved.channels] == [
        "readout",
        "hidden.cold_loss.vacuum_1",
        "hidden.cold_loss.vacuum_2",
    ]
    assert [channel.accessibility for channel in resolved.channels] == ["exposed", "hidden", "hidden"]
    np.testing.assert_allclose(resolved.S, [[0.64, 0.6, 0.48], [-0.48, 0.8, -0.36], [-0.6, 0.0, 0.8]])
    np.testing.assert_allclose(resolved.L[0].to_dense(), 0.8 * coupling)
    np.testing.assert_allclose(resolved.L[1].to_dense(), -0.6 * coupling)
    np.testing.assert_allclose(resolved.L[2].to_dense(), 0.0 * coupling)
    dissipative_strength = sum(
        operator.to_dense().conj().T @ operator.to_dense() for operator in resolved.L
    )
    np.testing.assert_allclose(dissipative_strength, coupling.conj().T @ coupling)


def test_scattering_entries_are_bindable_network_parameters() -> None:
    """Scattering entries rebind through stable parameter paths."""
    resonator = Resonator(freq=6.0, levels=2, label="r")
    network = PortNetwork(label="line", scattering={("readout", "readout"): 1.0})
    network.port("chip_port", target=resonator, rate=0.04)
    network.expose("readout", at=network.ports[0])
    chip = Chip([resonator], port_network=network)

    rebound = chip.with_params({"network.scattering.readout.readout": -1.0})

    np.testing.assert_allclose(rebound.resolve().slh.S, [[-1.0]])
    np.testing.assert_allclose(chip.resolve().slh.S, [[1.0]])


def test_every_builtin_component_round_trips_as_kind_and_parameters() -> None:
    """Serialized networks rebuild built-in components from their factory kind and parameters."""
    resonator = Resonator(freq=6.0, levels=2, label="r")
    network = PortNetwork(label="fridge")
    port = network.port("chip_port", target=resonator, rate=0.04)
    circ = network.circulator("circ", ports=4)
    iso = network.isolator("iso")
    loss = network.attenuator("loss", eta=0.25)
    splitter = network.beam_splitter("split", eta=0.3)
    hybrid = network.hybrid90("hyb")
    swap = network.permutation("swap", order=[1, 0])
    phase = network.phase_shift("phase", phase=0.4)
    through = network.through("thru")
    custom = network.component("custom", scattering=[[0.0, 1j], [1j, 0.0]], terminals=("a", "b"))
    cable = network.delay("cable", duration=1.5)
    hemt = network.amplifier("hemt", gain=50.0, added_noise=1.0)
    network.link(port, circ.port(2))
    network.link(circ.port(3), iso, loss, cable, hemt)
    network.expose("readout", at=hemt.port(2))
    network.expose("drive", at=circ.port(1))
    network.expose("spare", at=circ.port(4))
    network.cascade(splitter.output_terminal("left"), phase, through, hybrid.input_terminal("left"))
    network.cascade(splitter.output_terminal("right"), swap.input_terminal("0"))
    network.cascade(hybrid.output_terminal("left"), custom.input_terminal("a"))
    network.cascade(swap.output_terminal("0"), custom.input_terminal("b"))
    network.expose("aux_a", input=splitter.input_terminal("left"), output=custom.output_terminal("a"))
    network.expose("aux_b", input=splitter.input_terminal("right"), output=custom.output_terminal("b"))
    network.expose("hyb_side", input=hybrid.input_terminal("right"), output=hybrid.output_terminal("right"))
    network.expose("swap_side", input=swap.input_terminal("1"), output=swap.output_terminal("1"))
    chip = Chip([resonator], port_network=network)

    payload = json.loads(json.dumps(chip.to_dict()))
    restored = Chip.from_dict(payload)

    kinds = {item["label"]: item for item in payload["port_network"]["components"]}
    assert kinds["circ"] == {"label": "circ", "kind": "circulator", "parameters": {"ports": 4}}
    assert kinds["swap"]["parameters"] == {"order": [1, 0]}
    assert kinds["custom"]["kind"] == "scattering" and kinds["custom"]["terminals"] == ["a", "b"]
    assert restored.port_network is not None
    assert restored.port_network.to_dict() == chip.port_network.to_dict()
    original, rebuilt = chip.resolve().slh, restored.resolve().slh
    np.testing.assert_allclose(rebuilt.S, original.S)
    assert [c.key for c in rebuilt.channels] == [c.key for c in original.channels]
    assert restored.parameters == chip.parameters
    assert "component.circ.ports" not in network.parameters
    assert "component.swap.order" not in network.parameters
    with pytest.raises(TypeError, match="kind"):
        PortNetwork.from_dict({"components": [{"label": "x", "kind": "warp_drive", "parameters": {}}]})
    with pytest.raises(TypeError, match="no kind"):
        PortNetwork.from_dict({"components": [{"label": "x", "parameters": {}}]})


def _open_system(network: PortNetwork, chip: Chip) -> tuple[Any, dict[str, str]]:
    """Every core terminal as one channel of an unconnected SLH triple (ports carry L, components none).

    ``network`` must have no connections so every port resolves to its own exposed channel.
    """
    from quchip.engine import concatenate
    from quchip.engine.ir import CollapseTerm, HamiltonianProgram, ResolvedSLH, SLHChannel

    resolved_ports = {channel.key: channel for channel in chip.resolve().slh.external_channels}
    zero = next(iter(resolved_ports.values())).coupling.scaled(0.0)
    systems = []
    for component in network.components:
        matrix = _component_matrix(network, component)
        size = len(component.output_names)
        channels = []
        for index, name in enumerate(component.output_names):
            key = f"{component.label}.{name}"
            local = component._local_ports[index]
            coupling = zero if local is None else resolved_ports[local.label].coupling
            collapse = CollapseTerm(operator=coupling, rate=1.0, source=key, channel="port", frame_frequency=None)
            channels.append(SLHChannel(key=key, accessibility="exposed", collapse=collapse, coupling_operator=coupling))
        systems.append(
            ResolvedSLH(
                scattering=np.asarray(matrix, dtype=complex),
                hamiltonian=HamiltonianProgram(),
                channels=tuple(channels),
                support=np.ones((size, size), dtype=bool),
            )
        )
    return concatenate(*systems), {}


def _close_connections(network: PortNetwork, system: Any) -> Any:
    """Close every connection with feedback_reduce, following the merged channel keys it creates."""
    from quchip.engine import feedback_reduce

    current_input = {channel.key: channel.key for channel in system.channels}
    current_output = dict(current_input)
    for input_key, output_key in network._connections.items():
        source = current_output[".".join(output_key)]
        sink = current_input[".".join(input_key)]
        system = feedback_reduce(system, output=source, input=sink)
        merged = f"{source}->{sink}"
        for terminal, key in current_input.items():
            if key == source:
                current_input[terminal] = merged
        for terminal, key in current_output.items():
            if key == sink:
                current_output[terminal] = merged
    return system


def test_feedback_loop_matches_gough_james_reduction() -> None:
    """A lossy ring through a beam splitter compiles to the algebraic feedback reduction."""

    first = Resonator(freq=5.0, levels=3, label="a")
    second = Resonator(freq=5.0, levels=3, label="b")
    network = PortNetwork(label="ring")
    port_a = network.port("pa", target=first, rate=0.04)
    port_b = network.port("pb", target=second, rate=0.09)
    splitter = network.beam_splitter("bs", eta=0.36)
    phase = network.phase_shift("phi", phase=0.7)
    network.cascade(port_a, splitter.input_terminal("left"))
    network.cascade(splitter.output_terminal("left"), port_b, phase, splitter.input_terminal("right"))
    network.expose("ring", input=port_a.input, output=splitter.output_terminal("right"))
    compiled = Chip([first, second], port_network=network).resolve().slh

    bare = PortNetwork(label="bare")
    bare.port("pa", target=Resonator(freq=5.0, levels=3, label="a"), rate=0.04)
    bare.port("pb", target=Resonator(freq=5.0, levels=3, label="b"), rate=0.09)
    open_chip = Chip(list(device for port in bare.ports for device in port._targets), port_network=bare)
    oracle = _close_connections(network, _open_system(network, open_chip)[0])

    assert [channel.key for channel in compiled.channels] == ["ring"]
    np.testing.assert_allclose(compiled.S, oracle.S, atol=1e-12)
    np.testing.assert_allclose(compiled.L[0].to_dense(), oracle.L[0].to_dense(), atol=1e-12)
    compiled_h = sum(term.operator.to_dense() for term in compiled.H.static_terms if term.origin == "network")
    oracle_h = sum(term.operator.to_dense() for term in oracle.H.static_terms if term.origin == "network")
    np.testing.assert_allclose(compiled_h, oracle_h, atol=1e-12)
    assert compiled.feeds(0, 0)


def test_feedback_rejects_reference_cycle() -> None:
    """A delay inside an instantaneous loop is not Markovian and is refused by name."""
    resonator = Resonator(freq=5.0, levels=2, label="r")
    network = PortNetwork(label="loop")
    port = network.port("p", target=resonator, rate=0.04)
    splitter = network.beam_splitter("bs", eta=0.5)
    cable = network.delay("cable", duration=1.0)
    network.cascade(port, splitter.input_terminal("left"))
    network.cascade(splitter.output_terminal("left"), cable.input_terminal("1"))
    network.cascade(cable.output_terminal("2"), splitter.input_terminal("right"))
    network.expose("out", input=port.input, output=splitter.output_terminal("right"))

    with pytest.raises(ValueError, match="cable.*feedback loop"):
        Chip([resonator], port_network=network).resolve()


def test_feedback_rejects_singular_concrete_loop() -> None:
    """A loop whose round trip is exactly unity has no instantaneous solution."""
    resonator = Resonator(freq=5.0, levels=2, label="r")
    network = PortNetwork(label="loop")
    port = network.port("p", target=resonator, rate=0.04)
    line = network.through("line")
    network.connect(port.output, line.input)
    network.connect(line.output, port.input)

    with pytest.raises(ValueError, match="singular"):
        Chip([resonator], port_network=network).resolve()


def test_feedback_gain_is_jittable_and_differentiable() -> None:
    """A traced loop phase flows through the compiled ring gain."""
    jax = pytest.importorskip("jax")
    resonator = Resonator(freq=5.0, levels=2, label="r")

    def reflection(value: Any) -> Any:
        network = PortNetwork(label="ring")
        port = network.port("p", target=resonator, rate=0.04)
        splitter = network.beam_splitter("bs", eta=0.5)
        phase = network.phase_shift("phi", phase=value)
        network.cascade(port, splitter.input_terminal("left"))
        network.cascade(splitter.output_terminal("left"), phase, splitter.input_terminal("right"))
        network.expose("out", input=port.input, output=splitter.output_terminal("right"))
        slh = Chip([resonator], port_network=network).resolve().slh
        return jax.numpy.abs(slh.S[0, 0]) ** 2

    value, gradient = jax.jit(jax.value_and_grad(reflection))(jax.numpy.asarray(0.3))
    assert np.isfinite(float(value)) and np.isfinite(float(gradient))
    np.testing.assert_allclose(float(value), float(reflection(0.3)), rtol=1e-6)


def test_many_channel_loop_with_small_determinant_is_not_singular() -> None:
    """Five near-resonant loops in one component have a tiny determinant but a benign condition number."""
    resonator = Resonator(freq=5.0, levels=2, label="r")
    network = PortNetwork(label="mixer")
    network.port("p", target=resonator, rate=0.04)
    detuning = 0.002
    names = tuple(str(index) for index in range(6))
    mixer = network.component("mix", scattering=np.diag(np.full(6, np.exp(1j * detuning))), terminals=names)
    for name in names[1:]:
        network.connect(mixer.output_terminal(name), mixer.input_terminal(name))
    network.expose("probe", input=mixer.input_terminal("0"), output=mixer.output_terminal("0"))

    resolved = Chip([resonator], port_network=network).resolve().slh

    assert abs(np.linalg.det(np.eye(5) - np.exp(1j * detuning) * np.eye(5))) < 1e-12
    probe = [channel.key for channel in resolved.channels].index("probe")
    np.testing.assert_allclose(resolved.S[probe, probe], np.exp(1j * detuning))


def _readout_line() -> PortNetwork:
    """A reusable fridge output line: cold attenuator, isolator, cable, amplifier."""
    line = PortNetwork(label="readout_line")
    loss = line.attenuator("att", eta=0.5)
    isolator = line.isolator("iso")
    cable = line.delay("cable", duration=2.0)
    hemt = line.amplifier("hemt", gain=100.0, added_noise=2.0)
    line.link(loss, isolator, cable, hemt)
    line.expose("chip", at=loss.port(1))
    line.expose("room", at=hemt.port(2))
    return line


def test_include_instantiates_a_block_per_line_with_prefixed_labels() -> None:
    """One block definition wires two resonators through identical prefixed copies."""
    first = Resonator(freq=5.0, levels=2, label="a")
    second = Resonator(freq=5.4, levels=2, label="b")
    template = _readout_line()
    network = PortNetwork(label="fridge")
    for resonator, prefix in ((first, "r1"), (second, "r2")):
        port = network.port(f"{prefix}_port", target=resonator, rate=0.02)
        line = network.include(template, prefix=prefix)
        network.link(port, line.port("chip"))
        network.expose(f"{prefix}_out", at=line.port("room"))
    chip = Chip([first, second], port_network=network)

    labels = {component.label for component in network.components}
    assert {"r1/att", "r1/iso", "r1/cable", "r1/hemt", "r2/att", "r2/hemt"} <= labels
    assert {"component.r1/att.eta", "component.r2/cable.duration"} <= set(network.parameters)
    assert len(template.components) == 4
    assert [exposure.label for exposure in template.external_ports] == ["chip", "room"]

    resolved = chip.resolve().slh
    keys = [channel.key for channel in resolved.channels]
    assert keys[:2] == ["r1_out", "r2_out"]
    assert [element.label for element in resolved.external_channels[0].reference.outbound] == ["r1/cable", "r1/hemt"]

    by_hand = PortNetwork(label="one")
    port = by_hand.port("r1_port", target=Resonator(freq=5.0, levels=2, label="a"), rate=0.02)
    loss = by_hand.attenuator("att", eta=0.5)
    hemt = by_hand.amplifier("hemt", gain=100.0, added_noise=2.0)
    by_hand.link(port, loss, by_hand.isolator("iso"), by_hand.delay("cable", duration=2.0), hemt)
    by_hand.expose("r1_out", at=hemt.port(2))
    lone = Chip([Resonator(freq=5.0, levels=2, label="a")], port_network=by_hand).resolve().slh
    np.testing.assert_allclose(resolved.S[0, 0], lone.S[0, 0])
    np.testing.assert_allclose(resolved.L[0].to_dense(), np.kron(lone.L[0].to_dense(), np.eye(2)))
    rebound = chip.with_params({"network.component.r1/att.eta": 0.25})
    assert rebound.port_network is not None and rebound.port_network.parameters["component.r1/att.eta"] == 0.25


def test_include_interfaces_and_rejections() -> None:
    """Asymmetric interfaces use input()/output(); templates with ports or boundary scattering are refused."""
    template = PortNetwork(label="splitter_block")
    splitter = template.beam_splitter("bs", eta=0.5)
    phase = template.phase_shift("phi", phase=0.2)
    template.cascade(splitter.output_terminal("left"), phase)
    template.expose("in", input=splitter.input_terminal("left"), output=phase.output)
    template.expose("aux", input=splitter.input_terminal("right"), output=splitter.output_terminal("right"))

    resonator = Resonator(freq=5.0, levels=2, label="r")
    network = PortNetwork(label="host")
    port = network.port("p", target=resonator, rate=0.02)
    block = network.include(template, prefix="b")
    network.cascade(port, block.input("in"))
    network.expose("through", input=block.input("aux"), output=block.output("in"))
    network.expose("side", input=port.input, output=block.output("aux"))
    resolved = Chip([resonator], port_network=network).resolve().slh
    assert [channel.key for channel in resolved.channels] == ["through", "side"]
    assert block.component("phi").label == "b/phi"
    with pytest.raises(ValueError, match="input\\(\\)|output\\(\\)"):
        block.port("in")
    with pytest.raises(KeyError):
        block.port("missing")

    with_ports = PortNetwork(label="with_ports")
    with_ports.port("q", target=resonator, rate=0.01)
    with pytest.raises(ValueError, match="ports"):
        network.include(with_ports, prefix="x")
    with_boundary = PortNetwork(label="boundary", scattering={("a", "a"): -1.0})
    passthrough = with_boundary.through("t")
    with_boundary.expose("a", input=passthrough, output=passthrough)
    with pytest.raises(ValueError, match="scattering"):
        network.include(with_boundary, prefix="y")
    with pytest.raises(ValueError, match="[Pp]refix"):
        network.include(template, prefix="b")
    before = template.to_dict()
    with pytest.raises(ValueError, match="include itself"):
        template.include(template, prefix="again")
    assert template.to_dict() == before


def test_two_port_giant_atom_reproduces_kockum_rates_and_lamb_shift() -> None:
    """Two coupling points a phase phi apart: Gamma = 2 gamma (1 + cos phi) and Delta = +gamma sin phi."""
    gamma = 0.02
    for phi in (np.pi / 2, -np.pi / 2, np.pi):
        atom = Resonator(freq=5.0, levels=2, label="q")
        network = PortNetwork(label="wg")
        near = network.port("near", target=atom, rate=gamma)
        far = network.port("far", target=atom, rate=gamma)
        network.cascade(near, network.phase_shift("phi", phase=phi), far)
        network.expose("feedline", input=near.input, output=far.output)
        slh = Chip([atom], port_network=network, frame=5.0).resolve().slh
        coupling = slh.L[0].to_dense()
        np.testing.assert_allclose(abs(coupling[0, 1]) ** 2, 2 * gamma * (1 + np.cos(phi)), atol=1e-12)
        generated = [term for term in slh.H.static_terms if term.origin == "network"]
        assert bool(generated) is not bool(np.isclose(np.sin(phi), 0.0))  # a vanishing cross term is dropped
        shift = sum(term.operator.to_dense()[1, 1].real for term in generated)
        np.testing.assert_allclose(shift, gamma * np.sin(phi), atol=1e-12)


def _engine(chip: Chip, route: str, initial_state: dict[str, int]) -> Any:
    """Return a chip's engine on the product space, a solve's compact space, or the space of K = 1.

    The ``"compact"`` route is the exact space of a solve without dissipation
    from ``initial_state``.
    """
    if route == "product":
        engine = chip.resolve()
    elif route == "cutoff":
        engine = chip.with_space(ExcitationCutoff(1)).resolve()
    else:
        engine = QuantumSequence(chip).build_problem(
            np.linspace(0.0, 1.0, 2), initial_state=initial_state, dissipation=False).engine_result
    assert (engine.excitation_space is None) is (route == "product")
    return engine


def _row(engine: Any, label: tuple[int, ...]) -> int:
    """Return the row of a product energy label in an engine's coordinates."""
    if engine.excitation_space is None:
        return int(np.ravel_multi_index(label, engine.dims))
    return engine.excitation_space.rows[label]


def _cascade_exchange(rate: Any, route: str, *, backend: str = "qutip", giant_atom: bool = False) -> Any:
    """Return <r1 = 0, r2 = 1|H|r1 = 1, r2 = 0> of two cascaded two-level resonators, in rad/ns.

    ``giant_atom`` adds a third mode with two 1/ns ports a phase pi apart on a
    second line. Its Lamb shift cancels to round-off.
    """
    r1, r2 = Resonator(freq=6.0, levels=2, label="r1"), Resonator(freq=6.0, levels=2, label="r2")
    network = PortNetwork(label="line")
    first, second = network.port("p1", target=r1, rate=rate), network.port("p2", target=r2, rate=rate)
    network.cascade(first, second)
    network.expose("out", input=first.input, output=second.output)
    devices = [r1, r2]
    if giant_atom:
        atom = Resonator(freq=5.0, levels=2, label="q")
        near, far = network.port("near", target=atom, rate=1.0), network.port("far", target=atom, rate=1.0)
        network.cascade(near, network.phase_shift("phi", phase=np.pi), far)
        network.expose("feedline", input=near.input, output=far.output)
        devices.append(atom)
    # The identical resonators have no reliable dressed 0 -> 1 labels, so the solve needs a frame.
    engine = _engine(Chip(devices, port_network=network, backend=backend, frame="lab"), route, {"r1": 1})
    hamiltonian = sum(term.coefficient * term.operator.to_dense() for term in engine.static_terms)
    rest = (0,) * (len(devices) - 2)
    return hamiltonian[_row(engine, (0, 1, *rest)), _row(engine, (1, 0, *rest))]


@pytest.mark.optional_backend
@pytest.mark.parametrize("route", ["product", "cutoff"])
@pytest.mark.parametrize(("rate", "giant_atom"), [(1e-9, False), (1e-14, True)], ids=["alone", "giant-atom"])
def test_traced_small_rate_cascade_keeps_its_exchange(route: str, rate: float, giant_atom: bool) -> None:
    """Tracing the rate gives the eager exchange element and its derivative -i / 2."""
    pytest.importorskip("dynamiqs")
    import jax
    import jax.numpy as jnp

    value, derivative = jax.jit(jax.value_and_grad(lambda rate: jnp.imag(_cascade_exchange(
        rate, route, backend="dynamiqs", giant_atom=giant_atom))))(rate)
    assert (float(value) / rate, float(derivative)) == pytest.approx((-0.5, -0.5), rel=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("internal_rate", [0.0, 0.01, 0.08], ids=["lossless", "overcoupled", "undercoupled"])
def test_mode_reflection_section_is_a_continuous_passive_root_of_the_reflection(internal_rate: float) -> None:
    """Each pass of a mode-reflection section squares to the mode's reflection without branch jumps."""
    from quchip.chip.port_network import _mode_reflection_transfer

    frequencies = np.linspace(5.8, 6.2, 801)
    parameters = dict(freq=6.0, external_rate=0.05, internal_rate=internal_rate, reference_freq=5.0)
    transfer = np.asarray(_mode_reflection_transfer(frequencies, **parameters))
    reflection = 1 - 0.05 / ((0.05 + internal_rate) / 2 - 2j * np.pi * (frequencies - 6.0))

    np.testing.assert_allclose(transfer**2, reflection, rtol=1e-12, atol=1e-15)
    assert np.all(np.abs(transfer) <= 1 + 1e-12)
    # A branch jump would change H by 2|H| >= 0.96 between neighbouring grid points.
    assert np.max(np.abs(np.diff(transfer))) < 0.25
    # Far below the mode the section reproduces the emission phase 1 - iκ/(2Δ), Δ = 2π(f - freq).
    np.testing.assert_allclose(_mode_reflection_transfer(5.0, **parameters), 1 + 0.05j / (4 * np.pi), atol=1e-4)


@pytest.mark.unit
def test_dense_network_operators_stop_at_the_memory_guard() -> None:
    """A cascade at dimension 2**20 raises MemoryError before its dense coupling or Hamiltonian exists."""
    dimension = 2**20
    entry = sparse.csr_array(([1.0 + 0j], ([0], [1])), shape=(dimension, dimension))
    operator = CanonicalOperator.from_csr(entry.data, entry.indices, entry.indptr, shape=(dimension, dimension),
                                          dims=(dimension,), subsystem_labels=("big",))
    big = Resonator(freq=5.0, levels=2, label="big")
    network = PortNetwork(label="feedline")
    ports = [network.port(label, target=big, rate=0.01) for label in ("a", "b")]
    network.cascade(*ports)
    network.expose("feed", input=ports[0], output=ports[-1])
    base = ResolvedSLH.from_terms(static_terms=(), dynamic_terms=(), collapse_terms=tuple(
        CollapseTerm(operator=operator, rate=1.0, source=label, channel="port", frame_frequency=5.0)
        for label in ("a", "b")))

    with pytest.raises(MemoryError, match="dense coupling of network channel 'feed' at dimension 1048576"):
        composed_slh(network, base)
    with pytest.raises(MemoryError, match="cascade Hamiltonian of network 'feedline' at dimension 1048576"):
        generated_hamiltonian(network, [("b", "a", 1.0)], {"a": operator, "b": operator})
