"""Compile a port network into the Markovian core and resolve its SLH channels."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import sparse

from quchip.chip.port_network import (
    ReferenceElement,
    ReferenceFilter,
    ReferencePlane,
    attenuation_value,
    thermal_occupation_value,
)
from quchip.engine.output_network import pad_mixing
from quchip.engine.slh import CompiledChannel, CompiledNetwork, same_carrier, cascade_hamiltonian
from quchip.engine.reference import (
    FieldChannel,
    noise_density,
    has_colored_noise,
    source_occupation,
)
from quchip.utils.jax_utils import contains_tracer, maybe_concrete_scalar, select_array_module
from quchip.utils.labeling import resolve_label
from quchip.utils.memory import dense_bytes, require_memory

if TYPE_CHECKING:
    from quchip.chip.port_network import PortNetwork, SLHComponent, TerminalKey
    from quchip.engine.ir import ResolvedSLH


# The dense network operators span the whole chip space.
_DENSE_REMEDY = "Use ports on fewer devices or reduce the device cutoffs."


def _strongly_connected(nodes: Mapping[Any, Any], successors: Callable[[Any], list[Any]]) -> list[list[Any]]:
    """Return strongly connected components with every component after the ones it depends on."""
    index: dict[Any, int] = {}
    lowlink: dict[Any, int] = {}
    stack: list[Any] = []
    on_stack: set[Any] = set()
    components: list[list[Any]] = []

    def visit(node: Any) -> None:
        index[node] = lowlink[node] = len(index)
        stack.append(node)
        on_stack.add(node)
        for successor in successors(node):
            if successor not in index:
                visit(successor)
                lowlink[node] = min(lowlink[node], lowlink[successor])
            elif successor in on_stack:
                lowlink[node] = min(lowlink[node], index[successor])
        if lowlink[node] == index[node]:
            component = []
            while True:
                member = stack.pop()
                on_stack.discard(member)
                component.append(member)
                if member == node:
                    break
            components.append(component[::-1])

    for node in nodes:
        if node not in index:
            visit(node)
    return components


#: ``(coefficient, boundary_input, upstream_output)`` for one structurally fed column.
_Feeder = tuple[Any, "TerminalKey | None", "TerminalKey | None"]


@dataclass
class _AffineField:
    scattering: list[Any]
    coupling: dict[str, Any]
    support: list[bool]


def composed_slh(
    network: PortNetwork, base: "ResolvedSLH", *, _compiled: CompiledNetwork | None = None, _generated: Any = None,
) -> "ResolvedSLH":
    """Return a port network composed onto an input-free SLH value.

    Parameters
    ----------
    network : PortNetwork
        Network to compose.
    base : ResolvedSLH
        Resolved quantum-port channels to compose with the network.
    """
    from quchip.engine.ir import (
        CollapseTerm,
        HamiltonianProgram,
        ResolvedSLH,
        SLHChannel,
        StaticTerm,
    )

    if not network._ports:
        raise ValueError("PortNetwork requires at least one quantum coupling port.")
    port_channels = {channel.collapse.label: channel for channel in base.external_channels}
    expected = [port.label for port in network._ports]
    assert set(port_channels) == set(expected) and len(port_channels) == len(expected)

    compiled = compiled_network(network) if _compiled is None else _compiled
    operators = {label: port_channels[label].coupling for label in expected}
    port_devices = {port.label: tuple(resolve_label(target) for target in port._targets) for port in network._ports}
    channels: list[SLHChannel] = []
    for entry, field_channel in zip(compiled.channels, field_channels(network, compiled), strict=True):
        exposure, mapping = entry.exposure, entry.coupling
        input_occupation = field_channel.input_occupation
        frame_frequency = _common_frame_frequency(
            mapping, port_channels, boundary=f"exposure {exposure.label!r}", port_devices=port_devices,
        )
        coupling = _materialize_coupling(mapping, operators, key=exposure.label)
        if (
            exposure.label in port_channels
            and set(mapping) == {exposure.label}
            and _is_concrete_one(mapping[exposure.label])
        ):
            channels.append(
                replace(
                    port_channels[exposure.label],
                    key=exposure.label,
                    accessibility="hidden" if exposure._hidden else "exposed",
                    reference=entry.reference,
                    input_occupation=input_occupation,
                )
            )
            continue
        template = CollapseTerm(
            operator=coupling,
            rate=1.0,
            source=exposure.label,
            channel="network",
            frame_frequency=frame_frequency,
        )
        channels.append(
            SLHChannel(
                key=exposure.label,
                accessibility="hidden" if exposure._hidden else "exposed",
                collapse=template,
                coupling_operator=coupling,
                reference=entry.reference,
                input_occupation=input_occupation,
            )
        )

    # A compact caller supplies the generated Hamiltonian, formed on each pair's joint support before
    # projection, because composing projected ports drops exchanges through labels outside its space.
    generated = generated_hamiltonian(network, compiled.generated_pairs, operators, _generated)
    static_terms = base.H.static_terms
    if generated is not None:
        static_terms = (*static_terms, StaticTerm(operator=generated, origin="network"))

    hidden = base.hidden_channels
    full_size = len(channels) + len(hidden)
    xp = select_array_module(contains_tracer(compiled.scattering))
    full_support = np.eye(full_size, dtype=bool)
    full_support[: len(channels), : len(channels)] = compiled.support
    full_scattering = (pad_mixing(xp.asarray(compiled.scattering, dtype=complex), full_size, xp)
                       if channels else xp.eye(full_size, dtype=complex))
    return ResolvedSLH(
        scattering=full_scattering,
        hamiltonian=HamiltonianProgram(
            static_terms=static_terms,
            dynamic_terms=base.H.dynamic_terms,
        ),
        channels=tuple((*channels, *hidden)),
        support=full_support,
        output_network=compiled.output_network,
    )


def field_channels(network: PortNetwork, compiled: CompiledNetwork) -> tuple[FieldChannel, ...]:
    """Resolve source states once for both operator and compact mode solvers."""
    xp = select_array_module(contains_tracer(compiled.scattering))
    scattering = xp.asarray(compiled.scattering)
    fields = []
    for index, entry in enumerate(compiled.channels):
        exposure = entry.exposure
        occupation = (thermal_occupation_value(network._components[exposure._input_key[0]]._parameters)
                      if exposure._hidden else None)
        inbound = entry.reference.inbound
        if has_colored_noise(inbound):
            # Input j drives K_j = (S†L)_j; shared output support alone
            # cannot distinguish backaction from a downstream splitter.
            coupling = _combine_maps(xp.conj(scattering[:, index]),
                                          [dict(c.coupling) for c in compiled.channels])
            if _active_mapping_sources(coupling):
                raise ValueError("A thermal reference filter feeds a quantum coupling; use an explicit "
                                 "dynamical filter/bath for colored thermal backaction.")
        elif any(source_occupation(e) is not None for e in inbound):
            # Filters before all occupied sources do not color their noise.
            flat = tuple(e for e in inbound if not isinstance(e, ReferenceFilter))
            occupation = noise_density(flat, 0.0, xp)
        fields.append(FieldChannel(exposure.label, entry.reference, occupation))
    return tuple(fields)


def cascade_supports(
    network: PortNetwork, chip: Any, *, _compiled: CompiledNetwork | None = None,
) -> tuple[tuple[str, ...], ...]:
    """Return device groups coupled by cascade-generated Hamiltonian terms.

    Static scattering alone is excluded, because a unitary mixer changes
    field coordinates but leaves the summed Lindbladian invariant. Each
    downstream/upstream coupling pair generated by SLH series composition
    contributes the union of its two quantum-port supports.

    Parameters
    ----------
    network : PortNetwork
        Network whose cascade pairs are read.
    chip : Chip
        Chip used to resolve port target supports.
    """
    supports = {
        port.label: port.resolve_targets(chip)
        for port in network._ports
    }
    groups: list[tuple[str, ...]] = []
    compiled = compiled_network(network) if _compiled is None else _compiled
    for downstream, upstream, _coefficient in _active_pairs(compiled.generated_pairs):
        touched = set(supports[downstream] + supports[upstream])
        members = tuple(device.label for device in chip.devices if device.label in touched)
        if len(members) > 1 and members not in groups:
            groups.append(members)
    return tuple(groups)


def fed_ports(
    network: PortNetwork, chip: Any, exposure: str, *, _compiled: CompiledNetwork | None = None,
) -> list[tuple[Any, Any]]:
    """Return ``(port, coefficient)`` pairs reached from ``exposure``.

    Each coefficient combines the scattering entry from the exposure to a
    channel with that port's weight in the channel. A coherent input ``β``
    therefore reaches the port coupling as ``c = coefficient · β``.

    Parameters
    ----------
    network : PortNetwork
        Network that carries the input.
    chip : Chip
        Chip used to resolve the network boundary.
    exposure : str
        External input reference-plane label.
    """
    compiled = compiled_network(network) if _compiled is None else _compiled
    labels = [item.exposure.label for item in compiled.channels]
    if exposure not in labels:
        raise ValueError(f"Unknown resolved port {exposure!r}.")
    column = labels.index(exposure)
    fed: list[tuple[Any, Any]] = []
    for row, channel in enumerate(compiled.channels):
        if not compiled.support[row, column]:
            continue
        mapping = channel.coupling
        gain = compiled.scattering[row][column]
        for source in _active_mapping_sources(mapping):
            fed.append((chip.port(source), gain * mapping[source]))
    return fed


def responses_by_output(network: PortNetwork, *, recorded: bool = False) -> dict[str, tuple[str, ...]]:
    """Return the retained mode responses whose ports emit into each output channel.

    The keys are the exposure labels of the affected channels. A channel
    whose coupling has no active weight on a response port is absent.
    With ``recorded``, a port also counts the removed modes that it
    records, whose kept response its Markov field lacks.
    """
    owners: dict[str, set[str]] = {}
    for mode in network._mode_responses:
        for label in mode.ports:
            owners.setdefault(label, set()).add(mode.label)
    for port in network._ports if recorded else ():
        if port._omitted_responses:
            owners.setdefault(port.label, set()).update(port._omitted_responses)
    if not owners:
        return {}
    compiled = compiled_network(network)
    reached: dict[str, tuple[str, ...]] = {}
    for channel in compiled.channels:
        labels = sorted({label for source in _active_mapping_sources(channel.coupling)
                         for label in owners.get(source, ())})
        if labels:
            reached[channel.exposure.label] = tuple(labels)
    return reached


def _active_pairs(
    pairs: Sequence[tuple[str, str, Any]],
) -> tuple[tuple[str, str, Any], ...]:
    """Drop only generated Hamiltonian pairs known to have zero weight."""
    return tuple(
        (downstream, upstream, coefficient)
        for downstream, upstream, coefficient in pairs
        if not _is_concrete_zero(coefficient)
    )


def active_generated_pairs(network: PortNetwork) -> tuple[tuple[str, str, Any], ...]:
    """Return quantum-port pairs that generate a series Hamiltonian."""
    return _active_pairs(compiled_network(network).generated_pairs)


def line_exposure(network: PortNetwork, port_label: str) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """Return the plane and the ports upstream and downstream of a port.

    The port must couple to one visible channel without channel mixing.
    Every other port on that channel must pass it strictly in series.
    Generated pairs determine the order without reading their coefficients.
    """
    compiled = compiled_network(network)
    rows = [index for index, channel in enumerate(compiled.channels)
            if port_label in _active_mapping_sources(channel.coupling)]
    support = np.asarray(compiled.support, dtype=bool)
    if len(rows) == 1:
        (row,) = rows
        channel = compiled.channels[row]
        others = np.arange(support.shape[0]) != row
        if (not channel.exposure._hidden
                and not np.any(support[row, others]) and not np.any(support[others, row])):
            ports = _active_mapping_sources(channel.coupling)
            predecessors: dict[str, set[str]] = {label: set() for label in ports}
            for downstream, upstream, _coefficient in compiled.generated_pairs:
                if downstream in predecessors and upstream in predecessors:
                    predecessors[downstream].add(upstream)
            for middle in ports:
                for downstream in ports:
                    if middle in predecessors[downstream]:
                        predecessors[downstream].update(predecessors[middle])
            upstream_ports = predecessors[port_label]
            downstream_ports = {label for label in ports if port_label in predecessors[label]}
            if (not upstream_ports.intersection(downstream_ports)
                    and upstream_ports | downstream_ports == set(ports) - {port_label}):
                ordered = sorted(ports, key=lambda label: len(predecessors[label]))
                return (channel.exposure.label,
                        tuple(label for label in ordered if label in upstream_ports),
                        tuple(label for label in ordered if label in downstream_ports))
    raise NotImplementedError(
        f"Port {port_label!r} shares its external plane with other fields; eliminating its "
        "mode would need the mode's frequency-dependent scattering inside the network. "
        "Keep the port-coupled mode."
    )


def compiled_network(
    network: PortNetwork, *, _embedded: Mapping[TerminalKey, ReferenceElement] | None = None,
    _retained: Mapping[str, ReferencePlane] | None = None,
) -> CompiledNetwork:
    """Return the Markovian core of a port network: its channels, scattering and cascade pairs."""
    exposures = network._effective_exposures()
    traversals: set[TerminalKey] = set()
    peeled = [network._peel(exposure, traversals=traversals) for exposure in exposures]
    planes = [(_retained or {}).get(exposure.label, plane)
              for exposure, (_, _, plane) in zip(exposures, peeled, strict=True)]
    def active_sides(label: str) -> tuple[str, ...]:
        return tuple(side for side in ("1", "2") if (label, side) in traversals
                     or (label, side) in network._used_outputs
                     or (label, "2" if side == "1" else "1") in network._connections)

    unused = [label for label in network._components if network._is_reference(label) and not active_sides(label)]
    if unused:
        raise ValueError(f"Reference components {unused} must connect to an exposed run "
                         "or downstream output graph.")
    internal = [label for label in network._components if network._is_reference(label)
                and any((label, side) not in traversals for side in active_sides(label))]
    if internal:
        if _embedded is not None:
            raise ValueError("Reference graph cannot be reduced to exposed downstream fields.")
        # A component can have an exposed inbound leg and a branched outbound
        # leg. Preserve each traversal separately when forming the unitary core.
        from copy import copy
        bypassed = copy(network)
        bypassed._components = dict(network._components)
        embedded: dict[TerminalKey, ReferenceElement] = {}
        for label in internal:
            component = network._components[label]
            sides = active_sides(label)
            for side in sides:
                if ((label, side) in traversals
                        or (component._kind in {"amplifier", "mode_transmission"} and side == "1")):
                    continue
                if component._kind in {"isolator", "attenuator"}:
                    element = network._reference_element(label, output_side=side)
                else:
                    element = network._reference_element(label)
                embedded[(label, side)] = element
            bypassed._components[label] = replace(
                component, _kind="through", _parameters={}, _transfer=None,
                input_names=tuple("2" if side == "1" else "1" for side in sides), output_names=sides,
                scattering=np.eye(len(sides), dtype=complex), _row_inputs=tuple((i,) for i in range(len(sides))),
                _local_ports=(None,)*len(sides), _hidden_pairs=(), sides=())
        retained = {exposure.label: plane for exposure, plane in zip(exposures, planes, strict=True)}
        return compiled_network(bypassed, _embedded=embedded, _retained=retained)
    core = [component for component in network.components if not network._is_reference(component.label)]
    covered_inputs = {boundary_input for boundary_input, _, _ in peeled}
    covered_outputs = {boundary_output for _, boundary_output, _ in peeled}
    all_inputs = {(component.label, name) for component in core for name in component.input_names}
    all_outputs = {(component.label, name) for component in core for name in component.output_names}
    free_inputs = all_inputs - set(network._connections) - covered_inputs
    free_outputs = all_outputs - set(network._used_outputs) - covered_outputs
    if free_inputs or free_outputs:
        raise ValueError(
            (f"Reference components {list(_embedded)} must be outside a feedback loop with all terminals covered. "
             if _embedded else "") + "PortNetwork has free terminals; connect or expose them explicitly: "
            f"inputs={sorted(free_inputs)}, outputs={sorted(free_outputs)}."
        )
    if len(covered_inputs) != len(exposures) or len(covered_outputs) != len(exposures):
        raise ValueError("PortNetwork exposures must use distinct input and output terminals.")

    size = len(exposures)
    input_fields: dict[TerminalKey, _AffineField] = {}
    output_fields: dict[TerminalKey, _AffineField] = {}
    for column, (boundary_input, _, _) in enumerate(peeled):
        basis = [0.0] * size
        basis[column] = 1.0
        input_fields[boundary_input] = _AffineField(basis, {}, [index == column for index in range(size)])

    nodes = {
        (component.label, name): (component, row)
        for component in core
        for row, name in enumerate(component.output_names)
    }
    matrices = {component.label: _component_matrix(network, component) for component in core}

    def _feeders(terminal: TerminalKey) -> list[_Feeder]:
        """Return ``(coefficient, boundary_input, upstream_output)`` per structurally fed column."""
        component, row = nodes[terminal]
        columns = (
            range(len(component.input_names)) if component._row_inputs is None else component._row_inputs[row]
        )
        result: list[_Feeder] = []
        for column in columns:
            key = (component.label, component.input_names[column])
            coefficient = matrices[component.label][row, column]
            if key in input_fields:
                result.append((coefficient, key, None))
            else:
                result.append((coefficient, None, network._connections[key]))
        return result

    feeds = {terminal: _feeders(terminal) for terminal in nodes}
    generated_pairs: list[tuple[str, str, Any]] = []
    groups = []
    for members in _strongly_connected(nodes, lambda terminal: [up for _, _, up in feeds[terminal] if up]):
        cyclic = len(members) > 1 or any(up == members[0] for _, _, up in feeds[members[0]])
        groups.append((members, cyclic))
        if cyclic:
            solved = _solve_loop(network, members, nodes, feeds, input_fields, output_fields, size)
        else:
            solved = {members[0]: _propagate(network, members[0], nodes, feeds, input_fields, output_fields, size)}
        for terminal, solved_field in solved.items():
            component, row = nodes[terminal]
            local_port = component._local_ports[row]
            if local_port is not None:
                upstream = dict(solved_field.coupling)
                upstream[local_port.label] = upstream.get(local_port.label, 0.0) - 1.0
                generated_pairs.extend(
                    (local_port.label, source, coefficient)
                    for source, coefficient in upstream.items()
                    if not _is_concrete_zero(coefficient)
                )
            output_fields[terminal] = solved_field

    rows = [output_fields[boundary_output] for _, boundary_output, _ in peeled]
    support_matrix = np.asarray([row.support for row in rows], dtype=bool)
    scattering_rows = [row.scattering for row in rows]
    xp = select_array_module(contains_tracer(scattering_rows))
    scattering = xp.asarray(scattering_rows, dtype=complex)
    coupling_maps = [row.coupling for row in rows]

    external_count = sum(not exposure._hidden for exposure in exposures)
    boundary = _boundary_scattering(network, tuple(exposure.label for exposure in exposures[:external_count]))
    if boundary is not None:
        boundary_xp = select_array_module(contains_tracer((scattering, boundary)))
        boundary = boundary_xp.asarray(boundary, dtype=complex)
        if boundary.shape != (external_count, external_count):
            raise ValueError(
                "PortNetwork scattering shape must match exposed channels; "
                f"got {boundary.shape} for {external_count}."
            )
        full_boundary = pad_mixing(boundary, size, boundary_xp)
        scattering = full_boundary @ scattering
        coupling_maps = [
            _combine_maps(full_boundary[row], coupling_maps)
            for row in range(size)
        ]
        mixes = np.asarray(
            [[not _is_concrete_zero(full_boundary[row, k]) for k in range(size)] for row in range(size)],
            dtype=bool,
        )
        support_matrix = (mixes.astype(int) @ support_matrix.astype(int)) > 0

    _validate_unitary(scattering)
    return CompiledNetwork(
        channels=tuple(
            CompiledChannel(exposure, MappingProxyType(mapping), plane)
            for exposure, mapping, plane in zip(exposures, coupling_maps, planes, strict=True)
        ),
        scattering=scattering,
        generated_pairs=tuple(generated_pairs),
        support=support_matrix,
        output_network=(_output_network(_embedded, groups, nodes, feeds, output_fields,
                                             input_fields, peeled, scattering, boundary)
                        if _embedded else None),
    )


def _output_network(embedded, groups, nodes, feeds, fields, inputs, peeled, scattering, boundary):
    """Freeze acyclic downstream field maps, preserving a unitary solver boundary."""
    from quchip.engine.output_network import OutputNetwork, OutputStep
    xp = select_array_module(contains_tracer(scattering))
    inverse = xp.conj(xp.asarray(scattering).T)
    affected = set()
    steps = []
    for members, cyclic in groups:
        local = {}
        for terminal in members:
            reference = embedded.get(terminal)
            changed = reference is not None or any(upstream in affected for _, _, upstream in feeds[terminal])
            local[terminal] = (reference, changed)
        if cyclic and any(changed for _, changed in local.values()):
            raise ValueError(f"Reference components {sorted({key[0] for key in embedded})} must remain "
                             "outside feedback loops; "
                             "only acyclic downstream scattering is supported.")
        for terminal in members:
            reference, changed = local[terminal]
            component, row = nodes[terminal]
            if changed and component._local_ports[row] is not None:
                raise ValueError("An internal reference component feeds a quantum coupling; "
                                 "place amplifiers on output lines and use a dynamical model for internal filters.")
            base = xp.asarray(fields[terminal].scattering) @ inverse
            terms = ()
            if changed:
                affected.add(terminal)
                terms = tuple((coefficient, upstream,
                               xp.asarray(inputs[boundary_input].scattering) @ inverse
                               if boundary_input is not None else None)
                              for coefficient, boundary_input, upstream in feeds[terminal])
            steps.append(OutputStep(terminal, base, terms, reference))
    size = len(scattering)
    full_boundary = xp.eye(size, dtype=complex) if boundary is None else pad_mixing(boundary, size, xp)
    return OutputNetwork(tuple(steps), tuple(output for _, output, _ in peeled), full_boundary, size)


def _incoming(
    terminal: TerminalKey,
    feeds: Mapping[TerminalKey, list[_Feeder]],
    input_fields: Mapping[TerminalKey, _AffineField],
    output_fields: Mapping[TerminalKey, _AffineField],
    pending: Collection[TerminalKey] = (),
) -> tuple[list[tuple[Any, _AffineField]], list[tuple[Any, TerminalKey]]]:
    """Split a terminal's feeders into known fields and unsolved loop members."""
    known: list[tuple[Any, _AffineField]] = []
    unsolved: list[tuple[Any, TerminalKey]] = []
    for coefficient, boundary, upstream in feeds[terminal]:
        if boundary is not None:
            known.append((coefficient, input_fields[boundary]))
            continue
        assert upstream is not None
        if upstream in pending:
            unsolved.append((coefficient, upstream))
        else:
            known.append((coefficient, output_fields[upstream]))
    return known, unsolved


def _propagate(
    network: PortNetwork,
    terminal: TerminalKey,
    nodes: Mapping[TerminalKey, tuple[SLHComponent, int]],
    feeds: Mapping[TerminalKey, list[_Feeder]],
    input_fields: Mapping[TerminalKey, _AffineField],
    output_fields: Mapping[TerminalKey, _AffineField],
    size: int,
) -> _AffineField:
    """Evaluate one output terminal whose feeders are all known."""
    known, _ = _incoming(terminal, feeds, input_fields, output_fields)
    scattering = [
        sum(coefficient * known_field.scattering[index] for coefficient, known_field in known)
        for index in range(size)
    ]
    coupling: dict[str, Any] = {}
    for coefficient, known_field in known:
        for source, value in known_field.coupling.items():
            coupling[source] = coupling.get(source, 0.0) + coefficient * value
    support = [any(known_field.support[index] for _, known_field in known) for index in range(size)]
    component, row = nodes[terminal]
    local_port = component._local_ports[row]
    if local_port is not None:
        coupling[local_port.label] = coupling.get(local_port.label, 0.0) + 1.0
    return _AffineField(scattering, coupling, support)


def _solve_loop(
    network: PortNetwork,
    members: list[TerminalKey],
    nodes: Mapping[TerminalKey, tuple[SLHComponent, int]],
    feeds: Mapping[TerminalKey, list[_Feeder]],
    input_fields: Mapping[TerminalKey, _AffineField],
    output_fields: Mapping[TerminalKey, _AffineField],
    size: int,
) -> dict[TerminalKey, _AffineField]:
    """Solve the algebraic loop ``y = M y + b`` for one strongly connected set of terminals."""
    pending = set(members)
    position = {terminal: index for index, terminal in enumerate(members)}
    count = len(members)
    loop_matrix: list[list[Any]] = [[0.0] * count for _ in members]
    structure = np.zeros((count, count), dtype=bool)
    knowns: list[list[tuple[Any, _AffineField]]] = []
    for terminal in members:
        known, unsolved = _incoming(terminal, feeds, input_fields, output_fields, pending)
        knowns.append(known)
        for coefficient, upstream in unsolved:
            loop_matrix[position[terminal]][position[upstream]] += coefficient
            structure[position[terminal], position[upstream]] = True
    sources: list[str] = []
    for index, terminal in enumerate(members):
        component, row = nodes[terminal]
        local_port = component._local_ports[row]
        candidates = [source for _, known_field in knowns[index] for source in known_field.coupling]
        if local_port is not None:
            candidates.append(local_port.label)
        sources.extend(source for source in candidates if source not in sources)
    width = size + len(sources)
    drive: list[list[Any]] = [[0.0] * width for _ in members]
    drive_support = np.zeros((count, size), dtype=bool)
    for index, terminal in enumerate(members):
        for coefficient, known_field in knowns[index]:
            for column in range(size):
                drive[index][column] += coefficient * known_field.scattering[column]
            for source, value in known_field.coupling.items():
                drive[index][size + sources.index(source)] += coefficient * value
            drive_support[index] |= np.asarray(known_field.support, dtype=bool)
        component, row = nodes[terminal]
        local_port = component._local_ports[row]
        if local_port is not None:
            drive[index][size + sources.index(local_port.label)] += 1.0
    xp = select_array_module(contains_tracer((loop_matrix, drive)))
    system = xp.eye(count, dtype=complex) - xp.asarray(loop_matrix, dtype=complex)
    if not contains_tracer(system):
        singular_values = np.linalg.svd(np.asarray(system), compute_uv=False)
        if singular_values[-1] <= 1e-12 * max(1.0, float(singular_values[0])):
            labels = sorted({terminal[0] for terminal in members})
            raise ValueError(f"Instantaneous feedback loop through {labels} is singular: I - M has no inverse.")
    solution = xp.linalg.solve(system, xp.asarray(drive, dtype=complex))
    support = drive_support.copy()
    for _ in members:
        support = drive_support | ((structure.astype(int) @ support.astype(int)) > 0)
    fields: dict[TerminalKey, _AffineField] = {}
    for index, terminal in enumerate(members):
        coupling = {
            source: solution[index, size + offset]
            for offset, source in enumerate(sources)
            if not _is_concrete_zero(solution[index, size + offset])
        }
        fields[terminal] = _AffineField(
            [solution[index, column] for column in range(size)], coupling, [bool(flag) for flag in support[index]]
        )
    return fields


def _boundary_scattering(network: PortNetwork, labels: tuple[str, ...]) -> Any | None:
    authored = network._authored_scattering
    if authored is None:
        return None
    if callable(authored):
        raise TypeError("PortNetwork scattering is instantaneous; callables are not supported.")
    if isinstance(authored, Mapping):
        known = set(labels)
        rows: list[list[Any]] = []
        normalized: dict[tuple[str, str], Any] = {}
        for key, value in authored.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise TypeError("Scattering mappings use (output, input) keys.")
            output, input_ = (resolve_label(item) for item in key)
            if output not in known or input_ not in known:
                raise ValueError(
                    f"Scattering entry {(output, input_)} references outside exposures {list(labels)}."
                )
            normalized[(output, input_)] = value
        for output in labels:
            rows.append([normalized.get((output, input_), 0.0) for input_ in labels])
        return rows
    return authored


def _combine_maps(coefficients: Any, maps: list[dict[str, Any]]) -> dict[str, Any]:
    combined: dict[str, Any] = {}
    for coefficient, mapping in zip(coefficients, maps, strict=True):
        for source, value in mapping.items():
            combined[source] = combined.get(source, 0.0) + coefficient * value
    return combined


def _active_mapping_sources(mapping: Mapping[str, Any]) -> tuple[str, ...]:
    """Return sources whose scalar coefficient is not concretely zero."""
    return tuple(
        source
        for source, coefficient in mapping.items()
        if not _is_concrete_zero(coefficient)
    )


def _common_frame_frequency(
    mapping: Mapping[str, Any],
    channels: Mapping[str, Any],
    *,
    boundary: str,
    port_devices: Mapping[str, tuple[str, ...]],
) -> Any:
    """Return one carrier for a statically composed output channel, or ``None`` without coupling."""
    sources = _active_mapping_sources(mapping)
    if not sources:
        return None
    reference = channels[sources[0]].collapse.frame_frequency
    if any(
        not same_carrier(
            reference,
            channels[source].collapse.frame_frequency,
        )
        for source in sources[1:]
    ):
        devices = list(dict.fromkeys(label for source in sources for label in port_devices[source]))
        carriers = [maybe_concrete_scalar(channels[source].collapse.frame_frequency) for source in sources]
        if any(carrier is None for carrier in carriers):
            reason = (
                "their frame frequencies are not statically known to be equal. "
                "Traced frequencies must share the same traced value."
            )
        else:
            rates = ", ".join(
                f"{source!r} at {carrier:.6g} GHz" for source, carrier in zip(sources, carriers, strict=True)
            )
            reason = f"their channels rotate at different frequencies: {rates}."
        from quchip.engine.frames import IncompatibleFrameError

        raise IncompatibleFrameError(
            f"PortNetwork cannot statically compose {boundary} from ports {list(sources)} on devices "
            f"{devices}. In the selected frame, {reason} Use frame=\"lab\". When the ports change the "
            "total excitation number by the same amount, as lowering ports do, a common frame for these "
            "devices also works, and frame=\"auto\" gives one to devices on one cascade. Time-dependent "
            "collapse channels are not supported."
        )
    return reference


def _materialize_coupling(
    mapping: Mapping[str, Any],
    operators: dict[str, Any],
    *,
    key: str,
) -> Any:
    from quchip.algebra.canonical import CanonicalOperator

    assert operators, "a resolved PortNetwork has quantum coupling ports"
    first = next(iter(operators.values()))
    # The sum, one dense port operator, its scaled copy and the next sum.
    require_memory(dense_bytes(*first.shape, copies=4),
                   task=f"The dense coupling of network channel {key!r} at dimension {first.shape[0]}",
                   remedy=_DENSE_REMEDY)
    prefer_jax = contains_tracer((
        tuple(mapping.values()), tuple(operator.values for operator in operators.values())
    ))
    xp = select_array_module(prefer_jax)
    values = xp.zeros(first.shape, dtype=complex)
    for source, coefficient in mapping.items():
        values = values + xp.asarray(coefficient) * xp.asarray(operators[source].to_dense())
    return CanonicalOperator.from_dense(
        values,
        dims=first.dims,
        basis=first.basis,
        subsystem_labels=first.subsystem_labels,
        tag=f"slh:{key}",
    )


def generated_hamiltonian(
    network: PortNetwork,
    pairs: Sequence[tuple[str, str, Any]],
    operators: dict[str, Any],
    values: Any = None,
) -> Any | None:
    """Return the Hamiltonian that the cascade pairs of a port network generate, or ``None``."""
    from quchip.algebra.canonical import CanonicalOperator

    if not pairs:
        return None
    first = next(iter(operators.values()))
    if values is None:
        # Two dense port operators per pair, and the temporaries of the sum and of its round-off scale.
        require_memory(dense_bytes(*first.shape, copies=2 * len(pairs) + 8),
                       task=f"The cascade Hamiltonian of network {network.label!r} at dimension {first.shape[0]}",
                       remedy=_DENSE_REMEDY)
        values = cascade_hamiltonian([
            (operators[downstream].to_dense(), operators[upstream].to_dense(), coefficient)
            for downstream, upstream, coefficient in pairs
        ])
    elif sparse.issparse(values) and not values.count_nonzero():
        values = None
    elif not sparse.issparse(values) and not contains_tracer(values) and not np.any(np.asarray(values)):
        # The compact caller already dropped each local term below the round-off threshold.
        values = None
    if values is None:
        return None
    if sparse.issparse(values):
        return CanonicalOperator.from_csr(
            values.data,
            values.indices,
            values.indptr,
            shape=values.shape,
            dims=first.dims,
            basis=first.basis,
            subsystem_labels=first.subsystem_labels,
            tag=f"slh-network:{network.label}",
        )
    return CanonicalOperator.from_dense(
        values,
        dims=first.dims,
        basis=first.basis,
        subsystem_labels=first.subsystem_labels,
        tag=f"slh-network:{network.label}",
    )


def _component_matrix(network: PortNetwork, component: SLHComponent) -> Any:
    kind = component._kind
    parameters = component._parameters
    if kind == "phase_shift":
        phase = parameters["phase"]
        xp = select_array_module(contains_tracer(phase))
        matrix = xp.asarray([[xp.exp(1j * xp.asarray(phase))]])
    elif kind == "beam_splitter":
        matrix = network._transmission_matrix(parameters["eta"])
    elif kind == "attenuator":
        matrix = network._attenuator_matrix(attenuation_value(parameters))
    else:
        matrix = component.scattering
    xp = select_array_module(contains_tracer(matrix))
    matrix = xp.asarray(matrix, dtype=complex)
    expected = (len(component.output_names), len(component.input_names))
    if matrix.shape != expected:
        raise ValueError(
            f"Component {component.label!r} scattering shape {matrix.shape} must be {expected}."
        )
    _validate_unitary(matrix)
    return matrix


def _validate_unitary(matrix: Any) -> None:
    if contains_tracer(matrix):
        return
    concrete = np.asarray(matrix, dtype=complex)
    identity = np.eye(concrete.shape[0], dtype=complex)
    if not np.allclose(concrete.conj().T @ concrete, identity, rtol=1e-10, atol=1e-12):
        raise ValueError("Concrete PortNetwork scattering must be unitary.")


def _is_concrete_one(value: Any) -> bool:
    if contains_tracer(value):
        return False
    try:
        return bool(np.allclose(np.asarray(value), 1.0))
    except Exception:
        return False


def _is_concrete_zero(value: Any) -> bool:
    if contains_tracer(value):
        return False
    try:
        return bool(np.allclose(np.asarray(value), 0.0))
    except Exception:
        return False
