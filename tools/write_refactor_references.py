#!/usr/bin/env python3
"""Write the reference numbers that guard refactors of quchip's statics, resolve and solve paths.

Each entry of ENTRIES computes one result on a small chip and encodes it with the
tolerance of each number. This tool writes the encoded results to
tests/physics_sentinel/refs/refactor_references.json, and
tests/physics_sentinel/test_refactor_references.py computes them again and
compares. Never edit the JSON by hand. A change that moves a number on purpose
writes that reference again and says so:

    python tools/write_refactor_references.py                        # every reference
    python tools/write_refactor_references.py two_transmons/statics  # the named references
    python tools/write_refactor_references.py --list

Writing every reference needs the dynamiqs extra.

Numbers are stored only where the model defines them. Energies and matrix
entries carry an absolute tolerance of 1e-10 times the scale of their array,
and populations carry 1e-8. A degenerate subspace is stored as its projector.
Matrices in a dressed basis whose vector signs the model does not define are
marked, and the test compares them up to the sign of each dressed state.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quchip import (  # noqa: E402
    Capacitive,
    ChargeBasisTransmon,
    ChargeDrive,
    Chip,
    DuffingTransmon,
    Exact,
    ExcitationCutoff,
    Gaussian,
    PortNetwork,
    QuantumSequence,
    Resonator,
    RWA,
    Square,
    eliminate,
)

REFERENCE_PATH = REPO_ROOT / "tests" / "physics_sentinel" / "refs" / "refactor_references.json"

# Relative tolerance of energies and matrix entries, on the scale of their array.
RTOL = 1e-10
# Absolute tolerance of an array of zeros, which has no scale. It is far below every frequency and rate here.
ZERO_ATOL = 1e-12
# Absolute tolerance of populations and of the other outputs of a solve.
SOLVE_ATOL = 1e-8
# Solver tolerances far below SOLVE_ATOL, so that the stored numbers do not depend on the platform.
SOLVER_RTOL, SOLVER_ATOL = 1e-12, 1e-14
# Instants in ns where the coefficient of a time-dependent term is stored.
SAMPLE_TIMES = (0.0, 3.7, 15.0, 22.3)
FRAMES: dict[str, Any] = {"lab": "lab", "rotating": "rotating"}
APPROXIMATIONS = {"RWA": RWA, "Exact": Exact}


# ── Encoding ────────────────────────────────────────────────────────


def to_array(value: Any) -> np.ndarray:
    """Return a backend operator, state or array as a NumPy array."""
    if hasattr(value, "to_dense"):
        value = value.to_dense()
    elif hasattr(value, "full"):
        value = value.full()
    elif hasattr(value, "to_numpy"):
        value = value.to_numpy()
    return np.asarray(value)


def numbers(value: Any, *, atol: float | None = None, scale: float | None = None) -> dict[str, Any]:
    """Encode an array with its absolute tolerance, by default RTOL times its largest magnitude."""
    array = to_array(value)
    if atol is None:
        if scale is None:
            scale = float(np.max(np.abs(array))) if array.size else 0.0
        atol = RTOL * float(scale) if scale else ZERO_ATOL
    encoded: dict[str, Any] = {"atol": float(atol), "real": np.real(array).astype(float).tolist()}
    if np.iscomplexobj(array):
        encoded["imag"] = np.imag(array).astype(float).tolist()
    return encoded


def matrix(value: Any, *, atol: float | None = None) -> dict[str, Any]:
    """Encode a matrix by its nonzero entries, with RTOL times its largest magnitude as tolerance."""
    array = np.asarray(to_array(value), dtype=complex)
    largest = float(np.max(np.abs(array))) if array.size else 0.0
    if atol is None:
        atol = RTOL * largest if largest else ZERO_ATOL
    rows, cols = np.nonzero(np.abs(array) > 0.1 * atol)
    values = array[rows, cols]
    return {
        "atol": float(atol),
        "shape": list(array.shape),
        "rows": rows.tolist(),
        "cols": cols.tolist(),
        "real": values.real.tolist(),
        "imag": values.imag.tolist(),
    }


def is_numbers(node: Any) -> bool:
    """Return True for a node that numbers() or matrix() encoded."""
    return isinstance(node, dict) and "atol" in node


def decode(node: dict[str, Any]) -> np.ndarray:
    """Return the array that numbers() or matrix() encoded."""
    if "rows" in node:
        array = np.zeros(node["shape"], dtype=complex)
        array[node["rows"], node["cols"]] = np.asarray(node["real"]) + 1j * np.asarray(node["imag"])
        return array
    array = np.asarray(node["real"], dtype=float)
    if "imag" in node:
        return array + 1j * np.asarray(node["imag"], dtype=float)
    return array


def up_to_state_signs(matrices: dict[str, Any]) -> dict[str, Any]:
    """Mark matrices that share a dressed basis whose vector signs the model does not define."""
    return {"state_signs": "free", "matrices": matrices}


def _scalar(value: Any, **kwargs: Any) -> dict[str, Any] | None:
    return None if value is None else numbers(np.asarray(value).reshape(-1), **kwargs)


# ── Chips ───────────────────────────────────────────────────────────


def transmon_resonator(**chip_options: Any) -> Chip:
    """Return a transmon with a readout resonator, a charge line and a loss channel on each device."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q", T1=1000.0, thermal_occupation=0.05)
    r = Resonator(freq=7.0, levels=4, label="r", T1=100.0)
    chip = Chip([q, r], [Capacitive(q, r, g=0.08, label="qr")], **chip_options)
    chip.wire(ChargeDrive(q, label="xy"))
    return chip


def two_transmons(**chip_options: Any) -> Chip:
    """Return two coupled transmons, each with a charge line."""
    q1 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q1")
    q2 = DuffingTransmon(freq=5.2, anharmonicity=-0.22, levels=3, label="q2")
    chip = Chip([q1, q2], [Capacitive(q1, q2, g=0.01, label="g")], **chip_options)
    chip.wire(ChargeDrive(q1, label="xy1"), ChargeDrive(q2, label="xy2"))
    return chip


def charge_transmon(**chip_options: Any) -> Chip:
    """Return one charge-basis transmon in its eigenbasis, with a charge line.

    The drive operator in the eigenbasis holds the sign of each eigenvector. At
    n_g = 0.25 the largest component of each kept eigenvector exceeds the next
    one by more than 4e-4, so no sign depends on rounding, and the signs are
    compared as stored.
    """
    q = ChargeBasisTransmon(E_C=0.25, E_J=12.5, n_g=0.25, levels=4, num_basis=21, basis="eigen", label="q")
    chip = Chip([q], **chip_options)
    chip.wire(ChargeDrive(q, label="xy"))
    return chip


def ported_resonator(*, phase_shifted: bool = False, **chip_options: Any) -> Chip:
    """Return a lossy resonator behind one exposed port, optionally with a phase shifter before the port.

    The phase shifter changes the scattering matrix and leaves the Hamiltonian
    and the ordered collapse operators as they are.
    """
    r = Resonator(freq=6.0, levels=4, label="r", T1=2000.0, thermal_occupation=0.2)
    network = PortNetwork(label="line")
    port = network.port("coupler", target=r, rate=0.02)
    if phase_shifted:
        shifter = network.phase_shift("shifter", phase=0.7)
        network.cascade(shifter, port)
        network.expose("feedline", input=shifter, output=port)
    else:
        network.expose("feedline", at=port)
    return Chip([r], port_network=network, **chip_options)


def bus_pair(**chip_options: Any) -> Chip:
    """Return two transmons joined through a bus resonator."""
    q1 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q1")
    q2 = DuffingTransmon(freq=5.3, anharmonicity=-0.22, levels=3, label="q2")
    bus = Resonator(freq=6.5, levels=3, label="bus")
    couplings = [Capacitive(q1, bus, g=0.06, label="g1"), Capacitive(q2, bus, g=0.05, label="g2")]
    return Chip([q1, q2, bus], couplings, **chip_options)


def cutoff_pair(**chip_options: Any) -> Chip:
    """Return two three-level transmons that keep 3 of their 9 product states under ExcitationCutoff(1)."""
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="a")
    b = DuffingTransmon(freq=5.2, anharmonicity=-0.25, levels=3, label="b")
    return Chip([a, b], [Capacitive(a, b, g=0.01, label="g")], space=ExcitationCutoff(1), **chip_options)


def feedline(**chip_options: Any) -> Chip:
    """Return three resonators in a cascade on one feedline, whose shared decay is one collapse operator."""
    modes = [Resonator(freq=7.0 + 0.1 * index, levels=2, label=f"r{index + 1}") for index in range(3)]
    network = PortNetwork(label="line")
    ports = [
        network.port(f"{mode.label}_port", target=mode, rate=0.01 * (index + 1)) for index, mode in enumerate(modes)
    ]
    network.cascade(*ports)
    network.expose("feedline", input=ports[0].input, output=ports[-1].output)
    return Chip(modes, port_network=network, **chip_options)


def identical_pair(*, coupled: bool, **chip_options: Any) -> Chip:
    """Return two identical transmons, uncoupled or with a symmetric coupling.

    Uncoupled, the levels with exchanged labels are exactly degenerate. Coupled,
    the two largest components of each symmetric and antisymmetric vector tie,
    so the sign of that vector depends on the machine.
    """
    q1 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q1")
    q2 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q2")
    couplings = [Capacitive(q1, q2, g=0.03, label="g")] if coupled else []
    return Chip([q1, q2], couplings, **chip_options)


def resonator_ring(**chip_options: Any) -> Chip:
    """Return three identical resonators with equal couplings, whose static matrix is not diagonal.

    The symmetry of the ring gives twofold levels, exactly degenerate also
    with the counter-rotating terms. Inside such a level the eigenvectors and
    their labels depend on the eigensolver.
    """
    modes = [Resonator(freq=6.0, levels=2, label=f"r{index + 1}") for index in range(3)]
    couplings = [
        Capacitive(modes[a], modes[b], g=0.05, label=f"g{a + 1}{b + 1}") for a, b in ((0, 1), (1, 2), (0, 2))
    ]
    return Chip(modes, couplings, **chip_options)


def cascade_pair(**chip_options: Any) -> Chip:
    """Return two resonators in a zero-phase cascade from a to b, which generates an exchange term."""
    a = Resonator(freq=5.0, levels=3, label="a")
    b = Resonator(freq=5.4, levels=3, label="b")
    network = PortNetwork(label="line")
    port_a = network.port("a_port", target=a, rate=0.04)
    port_b = network.port("b_port", target=b, rate=0.03)
    network.cascade(port_a, port_b)
    network.expose("feedline", input=port_a.input, output=port_b.output)
    return Chip([a, b], port_network=network, **chip_options)


def readout_pair(**chip_options: Any) -> Chip:
    """Return a three-level transmon and a three-level resonator, the second chip of the statics gradient."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=6.0, levels=3, label="r")
    return Chip([q, r], [Capacitive(q, r, g=0.06, label="qr")], **chip_options)


# ── Resolved models ─────────────────────────────────────────────────


def _channel(channel: Any) -> dict[str, Any]:
    collapse = channel.collapse
    return {
        "key": channel.key,
        "accessibility": channel.accessibility,
        "source": collapse.source,
        "channel": collapse.channel,
        "parameter_paths": list(collapse.parameter_paths),
        "phase": _scalar(collapse.phase),
        "rate": _scalar(collapse.rate),
        "frame_frequency": _scalar(collapse.frame_frequency),
        "input_occupation": _scalar(channel.input_occupation),
        "coupling": matrix(channel.coupling),
    }


def _dropped(term: Any) -> dict[str, Any]:
    return {
        "source": term.source,
        "operator": term.operator,
        "reason": term.reason,
        "band_weights": None if term.band_weights is None else list(term.band_weights),
        "amplitude": _scalar(term.amplitude),
        "frequency": _scalar(term.frequency),
        "frame_frequency": _scalar(term.frame_frequency),
    }


def _samples(signal: Any) -> dict[str, Any]:
    return numbers(np.asarray([signal.evaluate(time, xp=np) for time in SAMPLE_TIMES], dtype=complex))


def resolved_model(engine: Any) -> dict[str, Any]:
    """Encode every term of a resolved model: the SLH triple, the frame and the dropped terms."""
    slh = engine.slh
    frame = engine.resolved_frame
    space = engine.excitation_space
    hints = {key: _scalar(value) for key, value in sorted(engine.metadata.items()) if isinstance(value, float)}
    return {
        "dims": list(engine.dims),
        "retained_labels": None if space is None else [list(label) for label in space.labels],
        "frame_mode": frame.mode,
        "frame_frequencies": {label: _scalar(value) for label, value in frame.frequencies.items()},
        "scattering": numbers(np.asarray(slh.S, dtype=complex)),
        "channels": [_channel(channel) for channel in slh.channels],
        "static_terms": [
            {"origin": term.origin, "coefficient": _scalar(term.coefficient), "operator": matrix(term.operator)}
            for term in engine.static_terms
        ],
        "dynamic_terms": [
            {
                "origin": term.origin,
                "tag": term.tag,
                "operator": matrix(term.operator),
                "coefficient": _samples(term.time_dependence.signal),
            }
            for term in engine.dynamic_terms
        ],
        "coherent_inputs": [
            {
                "exposure": source.exposure,
                "source_label": source.source_label,
                "beta": _samples(source.beta),
                "reference_beta": _samples(source.reference_beta),
            }
            for source in engine.coherent_inputs
        ],
        "dropped_terms": [_dropped(term) for term in engine.dropped_terms],
        "solver_hints": hints,
    }


def _each_frame_and_approximation(resolve: Callable[..., Any], frames: dict[str, Any]) -> dict[str, Any]:
    return {
        f"{frame_name}/{name}": resolved_model(resolve(frame=frame, approximation=approximation()))
        for frame_name, frame in frames.items()
        for name, approximation in APPROXIMATIONS.items()
    }


def chip_resolve(build: Callable[..., Chip], frames: dict[str, Any] = FRAMES, **options: Any) -> dict[str, Any]:
    """Encode chip.resolve() in each frame, with RWA and with Exact."""
    return _each_frame_and_approximation(build(**options).resolve, frames)


def unresolved_text(build: Callable[..., Chip]) -> dict[str, Any]:
    """Return the text of the chip's Hamiltonian as defined."""
    return {"latex": build().unresolved_hamiltonian().latex()}


# ── Statics ─────────────────────────────────────────────────────────


def statics(build: Callable[..., Chip], *, shifts: tuple[tuple[str, str], ...] = (), **options: Any) -> dict[str, Any]:
    """Encode the dressed spectrum with its labels, the device frequencies, the Kerr matrix and the shifts.

    A Kerr entry or a shift is a difference of dressed energies, so it carries
    the absolute tolerance of the largest device frequency.
    """
    chip = build(approximation=Exact(), **options)
    dressed = chip.dress()
    frequencies = np.asarray([chip.freq(device) for device in chip.devices], dtype=float)
    scale = float(np.max(np.abs(frequencies)))
    kerr = chip.kerr_matrix()
    encoded = {
        "energies": numbers(np.asarray(chip.dressed_spectrum(), dtype=float)),
        "labels": [list(label) for _, label in sorted(dressed.bare_labels_by_dressed_index.items())],
        "frequencies": numbers(frequencies),
        "kerr_labels": list(kerr.labels),
        "kerr_matrix": numbers(np.asarray(kerr.values, dtype=float), scale=scale),
    }
    if shifts:
        values = [chip.dispersive_shift(a, b) for a, b in shifts]
        pairs = [list(pair) for pair in shifts]
        encoded["dispersive_shifts"] = {"pairs": pairs, "values": numbers(values, scale=scale)}
    return encoded


def cutoff_statics(**options: Any) -> dict[str, Any]:
    """Encode the energies by label that a chip under an excitation cutoff can report."""
    chip = cutoff_pair(approximation=Exact(), **options)
    labels = [{"a": 0, "b": 0}, {"a": 1, "b": 0}, {"a": 0, "b": 1}]
    return {
        "labels": [[label["a"], label["b"]] for label in labels],
        "energies": numbers([chip.energy(label) for label in labels]),
        "frequencies": numbers([chip.freq(device) for device in chip.devices]),
    }


def _subspaces(energies: np.ndarray) -> list[list[int]]:
    """Group the indices of ascending energies that agree to RTOL times the largest energy."""
    gap = RTOL * float(np.max(np.abs(energies)))
    groups = [[0]]
    for index in range(1, len(energies)):
        if energies[index] - energies[index - 1] <= gap:
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


def _labelled_order(chip: Chip) -> tuple[np.ndarray, list[tuple[int, ...]], list[list[int]], np.ndarray, np.ndarray]:
    """Return the dressed states in energy order, with each degenerate subspace ordered by its bare labels.

    The result holds the energies, the labels, the positions of each subspace,
    the eigenvectors as columns and the permutation from the dressed order.
    """
    dressed = chip.dress()
    energies = np.asarray(to_array(dressed.eigenvalues), dtype=float).reshape(-1)
    labels = [tuple(label) for _, label in sorted(dressed.bare_labels_by_dressed_index.items())]
    order: list[int] = []
    groups = []
    for group in _subspaces(energies):
        ordered = sorted(group, key=lambda index: labels[index])
        groups.append(list(range(len(order), len(order) + len(ordered))))
        order.extend(ordered)
    permutation = np.asarray(order)
    vectors = np.asarray(to_array(dressed.eigenvector_matrix), dtype=complex)[:, permutation]
    return energies[permutation], [labels[index] for index in order], groups, vectors, permutation


def degenerate_spectrum(*, coupled: bool, **options: Any) -> dict[str, Any]:
    """Encode the energies, the labels and the projector onto each subspace of equal energy.

    Inside a subspace the states are listed in the order of their bare labels,
    so the entry does not depend on the order that an eigensolver returns. No
    eigenvector is stored. In the coupled pair, a symmetric and an
    antisymmetric state overlap equally with two bare states, so rounding
    decides which of the two labels each one gets. Its labels are stored
    with their levels sorted, which the exchange of the devices leaves as it is.
    """
    chip = identical_pair(coupled=coupled, approximation=Exact(), **options)
    energies, labels, groups, vectors, _ = _labelled_order(chip)
    return {
        "energies": numbers(energies),
        "subspaces": [
            {
                "labels": [sorted(labels[index]) if coupled else list(labels[index]) for index in group],
                "projector": matrix(vectors[:, group] @ vectors[:, group].conj().T, atol=RTOL),
            }
            for group in groups
        ],
    }


def ring_spectrum(**options: Any) -> dict[str, Any]:
    """Encode the energies of the resonator ring and the projector onto each subspace of equal energy.

    No label and no eigenvector is stored, since the eigensolver chooses them
    inside a twofold level.
    """
    energies, _, groups, vectors, _ = _labelled_order(resonator_ring(approximation=Exact(), **options))
    projectors = [matrix(vectors[:, group] @ vectors[:, group].conj().T, atol=RTOL) for group in groups]
    return {"energies": numbers(energies), "dimensions": [len(group) for group in groups], "projectors": projectors}


def cascade_exchange() -> dict[str, Any]:
    """Encode the element <01|H|10> in GHz of the Hamiltonian that the cascade generates.

    Its sign follows the direction of the cascade, and the dressed frequencies
    do not depend on it. The analytic value is -i sqrt(rate_a rate_b) / (4 pi).
    """
    engine = cascade_pair().resolve(frame="lab", approximation=Exact())
    (term,) = [term for term in engine.static_terms if term.origin == "network"]
    generated = np.asarray(to_array(term.operator), dtype=complex) * term.coefficient / (2 * np.pi)
    # With three levels on each resonator, |10> is product state 3 and |01> is product state 1.
    return {"element_01_10": numbers(np.asarray([generated[1, 3]]))}


def dressed_operators(*, coupled: bool, **options: Any) -> dict[str, Any]:
    """Encode operator_in_dressed_basis for local operators of both devices.

    The rows and columns follow the state order of degenerate_spectrum(). The
    matrices are stored up to the sign of each dressed state.
    """
    chip = identical_pair(coupled=coupled, approximation=Exact(), **options)
    permutation = _labelled_order(chip)[4]
    matrices = {}
    for device, operator in (("q1", "a"), ("q1", "n"), ("q2", "a")):
        transformed = np.asarray(to_array(chip.operator_in_dressed_basis(device, operator)), dtype=complex)
        matrices[f"{device}.{operator}"] = matrix(transformed[np.ix_(permutation, permutation)])
    return {"operators": up_to_state_signs(matrices)}


def bus_elimination(**options: Any) -> dict[str, Any]:
    """Encode the chip that the elimination of the bus returns: its frequencies, exchange coupling and added term."""
    chip = bus_pair(**options)
    result = eliminate(chip, "bus")
    reduced = result.chip
    (coupling,) = reduced.couplings
    (term,) = reduced.to_dict()["effective_terms"]
    hamiltonian = np.asarray(term["hamiltonian"]["real"]) + 1j * np.asarray(term["hamiltonian"]["imag"])
    return {
        "devices": [device.label for device in reduced.devices],
        "coupling_label": coupling.label,
        "exchange_coupling": numbers([reduced.parameters[f"{coupling.label}.g"]]),
        "effective_hamiltonian": matrix(hamiltonian),
        "frequencies": numbers([reduced.freq(device) for device in reduced.devices]),
        "energies": numbers(np.asarray(reduced.dressed_spectrum(), dtype=float)),
    }


# ── Solves ──────────────────────────────────────────────────────────


def _solver_options(backend: str, *, sampled: bool = False) -> dict[str, Any]:
    """Return tight integrator options.

    At these tolerances QuTiP evaluates an envelope as a callable. With sampled
    set, the tolerances are 100 times looser, where QuTiP interpolates samples
    of the envelope as it does by default.
    """
    factor = 100.0 if sampled else 1.0
    if backend == "dynamiqs":
        import dynamiqs as dq

        return {"method": dq.method.Dopri8(rtol=SOLVER_RTOL * factor, atol=SOLVER_ATOL * factor)}
    return {"method": "vern9", "rtol": SOLVER_RTOL * factor, "atol": SOLVER_ATOL * factor}


def _gaussian_pulse(build: Callable[..., Chip], line: str, **options: Any) -> tuple[Chip, QuantumSequence]:
    chip = build(**options)
    sequence = QuantumSequence(chip)
    sequence.schedule(line, envelope=Gaussian(duration=30.0, sigmas=3.0, amplitude=0.02))
    return chip, sequence


def pulse_resolve(build: Callable[..., Chip], line: str, **options: Any) -> dict[str, Any]:
    """Encode sequence.resolve() for one 30 ns Gaussian pulse in each frame, with RWA and with Exact."""
    return _each_frame_and_approximation(_gaussian_pulse(build, line, **options)[1].resolve, FRAMES)


def pulse_populations(
    build: Callable[..., Chip], line: str, *, backend: str, sampled: bool = False
) -> dict[str, Any]:
    """Encode the final populations of one 30 ns Gaussian pulse from the ground state."""
    chip, sequence = _gaussian_pulse(build, line, backend=backend)
    options = _solver_options(backend, sampled=sampled)
    result = sequence.simulate(tlist=np.asarray([0.0, 30.0]), states="final", options=options)
    state = np.asarray(to_array(result.final_state), dtype=complex)
    populations = np.abs(state.reshape(-1)) ** 2 if 1 in state.shape else np.real(np.diag(state))
    return {
        "solver": result.solver,
        "product_state_populations": numbers(populations, atol=SOLVE_ATOL),
        "level_populations": {
            device.label: numbers(
                [result.final_population(device, level) for level in range(dimension)], atol=SOLVE_ATOL
            )
            for device, dimension in zip(chip.devices, chip.dims)
        },
    }


def steady_state(build: Callable[..., Chip], *, backend: str) -> dict[str, Any]:
    """Encode the thermal steady state, which is not the ground state."""
    result = build(backend=backend).steadystate()
    return {"state": numbers(np.asarray(to_array(result.state), dtype=complex), atol=SOLVE_ATOL)}


def vna_point(*, backend: str) -> dict[str, Any]:
    """Encode the reflection of the ported resonator at one probe frequency near its resonance."""
    from quchip import VNA

    vna = VNA(ported_resonator(backend=backend))
    response = vna.sweep([6.001])
    return {"ports": list(response.ports), "scattering": numbers(np.asarray(response.matrix, dtype=complex))}


def _driven_port(**options: Any) -> tuple[QuantumSequence, Any]:
    chip = ported_resonator(**options)
    assert chip.port_network is not None
    (plane,) = chip.port_network.external_ports
    sequence = QuantumSequence(chip)
    sequence.schedule(plane.input, envelope=Square(duration=4.0, amplitude=0.3), freq=6.0, phase=0.2)
    return sequence, plane


def driven_port_resolve() -> dict[str, Any]:
    """Encode sequence.resolve() for a coherent drive on the port, with the incident field that it records."""
    sequence, _ = _driven_port()
    return _each_frame_and_approximation(sequence.resolve, FRAMES)


def driven_port_output(*, backend: str) -> dict[str, Any]:
    """Encode the output amplitude of one 4 ns solve with a coherent drive on the port."""
    sequence, plane = _driven_port(backend=backend)
    result = sequence.simulate(
        tlist=np.linspace(0.0, 4.0, 5), e_ops={plane: plane.output}, options=_solver_options(backend)
    )
    return {"amplitude": numbers(np.asarray(result.output(plane).amplitude, dtype=complex), atol=SOLVE_ATOL)}


def statics_gradient(build: Callable[..., Chip], paths: tuple[str, ...], first: str, second: str) -> dict[str, Any]:
    """Encode the JAX derivatives of the first device's dressed frequency and of the dispersive shift."""
    import jax
    import jax.numpy as jnp

    chip = build(backend="dynamiqs", approximation=Exact())
    point = jnp.asarray([chip.parameters[path] for path in paths], dtype=float)

    def observables(values: Any) -> Any:
        rebound = chip.with_params(dict(zip(paths, values)))
        return jnp.stack([rebound.freq(first), rebound.dispersive_shift(first, second)])

    jacobian = np.asarray(jax.jacrev(observables)(point), dtype=float)
    return {
        "parameter_paths": list(paths),
        "frequency": numbers(jacobian[0]),
        "dispersive_shift": numbers(jacobian[1]),
    }


# ── Entries ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Entry:
    """One computed result and the name of the stored reference that it is compared with.

    Two entries can share one reference, for instance the same statics for a
    chip on QuTiP and for a chip on dynamiqs.
    """

    name: str
    compute: Callable[[], dict[str, Any]]
    reference: str
    needs_dynamiqs: bool = False


def _entries() -> dict[str, Entry]:
    entries: list[Entry] = []

    def add(
        reference: str, compute: Callable[..., dict[str, Any]], *args: Any, both: bool = False, **kwargs: Any
    ) -> None:
        """Add a result on the default backend and, if both is set, the same reference for a dynamiqs chip."""
        entries.append(Entry(reference, partial(compute, *args, **kwargs), reference))
        if both:
            on_dynamiqs = partial(compute, *args, backend="dynamiqs", **kwargs)
            entries.append(Entry(f"{reference}@dynamiqs", on_dynamiqs, reference, True))

    def add_per_backend(reference: str, compute: Callable[..., dict[str, Any]], *args: Any) -> None:
        """Add a solve, whose numbers are stored for each backend."""
        for backend in ("qutip", "dynamiqs"):
            name = f"{reference}/{backend}"
            entries.append(Entry(name, partial(compute, *args, backend=backend), name, backend == "dynamiqs"))

    chips: dict[str, tuple[Callable[..., Chip], tuple[tuple[str, str], ...]]] = {
        "transmon_resonator": (transmon_resonator, (("q", "r"),)),
        "two_transmons": (two_transmons, (("q1", "q2"),)),
        "charge_transmon": (charge_transmon, ()),
        "ported_resonator": (ported_resonator, ()),
        "bus_pair": (bus_pair, (("q1", "bus"), ("q2", "bus"), ("q1", "q2"))),
    }
    for name, (build, shifts) in chips.items():
        add(f"{name}/unresolved", unresolved_text, build)
        add(f"{name}/statics", statics, build, shifts=shifts, both=True)
        add(f"{name}/resolve", chip_resolve, build, both=True)

    add("transmon_resonator/pulse_resolve", pulse_resolve, transmon_resonator, "xy")
    add("two_transmons/pulse_resolve", pulse_resolve, two_transmons, "xy1")
    add("charge_transmon/pulse_resolve", pulse_resolve, charge_transmon, "xy")
    add_per_backend("transmon_resonator/pulse", pulse_populations, transmon_resonator, "xy")
    add_per_backend("two_transmons/pulse", pulse_populations, two_transmons, "xy1")
    add("two_transmons/pulse_sampled/qutip", pulse_populations, two_transmons, "xy1", backend="qutip", sampled=True)
    add_per_backend("transmon_resonator/steady_state", steady_state, transmon_resonator)
    add_per_backend("ported_resonator/steady_state", steady_state, ported_resonator)
    add_per_backend("ported_resonator/vna", vna_point)
    add("ported_resonator/drive_resolve", driven_port_resolve)
    add_per_backend("ported_resonator/drive_output", driven_port_output)
    add("bus_pair/eliminate", bus_elimination, both=True)
    for name, build, paths, devices in (
        ("two_transmons", two_transmons, ("q1.freq", "q1.anharmonicity", "q2.freq", "g.g"), ("q1", "q2")),
        ("readout_pair", readout_pair, ("q.freq", "q.anharmonicity", "r.freq", "qr.g"), ("q", "r")),
    ):
        gradient = f"{name}/statics_gradient/dynamiqs"
        entries.append(Entry(gradient, partial(statics_gradient, build, paths, *devices), gradient, True))

    add("phase_shifted_port/resolve", chip_resolve, ported_resonator, phase_shifted=True)
    add("cutoff_pair/statics", cutoff_statics, both=True)
    add("cutoff_pair/resolve", chip_resolve, cutoff_pair, both=True)
    # The three resonators differ in frequency, so their cascade is static only in a frame that they share.
    add("feedline/resolve", chip_resolve, feedline, frames={"lab": "lab", "common": 7.1})
    for name, coupled in (("uncoupled_pair", False), ("symmetric_pair", True)):
        add(f"{name}/spectrum", degenerate_spectrum, coupled=coupled, both=True)
        add(f"{name}/dressed_operators", dressed_operators, coupled=coupled)
    add("resonator_ring/spectrum", ring_spectrum, both=True)
    add("cascade_pair/statics", statics, cascade_pair, both=True)
    add("cascade_pair/resolve", chip_resolve, cascade_pair, frames={"lab": "lab", "common": 5.2})
    add("cascade_pair/generated_exchange", cascade_exchange)
    return {entry.name: entry for entry in entries}


ENTRIES = _entries()


# ── Writing ─────────────────────────────────────────────────────────


def _dump(node: Any, depth: int = 0) -> str:
    """Serialize with one line for each field of each entry, and compact numbers below."""
    if isinstance(node, dict) and depth < 3 and not is_numbers(node):
        pad = " " * (depth + 1)
        items = [f"{pad}{json.dumps(key)}: {_dump(value, depth + 1)}" for key, value in node.items()]
        return "{\n" + ",\n".join(items) + "\n" + " " * depth + "}" if items else "{}"
    return json.dumps(node, separators=(",", ":"))


def load_references() -> dict[str, Any]:
    """Return the stored references by name."""
    return json.loads(REFERENCE_PATH.read_text())["references"]


def write_references(names: list[str] | None = None) -> list[str]:
    """Compute the named references, or all of them, and write the file again."""
    selected = sorted({entry.reference for entry in ENTRIES.values()}) if not names else names
    references = load_references() if names else {}
    for reference in selected:
        entry = ENTRIES.get(reference)
        if entry is None or entry.reference != reference:
            raise SystemExit(f"No reference is named {reference!r}. Use --list to see the names.")
        references[reference] = entry.compute()
    document = {
        "written_by": "tools/write_refactor_references.py",
        "references": {name: references[name] for name in sorted(references)},
    }
    REFERENCE_PATH.write_text(_dump(document) + "\n")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("names", nargs="*", help="references to write again; all of them when none is given")
    parser.add_argument("--list", action="store_true", help="print the reference names and exit")
    args = parser.parse_args()
    if args.list:
        print("\n".join(sorted({entry.reference for entry in ENTRIES.values()})))
        return
    for name in write_references(args.names):
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
