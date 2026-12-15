"""Local device elimination reads only a patch and agrees with the full-chip reduction."""

from math import prod

import numpy as np
import pytest

from quchip import (
    Capacitive,
    ChargeDrive,
    Chip,
    ControlEquipment,
    DuffingTransmon,
    Gaussian,
    PortNetwork,
    QuantumSequence,
    Resonator,
    RWA,
    Square,
    VNA,
    eliminate,
)
from quchip.chip.effective import OperatorProjection


def _ring(n, *, noise=True, backend=None, ports=False):
    """Transmons in a ring with a coupling resonator between neighbours and one readout each."""
    qs = [DuffingTransmon(freq=5.32 - 0.07 * i, anharmonicity=-0.26, levels=3, label=f"q{i}",
                          T1=40e3 + 1e3 * i if noise else None) for i in range(n)]
    cs = [Resonator(freq=6.30 + 0.02 * i, levels=2, label=f"c{i}", T1=20e3 if noise else None) for i in range(n)]
    rs = [Resonator(freq=6.56 + 0.05 * i, levels=2, label=f"r{i}", T1=1e3 + 10 * i if noise else None)
          for i in range(n)]
    couplings = []
    for i in range(n):
        j = (i + 1) % n
        couplings += [Capacitive(qs[i], cs[i], g=0.03, label=f"q{i}_c{i}"),
                      Capacitive(qs[j], cs[i], g=0.03, label=f"q{j}_c{i}"),
                      Capacitive(qs[i], rs[i], g=0.04, label=f"q{i}_r{i}")]
    network = None
    if ports:
        network = PortNetwork(label="lines")
        for i in range(n):
            network.port(f"p{i}", target=rs[i], rate=0.002 + 0.001 * i)
    return Chip(qs + cs + rs, couplings, frame=5.2, approximation=RWA(), port_network=network,
                **({"backend": backend} if backend else {}))


def _model(chip):
    """Return the lab-frame Hamiltonian, the summed rate-weighted L†L and the jump term on |psi><phi|.

    psi and phi are random states.
    """
    resolved = chip.resolve(frame="lab")
    hamiltonian = np.asarray(resolved.hamiltonian().matrix())
    rng = np.random.default_rng(3)
    psi, phi = rng.normal(size=(2, len(hamiltonian))) + 1j * rng.normal(size=(2, len(hamiltonian)))
    loss = np.zeros_like(hamiltonian)
    jumps = np.zeros_like(hamiltonian)
    for term in resolved.collapse_terms:
        jump = np.asarray(term.operator.to_dense())
        loss = loss + complex(term.rate) * jump.conj().T @ jump
        jumps = jumps + complex(term.rate) * np.outer(jump @ psi, (jump @ phi).conj())
    return hamiltonian, loss, jumps


def _wire_readouts(chip, directions):
    """Put the readouts on one or two counter-propagating lines with a reference delay."""
    network = PortNetwork(label="feedline")
    readouts = [device for device in chip.devices if device.label.startswith("r")]
    for direction in range(directions):
        ordered = readouts if direction == 0 else readouts[::-1]
        ports = [network.port(f"p{direction}_{readout.label}", target=readout,
                              rate=0.012 / directions, phase=0.2 * index)
                 for index, readout in enumerate(ordered)]
        cable = network.phase_shift(f"cable{direction}", phase=0.17)
        delay = network.delay(f"delay{direction}", duration=0.125)
        network.cascade(*ports, cable, delay.input_terminal("1"))
        network.expose(f"feed{direction}", input=ports[0].input, output=delay.output_terminal("2"))
    return Chip(chip.devices, chip.couplings, port_network=network, frame=chip.frame,
                approximation=chip.approximation)


def test_shared_feedline_local_reduction_matches_full_dynamics():
    """Local maps retain the full Hamiltonian, dissipator and complex scattering on a two-way shared line."""
    sites, directions = 2, 2
    independent = _ring(sites, ports=True)
    source = full = local = _wire_readouts(independent, directions)
    topology = source.port_network.to_dict()
    order = ([f"q{i}" for i in range(0, sites, 2)] + [f"c{i}" for i in range(sites)]
             + [f"q{i}" for i in range(1, sites, 2)])
    for target in order:
        independent = eliminate(independent, target, local=True).chip
        full = eliminate(full, target).chip
        local = eliminate(local, target, local=True).chip
        reference = next(terms for terms in independent.effective_terms if terms.label == f"retained_{target}")
        actual = next(terms for terms in local.effective_terms if terms.label == f"retained_{target}")
        assert actual.projection.source_labels == reference.projection.source_labels
        # Both routes use the same second-order SW generator, so only product-space
        # round-off differs. Each step also compares recycling on an off-diagonal state.
        _assert_same_model(full, local)
    np.testing.assert_allclose(_jumps(local), _jumps(full), rtol=0, atol=1e-12)
    assert local.port_network.to_dict() == topology
    frequencies = np.concatenate([float(full.freq(f"r{i}")) + np.linspace(-0.005, 0.005, 11)
                                  for i in range(sites)])
    # A 1e-12 GHz rounding error changes a resonant field by about 8π δf/κ,
    # or 2e-9 for the readouts' 0.012/ns external linewidth.
    np.testing.assert_allclose(VNA(local).sweep(frequencies).matrix, VNA(full).sweep(frequencies).matrix,
                               rtol=0, atol=2e-9)


def _assert_same_model(expected, actual, atol=1e-12):
    assert [d.label for d in actual.devices] == [d.label for d in expected.devices]
    for want, got in zip(_model(expected), _model(actual)):
        np.testing.assert_allclose(got, want, rtol=0, atol=atol)


def _on(operator, labels, order, dims):
    """Embed an operator on ``labels`` into the product space ``order`` with identities elsewhere."""
    rest = [label for label in order if label not in labels]
    full = np.kron(operator, np.eye(prod(dims[label] for label in rest)))
    current = list(labels) + rest
    shape = [dims[label] for label in current]
    axes = [current.index(label) for label in order]
    full = full.reshape(shape + shape).transpose(axes + [len(order) + axis for axis in axes])
    size = prod(dims[label] for label in order)
    return full.reshape(size, size)


def _isometry(rng, rows, columns):
    matrix = rng.normal(size=(rows, columns)) + 1j * rng.normal(size=(rows, columns))
    return np.linalg.qr(matrix)[0]


@pytest.mark.unit
def test_chained_projection_applies_its_parent_first_and_keeps_spectators():
    """The full product isometry reproduces both sequential projections with an untouched spectator."""
    rng = np.random.default_rng(7)
    dims = {"a": 3, "m": 2, "b": 2, "n": 2, "s": 2}
    parent = OperatorProjection(("a", "m"), (3, 2), ("a",), (3,), _isometry(rng, 6, 3))
    child = OperatorProjection(("a", "b", "n"), (3, 2, 2), ("a", "b"), (3, 2), _isometry(rng, 12, 6),
                               parents=(parent,))
    operator = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))

    matrix, labels, out_dims = child.transport(operator, ("a", "s"), (3, 2))

    # The chain lifts (a, b, s) through the child and then the parent.
    lift = np.kron(parent.embedding, np.eye(8)) @ np.kron(child.embedding, np.eye(2))
    source = _on(operator, ("a", "s"), ("a", "m", "b", "n", "s"), dims)
    assert labels == ("a", "b", "s") and out_dims == (3, 2, 2)
    np.testing.assert_allclose(matrix, lift.conj().T @ source @ lift, rtol=0, atol=1e-12)
    restored = OperatorProjection.from_dict(child.to_dict())
    np.testing.assert_allclose(restored.transport(operator, ("a", "s"), (3, 2))[0], matrix, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="Pass dims"):
        child.apply(operator, ("a", "s"))


@pytest.mark.unit
def test_projection_lineage_applies_overlapping_maps_in_order():
    """The second map reads m from the first map's targets, and a, which it does not read, is a spectator."""
    rng = np.random.default_rng(3)
    dims = {"a": 3, "m": 2, "b": 2}
    first = OperatorProjection(("a", "m"), (3, 2), ("a", "m"), (3, 2), _isometry(rng, 6, 6))
    second = OperatorProjection(("m", "b"), (2, 2), ("m",), (2,), _isometry(rng, 4, 2), parents=(first,))
    operator = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    source = _on(operator, ("a",), ("a", "m", "b"), dims)

    def expected(lift):
        # The lift maps (a, m) after both maps into (a, m, b). The result lists the targets of the second map first.
        matrix = (lift.conj().T @ source @ lift).reshape(3, 2, 3, 2)
        return matrix.transpose(1, 0, 3, 2).reshape(6, 6)

    matrix, labels, out_dims = second.transport(operator, ("a",), (3,))
    assert labels == ("m", "a") and out_dims == (2, 3)
    second_lift = np.kron(np.eye(3), second.embedding)
    np.testing.assert_allclose(matrix, expected(np.kron(first.embedding, np.eye(2)) @ second_lift), atol=1e-12)
    # An owner that the first map already holds in retained coordinates passes through the second map only.
    marked = OperatorProjection(("m", "b"), (2, 2), ("m",), (2,), second.embedding,
                                parents=(first.with_current_operators(("port:p",)),))
    np.testing.assert_allclose(marked.transport(operator, ("a",), (3,), "port:p")[0], expected(second_lift),
                               atol=1e-12)
    with pytest.raises(TypeError, match="parents"):
        OperatorProjection(("a", "b"), (3, 2), ("a",), (3,), _isometry(rng, 6, 3), parents=("a",))


def test_local_steps_reduce_a_ring_whose_full_space_does_not_fit_in_memory():
    chip = _ring(8, noise=False)
    assert chip.total_dim == 429_981_696
    order = [f"r{i}" for i in range(2, 8)] + ["c1"] + [f"{kind}{i}" for i in range(2, 8) for kind in "qc"]
    for target in order:
        chip = eliminate(chip, target, local=True).chip
    assert len(order) == 19
    assert [device.label for device in chip.devices] == ["q0", "q1", "c0", "r0", "r1"]
    assert chip.total_dim == 72


def _jumps(chip):
    """Return the jump part of the dissipator, the sum of rate * L ⊗ conj(L)."""
    jumps = 0.0
    for term in chip.resolve(frame="lab").collapse_terms:
        jump = np.asarray(term.operator.to_dense())
        jumps = jumps + complex(term.rate) * np.kron(jump, jump.conj())
    return jumps


def _final_state(chip, pump=False):
    sequence = QuantumSequence(chip)
    sequence.schedule("d0", envelope=Gaussian(duration=40.0, amplitude=0.02), freq=float(chip.freq("q0")))
    if pump:
        sequence.pump("q0_c1", envelope=Square(duration=40.0, amplitude=0.004), freq=0.98)
    result = sequence.simulate(tlist=np.linspace(0.0, 40.0, 41), dissipation=pump)
    return np.asarray(chip.backend.to_array(result.final_state))


def test_drive_on_a_dressed_survivor_matches_the_full_reduction():
    chip = _ring(2, noise=False)
    chip.connect(ControlEquipment([ChargeDrive(chip["q0"], label="d0")]))
    full = local = chip
    for target in ("r0", "c0", "r1"):
        full = eliminate(full, target).chip
        local = eliminate(local, target, local=True).chip
    np.testing.assert_allclose(_final_state(local), _final_state(full), rtol=0, atol=1e-8)


def test_local_reduction_keeps_small_resolved_lamb_shifts():
    """A small but resolved shift must not disappear under an energy-scale cutoff."""
    q = Resonator(freq=5.0, levels=2, label="q")
    r = Resonator(freq=6.0, levels=2, label="r")
    g = 1e-6
    chip = Chip([q, r], [Capacitive(q, r, g=g)])
    expected = g**2 / (q.freq - r.freq)
    for local in (False, True):
        frequency = float(eliminate(chip, "r", local=local).chip.freq("q"))
        np.testing.assert_allclose(frequency - q.freq, expected, rtol=0, atol=np.spacing(q.freq))
