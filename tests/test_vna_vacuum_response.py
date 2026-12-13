"""Weak-probe VNA of excitation-conserving chips through their one-excitation block."""
import jax
import numpy as np
import pytest

from quchip import RWA, VNA, Capacitive, Chip, DuffingTransmon, Exact, PortNetwork, Resonator, eliminate


def _readout_chip(alpha=-0.25, levels=3, *, approximation=RWA(), qubit_occupation=None, backend="qutip", g=0.06):
    qubit = DuffingTransmon(freq=5.0, anharmonicity=alpha, levels=levels, label="q", T1=2000.0, T2=1500.0,
                            thermal_occupation=qubit_occupation)
    resonator = Resonator(freq=6.0, levels=levels, label="r")
    network = PortNetwork(label="m")
    network.port("r", target=resonator, rate=0.05)
    return Chip([qubit, resonator], [Capacitive(qubit, resonator, g=g)], port_network=network,
                approximation=approximation, backend=backend)


def _feedline_chip(readouts, *, operators=None, backend="qutip"):
    resonators = [Resonator(freq=6.5 + 0.1 * index, levels=2, label=f"r{index}", internal_quality_factor=2e5)
                  for index in range(readouts)]
    qubits = [DuffingTransmon(freq=5.3 - 0.1 * index, anharmonicity=-0.26, levels=3, label=f"q{index}", T1=3e4)
              for index in range(readouts)]
    network = PortNetwork(label="feedline")
    ports = [network.port(resonator.label, target=resonator, rate=2 * np.pi * 0.002, operator=operator)
             for resonator, operator in zip(resonators, operators or (None,) * readouts, strict=True)]
    network.cascade(*ports)
    network.expose("feed", input=ports[0], output=ports[-1])
    couplings = [Capacitive(qubit, resonator, g=0.04) for qubit, resonator in zip(qubits, resonators)]
    return Chip([*qubits, *resonators], couplings, port_network=network, frame=5.2,
                approximation=RWA(), backend=backend)


def _sweep(chip, frequencies, **options):
    result = VNA(chip).sweep(frequencies, **options)
    return np.asarray(result.matrix)[:, 0, 0], result.diagnostics[0]["solver"]


FREQUENCIES = np.array([4.99, 5.0, 5.01, 5.99, 6.0, 6.01])


def test_chip_reduced_past_both_readout_modes_keeps_the_one_excitation_block():
    """Two transformed readout ports, one carried through a second elimination, keep the weak-probe route."""
    qubits = [DuffingTransmon(freq=freq, anharmonicity=-0.26, levels=2, label=label, T1=30000.0)
              for freq, label in ((5.326, "q1"), (5.192, "q2"))]
    bus = Resonator(freq=6.298, levels=2, label="bus")
    readouts = [Resonator(freq=freq, levels=2, label=label) for freq, label in ((6.558, "r1"), (6.657, "r2"))]
    network = PortNetwork(label="feed")
    for readout in readouts:
        network.port(f"p_{readout.label}", target=readout, rate=0.01)
    couplings = [Capacitive(qubit, bus, g=0.03) for qubit in qubits]
    couplings += [Capacitive(qubit, readout, g=0.04) for qubit, readout in zip(qubits, readouts, strict=True)]
    chip = Chip([*qubits, bus, *readouts], couplings, port_network=network, frame=5.2, approximation=RWA())
    reduced = eliminate(eliminate(chip, "r1", method="exact").chip, "r2", method="exact").chip
    frequencies = np.array([5.19, 5.25, 5.33])

    weak = VNA(reduced).sweep(frequencies)
    stationary = VNA(reduced).sweep(frequencies, options={})

    assert weak.diagnostics[0]["solver"] == "vacuum_response"
    np.testing.assert_allclose(np.asarray(weak.matrix), np.asarray(stationary.matrix), atol=1e-9)


def test_weak_probe_route_requires_a_stationary_vacuum():
    """Thermal excitation or counter-rotating terms leave the vacuum, so the compact route declines."""
    from quchip.engine.linear_response import try_build_weak_probe_problem

    _, route = _sweep(_readout_chip(qubit_occupation=0.05), FREQUENCIES[:2])
    assert route != "vacuum_response"
    assert try_build_weak_probe_problem(_readout_chip(approximation=Exact()), FREQUENCIES, plane_labels=("r",)) is None


@pytest.mark.validation
@pytest.mark.optional_backend
def test_traced_feedline_frequency_keeps_compact_response_and_correct_derivative():
    """RWA proves interaction conservation while a traced port frequency keeps guarded compact assembly."""
    pytest.importorskip("dynamiqs")
    import jax.numpy as jnp

    chip = _feedline_chip(2, backend="dynamiqs")
    reference = _feedline_chip(2)

    def response(frequency):
        result = VNA(chip.with_params({"r0.freq": frequency})).sweep(6.5007)
        assert result.diagnostics[0]["solver"] == "vacuum_response"
        return jnp.stack((result.s11.real, result.s11.imag))

    def independent(frequency):
        value = VNA(reference.with_params({"r0.freq": frequency})).sweep(6.5007).s11
        return np.array((value.real, value.imag))

    value, derivative = jax.jit(lambda f: jax.jvp(response, (f,), (jnp.ones_like(f),)))(jnp.asarray(6.5))
    step = 1e-7
    expected = (independent(6.5 + step) - independent(6.5 - step)) / (2 * step)
    # QuTiP solves the same one-excitation block. The bound covers round-off.
    np.testing.assert_allclose(value, independent(6.5), atol=1e-9)
    # Central difference of the QuTiP response. The bound covers its O(step²) error and round-off.
    np.testing.assert_allclose(derivative, expected, rtol=2e-5, atol=2e-7)
