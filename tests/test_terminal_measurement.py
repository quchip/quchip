"""Terminal detector models preserve quantum preparation and joint Born statistics."""
import warnings

import numpy as np
import pytest

from quchip import (
    Capacitive, Chip, DuffingTransmon, IQReadout, IQReceiver,
    PortNetwork, QuantumSequence, Resonator, VNA,
)
from quchip.results import SimulationBatchResult


def preparation(backend="qutip", *, mixed=False, states="final"):
    q = DuffingTransmon(freq=5., anharmonicity=-.2, levels=2, label="q")
    chip = Chip([q], backend=backend, frame="rotating")
    state = np.array([np.sqrt(.7), 1j*np.sqrt(.3)])[:, None]
    if mixed:
        state = chip.backend.from_array(state @ state.conj().T, dims=[list(chip.dims), list(chip.dims)])
    result = QuantumSequence(chip).simulate(tlist=[0., 1.], initial_state=state,
        states=states)
    return chip, q, result


@pytest.mark.parametrize("mixed", [False, True])
def test_bell_joint_measurement_and_custom_complex_bases(mixed):
    """Joint draws retain Bell correlations in energy and complex rotated local bases."""
    devices = [DuffingTransmon(freq=5+i, anharmonicity=-.2, levels=2, label=name)
               for i, name in enumerate(("a", "b"))]
    chip = Chip(devices, frame="rotating")
    state = np.array([1., 0., 0., 1.])[:, None]/np.sqrt(2)
    if mixed:
        state = chip.backend.from_array(state @ state.conj().T, dims=[list(chip.dims), list(chip.dims)])
    result = QuantumSequence(chip).simulate(tlist=[0., 1.], initial_state=state,
        partition=False)
    joint = result.measure(*devices)
    np.testing.assert_allclose(joint.probabilities, [.5, 0, 0, .5], atol=1e-10)
    assert set(np.asarray(joint.sample(500, seed=1).indices)) == {0, 3}
    y = np.array([[1, 1], [1j, -1j]])/np.sqrt(2)
    np.testing.assert_allclose(result.measure(*devices, basis={d: y for d in devices}).probabilities,
                               [0, .5, .5, 0], atol=1e-10)
    np.testing.assert_allclose(result.measure(devices[1]).probabilities, [.5, .5], atol=1e-10)


def test_assignment_orientation_and_conditional_iq_mixture():
    """Assignment columns and conditional mixture moments describe distinct detector models."""
    _, q, result = preparation()
    m = result.measure(q)
    assignment = np.array([[.9, .2], [.1, .8]])
    np.testing.assert_allclose(m.recorded_probabilities(assignment), [.69, .31])
    draws = m.sample(100_000, assignment=assignment, seed=7)
    for physical in (0, 1):
        conditional = np.asarray(draws.indices)[draws.physical_indices == physical]
        assert abs(np.mean(conditional == 1) - assignment[1, physical]) < .01
    readout = IQReadout([-1+.2j, 2-.4j], [[[.1, .02], [.02, .2]], [[.3, 0], [0, .1]]])
    draws = m.sample(100_000, readout=readout, seed=7)
    measured = np.stack((draws.iq.real, draws.iq.imag), axis=-1)
    np.testing.assert_allclose(np.mean(draws.iq), readout.mean(m.probabilities), atol=.015)
    np.testing.assert_allclose(np.cov(measured.T), readout.covariance(m.probabilities), atol=.015)
    with pytest.raises(ValueError, match="columns"):
        m.recorded_probabilities(assignment.T)
    with pytest.raises(ValueError, match="Choose"):
        m.sample(10, readout=readout, assignment=assignment)
    with pytest.raises(ValueError, match="one distribution"):
        m.sample(10, readout=IQReadout([1], np.eye(2)))
    with pytest.raises(ValueError):
        readout.means[0] = 99


def test_batch_coordinates_and_partitioned_measurement_avoid_joint_state(monkeypatch):
    """Partition probabilities combine only independent components and retain batch axes."""
    a = DuffingTransmon(freq=5., anharmonicity=-.2, levels=2, label="a")
    b = Resonator(freq=6., levels=3, label="b")
    chip = Chip([a, b], frame="rotating")
    result = QuantumSequence(chip).simulate(tlist=[0., 1.], initial_state={"a": 1, "b": 2})
    def forbidden(*args, **kwargs):
        raise AssertionError("Rebuilt an unnecessary joint state")
    monkeypatch.setattr(type(result), "final_state", property(forbidden))
    m = result.measure(b, a)
    assert m.outcomes == ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1))
    np.testing.assert_allclose(m.probabilities, [0, 0, 0, 0, 0, 1])
    _, q, single = preparation()
    batch = SimulationBatchResult([single, single], shape=(2,), axes=(("pulse.amplitude", [.1, .2]),))
    measured = batch.measure(q)
    assert measured.axes[0][0] == "pulse.amplitude"
    assert measured.sample(7).indices.shape == (7, 2)
    np.testing.assert_allclose(measured.probabilities, [[.7, .3], [.7, .3]])


def wired_result(*, backend="qutip", gain=100., noise=1., loss=.25, delay=0.):
    r = Resonator(freq=6., levels=2, label="r")
    net = PortNetwork()
    port = net.port("p", target=r, rate=.04)
    circ = net.circulator("circ")
    amp = net.amplifier("hemt", gain=gain, added_noise=noise)
    attenuator = net.attenuator("cable", eta=loss, thermal_occupation=.2)
    line = net.delay("delay", duration=delay)
    net.link(port, circ.port(2))
    net.link(circ.port(3), amp, attenuator, line)
    drive = net.expose("drive", at=circ.port(1))
    out = net.expose("out", at=line.port(2))
    chip = Chip([r], port_network=net, frame="rotating", backend=backend)
    result = QuantumSequence(chip).simulate(tlist=[0., 1.], states="final")
    return chip, out, drive, result


def test_wiring_readout_ignores_the_frame_of_the_chip():
    """The wiring does not depend on the frame, so an ambiguous rotating frame does not warn."""
    a, b = Resonator(freq=6.5, levels=2, label="a"), Resonator(freq=6.5, levels=2, label="b")
    net = PortNetwork()
    out = net.expose("out", at=net.port("p", target=a, rate=.04))
    chip = Chip([a, b], [Capacitive(a, b, g=.05)], port_network=net, frame="rotating")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        detector = IQReadout.from_wiring(chip, out, means=[-.01, .01], frequency=6.5, receiver=IQReceiver(1000))
    np.testing.assert_allclose(detector.means, [-.01, .01], atol=1e-15)


@pytest.mark.validation
@pytest.mark.parametrize("delay", [0., .123])
def test_wiring_readout_matches_vna_noise_and_captures_model(delay):
    """Coherent templates use the same downstream noise, gain and receiver as VNA."""
    chip, out, drive, result = wired_result(delay=delay)
    receiver = IQReceiver(1000)
    means = np.array([-.001-.002j, .001+.002j])
    detector = result.iq_readout(out, means=means, frequency=6., receiver=receiver)
    np.testing.assert_allclose(detector.means, 5*means*np.exp(-2j*np.pi*6*delay), atol=1e-12)
    direct = IQReadout.from_wiring(chip, out, means={out: means}, frequency=6., receiver=receiver)
    np.testing.assert_allclose(direct.means, detector.means, atol=1e-12)
    expected = (.25*(100+99/2)+.75*.2+1)/2000
    np.testing.assert_allclose(detector.iq_covariance[0], np.eye(2)*expected, atol=1e-12)
    # At resonance the cavity's reflected boundary field is -beta.
    stationary = VNA(chip).measure(6., -means[0], input=drive, outputs=[out])
    np.testing.assert_allclose(detector.means[0], stationary.mean(out), atol=2e-8)
    np.testing.assert_allclose(detector.iq_covariance[0], stationary.statistics(receiver=receiver).covariance(out),
                               atol=1e-10)
    np.testing.assert_allclose(sum(detector.contributions.values()), detector.iq_covariance[0])
    filtered = IQReceiver(1000, transfer=lambda f: (1+.4j)*np.exp(-((f-.003)/.01)**2))
    filtered_detector = result.iq_readout(out, means=means, frequency=6., receiver=filtered)
    filtered_vna = stationary.statistics(receiver=filtered)
    np.testing.assert_allclose(filtered_detector.means[0], filtered_vna.mean(out), atol=2e-8)
    np.testing.assert_allclose(filtered_detector.iq_covariance[0], filtered_vna.covariance(out), atol=1e-10)
    chip.disconnect_network()
    captured = result.iq_readout(out, means=means, frequency=6., receiver=receiver)
    np.testing.assert_allclose(captured.means, detector.means)
    np.testing.assert_allclose(captured.iq_covariance, detector.iq_covariance)


def test_jax_measurement_gradients_and_keyed_detector_sampling():
    """Born and mixture statistics retain analytical gradients; keyed labels are reproducible."""
    import jax
    import jax.numpy as jnp
    from quchip.results.terminal import StateMeasurement
    from quchip.backend.containers import SolverResult
    from quchip.results import SimulationResult
    from quchip.backend.dynamiqs import DynamiqsBackend
    backend = DynamiqsBackend()
    def probability(angle):
        state = jnp.array([jnp.cos(angle), 1j*jnp.sin(angle)])[:, None]
        raw = SolverResult(times=jnp.array([0.]), states=None, final_state=state, solver="sesolve")
        result = SimulationResult(raw, backend, [2], device_info=[("q", False)])
        return result.measure("q", basis="solver").probabilities[1]
    value, gradient = jax.jit(jax.value_and_grad(probability))(.4)
    np.testing.assert_allclose([value, gradient], [np.sin(.4)**2, np.sin(.8)], atol=1e-12)
    m = StateMeasurement(("q",), ((0,), (1,)), jnp.array([.7, .3]))
    detector = IQReadout([-1., 1.], np.eye(2)*.1)
    sample = jax.jit(lambda key: m.sample(30, key=key, readout=detector).iq)
    np.testing.assert_array_equal(sample(jax.random.key(2)), sample(jax.random.key(2)))
    def mixture(p):
        return jnp.real(detector.mean(jnp.array([1-p, p])))
    assert jax.jit(jax.grad(mixture))(.3) == pytest.approx(2.)
    _, out, _, result = wired_result()
    def variance(time):
        return result.iq_readout(out, means=[-.1, .1], frequency=6.,
                                receiver=IQReceiver(time)).iq_covariance[0, 0, 0]
    v, g = jax.jit(jax.value_and_grad(variance))(1000.)
    assert g == pytest.approx(-v/1000)


def test_partitioned_custom_basis_validation_and_phase_convention():
    """Custom bases have the same contract across partitions and act in the stored integration frame."""
    a = DuffingTransmon(freq=5., anharmonicity=-.2, levels=2, label="a")
    b = DuffingTransmon(freq=6., anharmonicity=-.2, levels=2, label="b")
    hadamard = np.array([[1., 1.], [1., -1.]])/np.sqrt(2)
    for partition in (True, False):
        result = QuantumSequence(Chip([a, b], frame="rotating")).simulate(
            tlist=[0., .1], partition=partition)
        with pytest.raises(ValueError, match="mapping"):
            result.measure(a, b, basis=hadamard)
        with pytest.raises(ValueError, match="unmeasured"):
            result.measure(a, b, basis={"typo": hadamard})
        np.testing.assert_allclose(result.measure(b, a, basis={a: hadamard}).probabilities,
                                   [.5, .5, 0, 0], atol=1e-12)
    for frame, expected in (("lab", [0, 1]), ("rotating", [1, 0])):
        chip = Chip([a], frame=frame)
        result = QuantumSequence(chip).simulate(tlist=[0., .1],
            initial_state=np.ones((2, 1))/np.sqrt(2))
        np.testing.assert_allclose(result.measure(a, basis=hadamard).probabilities, expected, atol=1e-12)


def test_thermal_evolution_and_downstream_noise_have_separate_owners():
    """A bath changes quantum populations while HEMT noise changes only a supplied readout model."""
    first_chip, out, _, first = wired_result(noise=1.)
    _, second_out, _, second = wired_result(noise=3.)
    np.testing.assert_allclose(first.measure("r").probabilities, second.measure("r").probabilities, atol=1e-12)
    receiver = IQReceiver(1000)
    first_detector = first.iq_readout(out, means=[-.1, .1], frequency=6., receiver=receiver)
    second_detector = second.iq_readout(second_out, means=[-.1, .1], frequency=6., receiver=receiver)
    assert second_detector.iq_covariance[0, 0, 0] > first_detector.iq_covariance[0, 0, 0]
    r = first_chip["r"]
    r.T1 = 10.
    r.thermal_occupation = .2
    warm = QuantumSequence(first_chip).simulate(tlist=[0., 10.])
    assert warm.solver == "mesolve"
    assert warm.measure(r).probabilities[1] > .05


def test_bandpass_noise_and_partitioned_wiring_forwarding():
    """A passive bandpass rejects the supplied signal and replaces its loss with declared thermal noise."""
    q = DuffingTransmon(freq=5., anharmonicity=-.2, levels=2, label="q")
    r = Resonator(freq=6., levels=2, label="r")
    net = PortNetwork()
    p = net.port("p", target=r, rate=.04)
    circ = net.circulator("circ")
    filt = net.filter("bandpass", transfer=lambda f: np.where((f >= 4) & (f <= 8), 1., 0.),
                      thermal_occupation=.2)
    amp = net.amplifier("hemt", gain=100., added_noise=1.)
    net.link(p, circ.port(2))
    net.link(circ.port(3), filt, amp)
    net.expose("drive", at=circ.port(1))
    out = net.expose("out", at=amp.port(2))
    result = QuantumSequence(Chip([q, r], port_network=net, frame="rotating")).simulate(
        tlist=[0., 1.])
    receiver = IQReceiver(1000)
    passing = result.iq_readout(out, means=[-.1, .1], frequency=6., receiver=receiver)
    stopped = result.iq_readout(out, means=[-.1, .1], frequency=9., receiver=receiver)
    np.testing.assert_allclose(passing.means, [-1, 1])
    np.testing.assert_allclose(stopped.means, [0, 0])
    # Colored spectra use numerical integration at the receiver's declared accuracy.
    np.testing.assert_allclose(stopped.iq_covariance[0]-passing.iq_covariance[0], np.eye(2)*20/2000,
                               rtol=receiver.tolerance, atol=1e-12)
    assert result.measure(q).sample(10, readout=passing).iq.shape == (10,)
