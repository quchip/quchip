"""Continuous-wave input-output response through declared ports."""

from __future__ import annotations

import numpy as np
import pytest

from quchip import (
    Capacitive,
    Chip,
    CrossKerr,
    DuffingTransmon,
    KerrCavity,
    Port,
    PortNetwork,
    Resonator,
    Sweep,
    VNA,
)


def _network(*ports: Port) -> PortNetwork:
    """Return the explicit identity boundary for the supplied ports."""
    return PortNetwork.from_ports(ports)


def test_cascade_matches_the_product_of_the_two_reflections() -> None:
    """The complex amplitude through a unidirectional cascade is the product including the path phase."""
    frequencies = np.array([6.42, 6.421, 6.424])
    network = PortNetwork()
    first = Resonator(freq=6.42, levels=3, internal_quality_factor=28_000, label="a")
    second = Resonator(freq=6.424, levels=3, internal_quality_factor=42_000, label="b")
    a = network.port("in", target=first, rate=.006)
    b = network.port("out", target=second, rate=.0082)
    network.cascade(a, network.phase_shift("link", phase=.18), b)
    network.expose("feed", input=a, output=b)
    measured = VNA(Chip([first, second], port_network=network)).sweep(frequencies)

    def reflection(f0, quality, rate):
        loss = 2 * np.pi * f0 / quality
        return 1 - rate / (.5 * (rate + loss) + 2j * np.pi * (frequencies - f0))

    expected = np.exp(-.18j) * reflection(6.42, 28_000, .006) * reflection(6.424, 42_000, .0082)
    np.testing.assert_allclose(measured.s11, expected, rtol=0, atol=2e-11)
    assert [point["mode_count"] for point in measured.diagnostics] == [2] * len(frequencies)


@pytest.mark.parametrize("options", [None, {}])
def test_instrument_reflection_convention_with_complex_probe_and_delay(options) -> None:
    """Both response routes report engineering reflection, cable phase, and IQ means."""
    from quchip import IQReceiver

    r = Resonator(freq=6., levels=3, internal_quality_factor=30000, label="r")
    network = PortNetwork()
    port = network.port("p", target=r, external_quality_factor=10000)
    cable = network.delay("cable", duration=0.123)
    network.link(port, cable)
    network.expose("vna", at=cable.port(2))
    vna = VNA(Chip([r], port_network=network))
    frequencies = np.array([5.9996, 6., 6.0004])
    expected = np.array([.25-.75j, -.5, .25+.75j]) * np.exp(-4j*np.pi*frequencies*.123)
    beta = 1e-5 * (1+2j)
    measured = vna.measure(frequencies, beta, options=options, noise_frequencies=[-.1, -.01, 0., .01, .1])
    np.testing.assert_allclose(vna.sweep(frequencies, options=options).s11, expected, atol=1e-8)
    np.testing.assert_allclose(measured.ratio("vna"), expected, atol=1e-8)
    np.testing.assert_allclose(vna.finite_power(frequencies, beta).ratio("vna"), expected, atol=1e-8)
    stats = measured.statistics(receiver=IQReceiver(integration_time=1000.))
    np.testing.assert_allclose(stats.mean("vna"), beta*expected, atol=1e-12)


def _linear_resonator(*, kappa_in: float, kappa_out: float = 0.0):
    resonator = Resonator(freq=6.0, levels=8, label="r")
    input_port = Port(resonator, rate=kappa_in, label="in")
    ports = [input_port]
    output_port = None
    if kappa_out:
        output_port = Port(resonator, rate=kappa_out, label="out")
        ports.append(output_port)
    return resonator, input_port, output_port, Chip([resonator], port_network=_network(*ports))


def test_stationary_sweep_solves_an_unpumped_operating_point_once(monkeypatch) -> None:
    """Probe frequencies reuse a stationary operating point and match separate solves."""
    from quchip.backend.qutip import QuTiPBackend

    _, _, _, chip = _linear_resonator(kappa_in=0.04, kappa_out=0.02)
    frequencies = np.array([5.99, 6.0, 6.01])
    separate = [VNA(chip).sweep([frequency], options={"method": "direct"}).matrix for frequency in frequencies]
    reused = []
    steadystate = QuTiPBackend.steadystate

    def recorded(self, *args, **kwargs):
        result = steadystate(self, *args, **kwargs)
        reused.append(result.stats["guess_reused"])
        return result

    monkeypatch.setattr(QuTiPBackend, "steadystate", recorded)
    swept = VNA(chip).sweep(frequencies, options={"method": "direct"})

    assert reused == [False]
    np.testing.assert_allclose(swept.matrix, np.concatenate(separate), atol=1e-13)


def _lowpass(frequency, *, cutoff, order):
    return 1.0 / (1.0 + 1j * (frequency / cutoff) ** order)


def test_output_spectrum_is_filtered_at_the_offset_frequency() -> None:
    """An outbound filter scales the fluctuation spectrum by |H(f_frame + nu)|^2."""

    def build(with_filter: bool):
        resonator = DuffingTransmon(freq=6.0, anharmonicity=-0.2, levels=2, label="q")
        network = PortNetwork(label="line")
        port = network.port("coupler", target=resonator, rate=0.04)
        if with_filter:
            section = network.filter("lowpass", transfer=_lowpass, cutoff=6.02, order=1)
            network.link(port, section)
            network.expose("readout", at=section.port(2))
        else:
            network.expose("readout", at=port)
        vna = VNA(Chip([resonator], port_network=network))
        inbound = 1.0 if with_filter else abs(_lowpass(6.0, cutoff=6.02, order=1))
        vna.pump("readout", freq=6.0, amplitude=0.02 * inbound)
        return vna

    offsets = np.array([-0.02, 0.0, 0.03])
    filtered = build(True).output_spectrum("readout", frequencies=offsets)
    plain = build(False).output_spectrum("readout", frequencies=offsets)
    gain = np.abs(_lowpass(6.0 + offsets, cutoff=6.02, order=1)) ** 2
    np.testing.assert_allclose(filtered.total_fluctuation_spectrum, gain * plain.total_fluctuation_spectrum, rtol=1e-8)


def _amplified(
    gain: float | None = None,
    added_noise: float = 0.0,
    *,
    second: tuple[float, float] | None = None,
    reverse: bool = False,
):
    qubit = DuffingTransmon(freq=6.0, anharmonicity=-0.2, levels=2, label="q")
    network = PortNetwork(label="fridge")
    port = network.port("coupler", target=qubit, rate=0.04)
    circulator = network.circulator("circ")
    network.link(port, circulator.port(2))
    network.expose("drive", at=circulator.port(1))
    tail = circulator.port(3)
    if gain is not None:
        amplifier = network.amplifier("hemt", gain=gain, added_noise=added_noise)
        if reverse:
            network.link(tail, amplifier.port(2))
            tail = amplifier.port(1)
        else:
            network.link(tail, amplifier)
            tail = amplifier.port(2)
    if second is not None:
        booster = network.amplifier("booster", gain=second[0], added_noise=second[1])
        network.link(tail, booster)
        tail = booster.port(2)
    network.expose("readout", at=tail)
    return Chip([qubit], port_network=network)


def test_amplifier_noise_composes_by_friis_and_respects_the_quantum_limit() -> None:
    """Two amplifiers in series follow Friis; the added-noise floor is (1 - 1/G)/2."""
    g1, n1, g2, n2 = 10.0, 1.5, 100.0, 4.0
    vna = VNA(_amplified(g1, n1, second=(g2, n2)))
    vna.pump("drive", freq=6.0, amplitude=0.02)
    spectrum = vna.output_spectrum("readout", frequencies=np.array([0.0]))
    total_gain = g1 * g2
    expected = total_gain * (n1 + n2 / g1) + (total_gain - 1.0) / 2.0
    np.testing.assert_allclose(spectrum.added_noise_spectrum, expected)

    floor = (1.0 - 1.0 / g1) / 2.0
    limited = VNA(_amplified(g1, floor))
    limited.pump("drive", freq=6.0, amplitude=0.02)
    np.testing.assert_allclose(
        limited.output_spectrum("readout", frequencies=np.array([0.0])).added_noise_spectrum, g1 - 1.0
    )
    with pytest.raises(ValueError, match="quantum"):
        _amplified(g1, 0.9 * floor)
    with pytest.raises(ValueError, match="gain"):
        _amplified(0.5, 1.0)
    with pytest.raises(ValueError, match="gain"):
        _amplified(g1, n1).with_params({"network.component.hemt.gain": 0.5}).resolve()
    with pytest.raises(ValueError, match="quantum"):
        _amplified(g1, n1).with_params({"network.component.hemt.added_noise": 0.0}).resolve()


def test_finite_power_converges_to_small_signal_and_then_saturates() -> None:
    """The mean-field ratio tends to S as beta -> 0 and departs from it at strong drive."""
    qubit = DuffingTransmon(freq=6.0, anharmonicity=-0.2, levels=2, label="q")
    port = Port(qubit, rate=0.04, label="p")
    chip = Chip([qubit], port_network=_network(port))
    vna = VNA(chip, ports=[port])
    amplitudes = np.array([0.0, 1e-5, 0.05, 0.3])
    frequencies = np.array([5.99, 6.0, 6.01])

    power = vna.finite_power(frequencies, amplitudes)
    small = vna.sweep(frequencies)

    assert power.shape == (4, 3)
    assert power.axis_names == ("amplitude", "frequency")
    assert power.ports == ("p",) and power.input == "p"
    assert np.all(np.isnan(power.ratio(port)[0]))
    np.testing.assert_allclose(power.mean(port)[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(power.ratio(port)[1], small.s11, rtol=1e-6, atol=1e-8)
    assert np.all(np.abs(power.ratio(port)[3] - small.s11) > 1e-2)
    np.testing.assert_allclose(power.mean(port)[1:], power.ratio(port)[1:] * power.incident[1:])

    single = vna.finite_power(6.0, 0.05)
    assert single.shape == ()
    assert complex(single.mean(port)) == pytest.approx(complex(power.mean(port)[2, 1]))


@pytest.mark.validation
def test_dynamiqs_finite_power_is_differentiable_in_amplitude() -> None:
    """The finite-power mean field stays differentiable through the stationary solve."""
    jax = pytest.importorskip("jax")
    pytest.importorskip("dynamiqs")
    import jax.numpy as jnp

    qubit = DuffingTransmon(freq=6.0, anharmonicity=-0.2, levels=2, label="q")
    port = Port(qubit, rate=0.04, label="p")
    chip = Chip([qubit], port_network=_network(port), backend="dynamiqs")

    def reflection(amplitude):
        return jnp.abs(VNA(chip, ports=[port]).finite_power(6.0, amplitude).ratio(port))

    value, gradient = jax.jit(jax.value_and_grad(reflection))(jnp.asarray(0.05))
    assert jnp.isfinite(value) and jnp.isfinite(gradient)
    assert gradient != 0.0


def test_chip_paths_resembling_tone_keys_still_rebind() -> None:
    """Chip bindings are classified by exact tone keys, not by a label prefix."""
    resonator = Resonator(freq=6.0, levels=6, label="__vna_tone_0")
    port = Port(resonator, rate=0.04, label="p")
    chip = Chip([resonator], port_network=_network(port))

    result = VNA(chip).sweep(np.array([5.9, 6.1]), Sweep([5.9, 6.1], name="__vna_tone_0.freq"))

    np.testing.assert_allclose(np.abs(result.s11[0, 0]), np.abs(result.s11[1, 1]), atol=1e-8)
    assert not np.allclose(result.s11[0, 0], result.s11[0, 1])


def test_chip_and_pump_axes_zip_together() -> None:
    """A zipped chip parameter and pump axis step through the grid element by element."""
    readout = Resonator(freq=6.0, levels=4, label="readout")
    auxiliary = Resonator(freq=5.0, levels=3, label="aux")
    readout_port = Port(readout, rate=0.03, label="readout_port")
    pump_port = Port(auxiliary, rate=0.04, label="pump_port")
    chip = Chip([readout, auxiliary], port_network=_network(readout_port, pump_port))
    vna = VNA(chip, ports=[readout_port])
    pump = vna.pump(pump_port, freq=5.0, amplitude=0.02)

    result = vna.sweep(
        np.array([5.99, 6.0]),
        vna.zip(pump.vary("amplitude", [0.01, 0.02]), Sweep([0.03, 0.05], name="port.readout_port.rate")),
    )

    assert result.shape == (2, 2)
    assert result.axis_names == ("pump_port.amplitude/port.readout_port.rate", "frequency")
    assert np.all(np.isfinite(result.s11))


def test_vna_rejects_duplicate_public_axis_names() -> None:
    """Custom axis names cannot collide with each other or with the frequency axis."""
    _, input_port, _, chip = _linear_resonator(kappa_in=0.04)
    vna = VNA(chip, ports=[input_port])
    pump = vna.pump(input_port, freq=5.0, amplitude=0.01)

    with pytest.raises(ValueError, match="unique"):
        vna.sweep(
            [6.0, 6.01],
            vna.zip(pump.vary("freq", [4.9, 5.1], name="power"), pump.vary("amplitude", [0.01, 0.02], name="power")),
        )
    with pytest.raises(ValueError, match="unique"):
        vna.sweep([6.0, 6.01], pump.vary("amplitude", [0.01, 0.02], name="frequency"))
    with pytest.raises(ValueError, match="unique"):
        vna.sweep(
            6.0,
            vna.zip(pump.vary("freq", [4.9, 5.1], name="gain"), pump.vary("amplitude", [0.01, 0.02], name="phase")),
            pump.vary("amplitude", [0.03, 0.04], name="gain/phase"),
        )


@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
@pytest.mark.parametrize("custom_space", [False, True])
def test_reordered_saved_level_uses_its_physical_spectrum(backend, custom_space) -> None:
    """A saved descending spectrum must not become a positive number shift."""
    from quchip.declarative import CouplingModel, DeviceModel
    from quchip.declarative.ops import LocalOps
    from quchip.devices.spaces import CustomSpace

    class DescendingMode(DeviceModel):
        def local_hamiltonian(self, op, p):
            return (6.0 if custom_space else -6.0) * op.n

        def local_space(self):
            if custom_space:
                return CustomSpace(3, {"n": np.diag([2, 1, 0]), "I": np.eye(3)})
            return super().local_space()

    source = DescendingMode(levels=3, label="a")
    saved = LocalOps(label="a", space=source.local_space(), device=source).level

    class SavedShift(CouplingModel):
        def interaction(self, a, b, p):
            return 0.02 * saved * b.I

    first = Resonator(freq=6.0, levels=3, label="a")
    second = Resonator(freq=7.0, levels=3, label="b")
    ports = [Port(first, rate=0.04, label="readout"), Port(second, rate=0.03, label="loss")]
    chip = Chip([first, second], [SavedShift(first, second)], port_network=_network(*ports), backend=backend)
    frequencies = np.asarray([5.97, 5.98, 5.99])
    result = VNA(chip, ports=["readout"]).sweep(frequencies)
    expected = 1 - 0.04 / (0.02 + 2j * np.pi * (frequencies - 5.98))
    np.testing.assert_allclose(result.s11, expected, atol=2e-10)
    assert {item["solver"] for item in result.diagnostics} == {"vacuum_response"}


def test_two_tone_probe_frame_propagates_through_passive_filter_network() -> None:
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=2, label="q")
    resonator = Resonator(freq=6.0, levels=2, label="r")
    purcell_filter = Resonator(freq=6.02, levels=2, label="filter")
    qubit_port = Port(qubit, rate=0.04, label="qubit_port")
    feedline = Port(purcell_filter, rate=0.20, label="feedline")
    chip = Chip(
        [qubit, resonator, purcell_filter],
        [
            CrossKerr(qubit, resonator, chi=-0.003),
            Capacitive(purcell_filter, resonator, g=0.010),
        ],
        port_network=_network(qubit_port, feedline),
    )
    vna = VNA(chip, ports=[feedline])
    pump = vna.pump(qubit_port, freq=5.0, amplitude=0.02)

    result = vna.sweep(np.array([5.99, 6.00]), pump.vary("freq", np.array([4.98, 5.00, 5.02])))

    assert result.s11.shape == (3, 2)
    assert result.axis_names == ("qubit_port.freq", "frequency")
    assert np.all(np.isfinite(result.s11))


def test_nonlinear_stationary_state_matches_long_time_master_equation() -> None:
    import qutip

    amplitude = 0.05
    cavity = KerrCavity(freq=6.0, kerr=0.03, levels=8, label="c")
    port = Port(cavity, rate=0.05, label="p")
    chip = Chip([cavity], port_network=_network(port), backend="qutip")
    vna = VNA(chip, ports=[port])
    vna.pump(port, freq=6.0, amplitude=amplitude)
    engine = chip.resolve(frame={"c": 6.0})
    backend = chip.backend
    hamiltonian = sum(
        (
            term.coefficient * backend.from_canonical_operator(term.operator)
            for term in engine.static_terms
        ),
        start=0,
    )
    port_term = next(term for term in engine.collapse_terms if term.source == "p")
    coupling = np.exp(1j * port_term.phase) * np.sqrt(port_term.rate) * backend.from_canonical_operator(
        port_term.operator
    )
    hamiltonian = hamiltonian + 1j * (amplitude.conjugate() * coupling - amplitude * coupling.dag())
    collapse = [
        np.sqrt(term.rate) * backend.from_canonical_operator(term.operator)
        for term in engine.collapse_terms
    ]
    initial = qutip.ket2dm(qutip.basis(cavity.levels, 0))
    evolved = qutip.mesolve(
        hamiltonian,
        initial,
        [0.0, 1000.0],
        collapse,
        options={"method": "diag"},
    ).states[-1]

    np.testing.assert_allclose(vna._stationary_output(port.label, None).state.state.full(), evolved.full(), atol=2e-7)


def test_pumped_vna_reports_phase_conjugate_response() -> None:
    """Around a pumped Kerr operating point, S and T reproduce the real and imaginary probe derivatives."""
    from quchip.devices.kerr_cavity import KerrCavity

    cavity = KerrCavity(freq=6.0, kerr=0.02, levels=12, label="k")
    network = PortNetwork(label="combiner")
    port = network.port("p", target=cavity, rate=0.05)
    splitter = network.beam_splitter("bs", eta=0.5)
    network.cascade(splitter.output_terminal("left"), port)
    network.expose("pump", input=splitter.input_terminal("left"), output=splitter.output_terminal("right"))
    network.expose("probe", input=splitter.input_terminal("right"), output=port.output)
    vna = VNA(Chip([cavity], port_network=network), ports=["probe"])
    vna.pump("pump", freq=6.0, amplitude=0.3 + 0.1j)

    small_signal = vna.sweep([6.0])
    s_value = complex(np.asarray(small_signal.s("probe", "probe"))[0])
    t_value = complex(np.asarray(small_signal.t("probe", "probe"))[0])
    assert abs(t_value) > 1e-3

    step = 1e-4
    means = np.asarray(vna.finite_power([6.0], [step, -step, 1j * step, -1j * step], input="probe").mean("probe"))
    real_slope = (means[0, 0] - means[1, 0]) / (2 * step)
    imag_slope = (means[2, 0] - means[3, 0]) / (2j * step)
    np.testing.assert_allclose(real_slope, s_value + t_value, atol=1e-5)
    np.testing.assert_allclose(imag_slope, s_value - t_value, atol=1e-5)

    linear = Resonator(freq=6.0, levels=4, label="r")
    passive = VNA(Chip([linear], port_network=PortNetwork.from_ports([Port(linear, rate=0.05, label="p")])))
    np.testing.assert_allclose(passive.sweep([6.0]).conjugate_matrix, 0.0)
