"""Transient output fields derived from the solve-bound SLH model."""

from __future__ import annotations

import numpy as np
import pytest

from quchip import Chip, PortNetwork, QuantumSequence, Resonator, Square


def _one_port_chip(
    *,
    rate: float = 0.04,
    delay: float = 0.0,
    backend: str = "qutip",
) -> tuple[Chip, Resonator, object]:
    resonator = Resonator(freq=0.2, levels=4, label="r")
    network = PortNetwork(label="line")
    port = network.port("coupler", target=resonator, rate=rate)
    cable = network.delay("cable", duration=delay)
    network.link(port, cable)
    plane = network.expose("readout", at=cable.port(2))
    chip = Chip([resonator], port_network=network, frame="lab", backend=backend)
    return chip, resonator, plane


def test_output_photon_flux_includes_spontaneous_emission() -> None:
    """Normally ordered output flux includes spontaneous emission from L."""
    rate = 0.04
    chip, resonator, plane = _one_port_chip(rate=rate)
    times = np.linspace(0.0, 4.0, 41)

    field = QuantumSequence(chip).simulate(
        tlist=times,
        initial_state={resonator: 1},
        e_ops={plane: plane.output},
        partition=False,
    ).output(plane)

    np.testing.assert_allclose(field.photon_flux, rate * np.exp(-rate * times), atol=2e-7)
    np.testing.assert_allclose(field.final_photon_flux, rate * np.exp(-rate * times[-1]), atol=2e-7)
    np.testing.assert_allclose(field.final_amplitude, 0., atol=1e-12)


def test_output_field_retains_the_markov_boundary_before_reference_delay() -> None:
    """Field traces expose both reported-plane and pre-delay boundary values."""
    delay = 0.2
    chip, resonator, plane = _one_port_chip(delay=delay)
    times = np.linspace(0.0, 1.0, 11)

    field = QuantumSequence(chip).simulate(
        tlist=times,
        initial_state={resonator: 1},
        e_ops={plane: plane.output},
        partition=False,
    ).output("readout")

    assert field.photon_flux[0] == pytest.approx(0.0)
    assert field.raw_photon_flux[0] == pytest.approx(0.04)
    np.testing.assert_allclose(field.photon_flux[times >= delay], field.raw_photon_flux[:-2], atol=2e-7)


def test_output_field_batch_preserves_grid_and_post_solve_analysis() -> None:
    """Batched field extraction keeps sweep axes and arbitrary quadrature phase."""
    chip, _, plane = _one_port_chip()
    sequence = QuantumSequence(chip)
    pulse = sequence.schedule(plane.input, envelope=Square(duration=0.5, amplitude=0.1))

    result = sequence.simulate_batch(
        pulse.vary("amplitude", [0.1, 0.2]),
        tlist=np.linspace(0.0, 0.5, 6),
        e_ops={plane: plane.output},
        progress=False,
    )
    field = result.output(plane)

    assert field.amplitude.shape == (2, 6)
    assert field.photon_flux.shape == (2, 6)
    np.testing.assert_allclose(field.amplitude[:, 0], [0.1, 0.2], atol=2e-8)
    np.testing.assert_allclose(field.quadrature(), np.real(field.amplitude))


def _tilt(frequency, *, slope):
    return 0.8 * np.exp(1j * slope * frequency)


def test_transient_filters_apply_at_the_carrier() -> None:
    """Inbound filters scale beta at the pulse carrier; outbound filters scale the reported field."""

    def build(with_filter: bool):
        resonator = Resonator(freq=0.2, levels=12, label="r")
        network = PortNetwork(label="line")
        port = network.port("coupler", target=resonator, rate=0.04)
        if with_filter:
            section = network.filter("tilt", transfer=_tilt, slope=1.3)
            network.link(port, section)
            plane = network.expose("readout", at=section.port(2))
        else:
            plane = network.expose("readout", at=port)
        return Chip([resonator], port_network=network, frame="rotating"), plane

    times = np.linspace(0.0, 30.0, 61)
    traces = []
    for with_filter in (False, True):
        chip, plane = build(with_filter)
        sequence = QuantumSequence(chip)
        sequence.schedule(plane.input, envelope=Square(duration=20.0, amplitude=0.02), freq=0.2)
        traces.append(sequence.simulate(tlist=times, e_ops={plane: plane.output}).output(plane))
    plain, filtered = traces
    factor = _tilt(0.2, slope=1.3)

    np.testing.assert_allclose(filtered.raw_amplitude, factor * plain.raw_amplitude, atol=1e-5)
    np.testing.assert_allclose(filtered.amplitude, factor**2 * plain.amplitude, atol=1e-5)
    np.testing.assert_allclose(filtered.photon_flux, abs(factor) ** 4 * plain.photon_flux, atol=1e-5)


def test_transient_output_through_an_amplifier_scales_by_root_gain() -> None:
    """Reported transient amplitude scales by sqrt(G) and flux by G; added noise is spectral only."""

    def build(gain: float | None):
        resonator = Resonator(freq=0.2, levels=8, label="r")
        network = PortNetwork(label="fridge")
        port = network.port("coupler", target=resonator, rate=0.04)
        circulator = network.circulator("circ")
        network.link(port, circulator.port(2))
        drive = network.expose("drive", at=circulator.port(1))
        if gain is None:
            readout = network.expose("readout", at=circulator.port(3))
        else:
            amplifier = network.amplifier("hemt", gain=gain, added_noise=1.0)
            network.link(circulator.port(3), amplifier)
            readout = network.expose("readout", at=amplifier.port(2))
        return Chip([resonator], port_network=network, frame="rotating"), drive, readout

    times = np.linspace(0.0, 20.0, 41)
    fields = []
    for gain in (None, 25.0):
        chip, drive, readout = build(gain)
        sequence = QuantumSequence(chip)
        sequence.schedule(drive.input, envelope=Square(duration=10.0, amplitude=0.02), freq=0.2)
        fields.append(sequence.simulate(tlist=times, e_ops={readout: readout.output}).output(readout))
    plain, amplified = fields
    np.testing.assert_allclose(amplified.amplitude, 5.0 * plain.amplitude, atol=1e-6)
    np.testing.assert_allclose(amplified.photon_flux, 25.0 * plain.photon_flux, atol=1e-6)
