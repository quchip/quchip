"""Stationary spectra and normally ordered output-field correlations."""

from __future__ import annotations

import numpy as np

from quchip import Chip, Port, PortNetwork, Resonator, VNA


def test_coherent_resonator_output_has_unit_g1_and_g2() -> None:
    resonator = Resonator(freq=6.0, levels=8, label="r")
    port = Port(resonator, rate=0.04, label="p")
    vna = VNA(Chip([resonator], port_network=PortNetwork.from_ports([port])), ports=[port])
    vna.pump(port, freq=6.0, amplitude=0.02)
    delays = np.array([0.0, 2.0, 7.0])

    g1 = vna.g1(port, delays)
    g2 = vna.g2(port, delays)

    np.testing.assert_allclose(g1.values, np.ones(3), atol=2e-6)
    np.testing.assert_allclose(g2.values, np.ones(3), atol=2e-5)
    assert g1.normalization == "G1(tau) / G1(0)"
    assert g2.normalization == "G2(tau) / G1(0)^2"


def test_thermal_output_has_g2_zero_near_two() -> None:
    resonator = Resonator(freq=6.0, levels=14, label="r", T1=20.0, thermal_occupation=0.2)
    port = Port(resonator, rate=0.03, label="p")
    vna = VNA(Chip([resonator], port_network=PortNetwork.from_ports([port])), ports=[port])

    result = vna.g2(port, [0.0])

    np.testing.assert_allclose(result.values, [2.0], atol=2e-5)


def test_detuned_thermal_spectrum_uses_the_physical_upper_sideband() -> None:
    """Thermal fluorescence peaks at the mode frequency relative to the chosen carrier."""
    resonator = Resonator(freq=6.01, levels=12, label="r", T1=20.0, thermal_occupation=0.2)
    port = Port(resonator, rate=0.03, label="p")
    vna = VNA(Chip([resonator], port_network=PortNetwork.from_ports([port])))
    vna.pump(port, freq=6.0, amplitude=0.0)
    offsets = np.array([-0.01, 0.0, 0.01])
    result = vna.output_spectrum(port, frequencies=offsets)
    expected = 0.03*0.05*0.2 / ((0.08/2)**2 + (2*np.pi*(offsets-0.01))**2)
    np.testing.assert_allclose(result.total_fluctuation_spectrum, expected, atol=1e-9)
    measured = VNA(vna.chip).measure(6., 0., input=port, noise_frequencies=[-.02, -.01, 0., .01, .02])
    np.testing.assert_allclose(measured.noise_spectrum(port)[1:-1], expected, atol=1e-9)
