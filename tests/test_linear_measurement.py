"""Compact acquisition preserves noise quanta and power gain conventions."""

import numpy as np
import pytest

from quchip import Capacitive, Chip, IQReceiver, PortNetwork, Resonator, RWA, VNA


def thermal_fridge(*, backend="qutip", filter_first=True):
    r = Resonator(freq=6.0, levels=8, internal_quality_factor=10_000, label="r")
    net = PortNetwork(label="fridge")
    port = net.port("p", target=r, rate=.04)
    filt = net.filter("filter", transfer=lambda f: 1/(1-1j*(f-6)/.1))
    att = net.attenuator("att", loss_db=10., thermal_occupation=.02)
    circ = net.circulator("circ")
    amp = net.amplifier("amp", gain_db=20., added_noise=7.)
    chain = (filt, att) if filter_first else (att, filt)
    lead = net.delay("lead", duration=0.)
    net.link(lead, *chain, circ.port(1))
    net.link(circ.port(2), port)
    net.link(circ.port(3), amp)
    drive = net.expose("drive", at=lead.port(1))
    readout = net.expose("readout", at=amp.port(2))
    return Chip([r], port_network=net, backend=backend), drive, readout


def test_filter_after_thermal_source_still_rejects_colored_backaction():
    """Changing propagation order does not turn a colored bath into a Markov input."""
    chip, drive, readout = thermal_fridge(filter_first=False)
    for options in (None, {}):
        with pytest.raises(ValueError, match="colored thermal backaction"):
            VNA(chip).measure(6., .002, input=drive, outputs=[readout], options=options)


def test_uncoupled_lossless_mode_has_no_unique_stationary_capture():
    """A dark mode cannot be silently assigned a stationary state by the compact route."""
    r = Resonator(freq=6., label="r")
    dark = Resonator(freq=7., label="dark")
    net = PortNetwork()
    port = net.port("p", target=r, rate=.04)
    with pytest.raises(ValueError, match="all modes to decay"):
        VNA(Chip([r, dark], port_network=net)).measure(6., .001, input=port, outputs=[port])


def test_nine_mode_measurement_matches_independent_star_response_without_density_matrix(monkeypatch):
    """Nine harmonic modes acquire means and noise without tensor-product operators."""
    frequencies = np.linspace(6., 7., 8)
    bus = Resonator(freq=6.5, levels=8, internal_quality_factor=100_000, label="bus")
    modes = [Resonator(freq=f, levels=8, internal_quality_factor=8000+2000*i, label=f"r{i}")
             for i, f in enumerate(frequencies)]
    couplings = [Capacitive(bus, mode, g=.025+.002*i) for i, mode in enumerate(modes)]
    net = PortNetwork()
    port = net.port("bus", target=bus, rate=2*np.pi)
    amp = net.amplifier("amp", gain_db=40., added_noise=8.)
    net.link(port, amp)
    output = net.expose("out", at=amp.port(2))
    chip = Chip([bus, *modes], couplings, port_network=net, approximation=RWA())
    def forbidden(*args, **kwargs):
        raise AssertionError("harmonic acquisition constructed a density matrix")
    monkeypatch.setattr(chip.backend, "steadystate", forbidden)
    monkeypatch.setattr(chip.backend, "stationary_resolvent", forbidden)
    probe = np.linspace(5.98, 7.02, 51)
    measured = VNA(chip).measure(probe, .02, input=output, outputs=[output],
                                noise_frequencies=[-.1, -.01, 0., .01, .1])
    den = 2*np.pi*np.array([m.freq/m.internal_quality_factor for m in modes])/2
    den = den+2j*np.pi*(frequencies[None, :]-probe[:, None])
    bus_den = (2*np.pi+2*np.pi*bus.freq/bus.internal_quality_factor)/2+2j*np.pi*(bus.freq-probe)
    bus_den += np.sum((2*np.pi*np.array([c.g for c in couplings]))**2/den, axis=1)
    np.testing.assert_allclose(measured.ratio(output), 100*(1-2*np.pi/bus_den).conj(), atol=1e-9)
    covariance = measured.statistics(receiver=IQReceiver(integration_time=1e6)).covariance(output)
    np.testing.assert_allclose(covariance, np.broadcast_to(np.eye(2)*(85000.5/2e6), covariance.shape), atol=1e-10)


def test_noise_quanta_and_db_parameters_rebind_and_roundtrip():
    """dB and noise quanta remain authored parameters after capture and serialization."""
    r = Resonator(freq=6., levels=4, label="r")
    net = PortNetwork()
    port = net.port("p", target=r, rate=.04)
    loss = net.attenuator("loss", loss_db=10.)
    amp = net.amplifier("amp", gain_db=20., added_noise=2.)
    net.link(port, loss, amp)
    net.expose("out", at=amp.port(2))
    chip = Chip([r], port_network=net)
    restored = Chip.from_dict(chip.to_dict())
    changed = restored.with_params({"network.component.amp.gain_db": 30., "network.component.loss.loss_db": 20.,
                                    "network.component.amp.added_noise": 3.})
    point = VNA(changed).measure(6., .001, input="out", outputs=["out"])
    assert point.parameters[0]["network.component.amp.gain_db"] == 30.
    expected = (1000*3.+(1000-1)/2+1)/2e6
    np.testing.assert_allclose(point.statistics(receiver=IQReceiver(integration_time=1e6)).covariance("out"),
                               np.eye(2)*expected, atol=1e-10)
    physical = 2e6*expected-1
    np.testing.assert_allclose(point.noise_spectrum("out"), physical, rtol=1e-12)
    watts = 6.62607015e-34*(6.+point.noise_frequencies)*1e9*physical
    np.testing.assert_allclose(point.noise_spectrum("out", unit="W/Hz"), watts, rtol=1e-12)
    np.testing.assert_allclose(point.noise_spectrum("out", unit="dBm/Hz"), 10*np.log10(watts/1e-3), atol=1e-12)


def test_coupled_modes_share_thermal_noise_and_match_general_solver():
    """Thermal correlations through a bus give the same occupations in both solvers."""
    bus = Resonator(freq=6., levels=5, label="bus")
    r = Resonator(freq=6.01, levels=5, internal_quality_factor=6000, label="r")
    net = PortNetwork()
    port = net.port("p", target=bus, rate=.04)
    att = net.attenuator("att", loss_db=10., thermal_occupation=.01)
    net.link(att, port)
    drive = net.expose("drive", at=att.port(1))
    chip = Chip([bus, r], [Capacitive(bus, r, g=.005)], port_network=net, approximation=RWA())
    results = [VNA(chip).measure(6.005, .003, input=drive, outputs=[drive],
                                noise_frequencies=[-.04, -.004, 0., .004, .04], options=options)
               for options in (None, {})]
    # Five levels leave O(n^5) thermal tails at n < .01.
    for mode in (bus, r):
        np.testing.assert_allclose(results[0].photon_number(mode), results[1].photon_number(mode), atol=2e-8)
        np.testing.assert_allclose(results[0].mode_frequency(mode), results[1].mode_frequency(mode), atol=1e-12)
        np.testing.assert_allclose(results[0].mode_amplitude(mode), results[1].mode_amplitude(mode), atol=2e-8)
        assert results[0].photon_number(mode) > abs(results[0].mode_amplitude(mode))**2


@pytest.mark.optional_backend
def test_internal_photon_number_jit_gradients_follow_drive_and_thermal_balance():
    """JAX mode occupations differentiate through drive, loss, and bath diffusion."""
    jax = pytest.importorskip("jax")
    pytest.importorskip("dynamiqs")
    chip, drive, readout = thermal_fridge(backend="dynamiqs")
    def occupation(amplitude, bath):
        changed = chip.with_params({"network.component.att.thermal_occupation": bath})
        result = VNA(changed).measure(6., amplitude, input=drive, outputs=[readout],
                                     noise_frequencies=[-.04, -.004, 0., .004, .04])
        return result.photon_number("r")
    value, gradients = jax.jit(jax.value_and_grad(occupation, argnums=(0, 1)))(.002, .02)
    kappa = .04 + 2*np.pi*6/10_000
    expected = .04*.1*.002**2/(kappa/2)**2 + .04*.9*.02/kappa
    np.testing.assert_allclose(value, expected, rtol=1e-10)
    np.testing.assert_allclose(gradients, [2*.04*.1*.002/(kappa/2)**2, .04*.9/kappa], rtol=1e-10)
