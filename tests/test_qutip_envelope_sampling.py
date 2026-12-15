"""QuTiP samples windowed envelopes at the rate that the solver's rtol needs."""

from __future__ import annotations

import functools
import warnings

import numpy as np
import pytest

import quchip.backend.qutip as qutip_backend
from quchip import ChargeDrive, Chip, DuffingTransmon, Gaussian, QuantumSequence, Square
from quchip.declarative.signals import decompose_carrier_bands

EXACT = {"method": "vern9", "rtol": 1e-12, "atol": 1e-14, "nsteps": 10**6}


def _pi_pulse(duration: float, start: float = 0.0, envelope: type = Gaussian):
    """Return a 3-level transmon and a sequence with one π pulse of *duration* ns starting at *start*."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    chip = Chip([q], frame="rotating", backend="qutip")
    xy = ChargeDrive(q, label="xy")
    chip.wire(xy)
    shape = envelope(duration=duration, sigmas=4.0) if envelope is Gaussian else envelope(duration=duration)
    amplitude = float(chip.rotation_amplitude(q, xy, shape))
    sequence = QuantumSequence(chip)
    sequence.schedule(xy, envelope=shape.with_params({"amplitude": amplitude}), freq=chip.freq(q), start_time=start)
    return q, sequence


def _excited_population(sequence, q, span, options, **kwargs):
    return float(sequence.simulate(tlist=np.array([0.0, span]), options=options, **kwargs).population(q, 1)[-1])


@functools.cache
def _pi_pulse_reference(duration: float, start: float, span: float):
    """Return the π pulse of one geometry and its P1 with the exact envelope at tight tolerances.

    This is the reference for every grid, solved once for the tests that read it.
    """
    q, sequence = _pi_pulse(duration, start)
    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
        patch.setattr(qutip_backend, "_MAX_WINDOW_SAMPLES", 0)
        warnings.filterwarnings("ignore", message="At rtol=")
        return q, sequence, _excited_population(sequence, q, span, EXACT)


@pytest.mark.unit
def test_oversized_base_grid_uses_the_callable_before_probing_curvature(monkeypatch):
    """The base grid itself can exceed the cap before any curvature estimate is available."""
    _, sequence = _pi_pulse(10., envelope=Square)
    grid = np.array([0., 10.])
    signal = sequence.build_problem(grid).engine_result.dynamic_terms[0].time_dependence.signal
    envelope = decompose_carrier_bands(signal)[0].envelope
    expected = qutip_backend._coeff_callable(envelope)(5.)
    assert expected != 0.
    monkeypatch.setattr(qutip_backend, "_MAX_WINDOW_SAMPLES", 400)

    def no_probe(*args, **kwargs):
        pytest.fail("The curvature probe would exceed the window cap.")

    monkeypatch.setattr(np, "linspace", no_probe)
    assert qutip_backend._oversized_windows([signal], grid, 1.e-6)
    for envelopes in ([envelope], [envelope, envelope]):
        oversized = []
        coefficient = qutip_backend._summed_envelope_coefficient(envelopes, grid, 1.e-6, oversized, None)
        assert oversized == [True] * len(envelopes)
        assert coefficient(5.) == pytest.approx(len(envelopes) * expected)
    assert qutip_backend._window_interior_samples(envelope, 0., np.finfo(float).max, 1.e-6) > 400


@pytest.mark.parametrize(("duration", "start", "span"), [(4.0, 0.0, 4.0), (12.0, 0.0, 12.0), (12.0, 5.0, 27.0)])
@pytest.mark.parametrize(("options", "bound"), [(None, 3e-6), ({"rtol": 1e-8, "atol": 1e-10}, 1e-7)])
def test_a_pi_pulse_reaches_the_accuracy_of_its_rtol(duration, start, span, options, bound):
    """The QuTiP P1 error follows rtol, with and without idle time around the pulse.

    With 40 points/ns at any rtol, the error was 8.6e-5 for the 4 ns pulse and 4.1e-6 for the 12 ns one.
    """
    q, sequence, reference = _pi_pulse_reference(duration, start, span)
    assert reference > 0.3  # the 4 ns pulse leaks to |2>
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        population = _excited_population(sequence, q, span, options)
    assert abs(population - reference) < bound


def test_a_window_over_the_sample_cap_uses_the_exact_envelope_and_warns(monkeypatch):
    """Above the cap, one warning names the window, and the callable keeps the accuracy."""
    q, sequence, reference = _pi_pulse_reference(12.0, 5.0, 27.0)
    monkeypatch.setattr(qutip_backend, "_MAX_WINDOW_SAMPLES", 1000)
    with pytest.warns(UserWarning) as record:
        population = _excited_population(sequence, q, 27.0, {"rtol": 1e-8, "atol": 1e-10})
    messages = [str(item.message) for item in record]
    assert len(messages) == 1 and record[0].filename == __file__
    assert "evaluates a pulse window as a Python callable" in messages[0] and "exceed 1,000" in messages[0]
    assert abs(population - reference) < 1e-7
