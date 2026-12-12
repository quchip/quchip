"""Tests for pulse envelope waveform generation.

Analytical envelope definitions determine the reference waveforms; no backend
or chip is required.
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pytest

from quchip.control.envelopes import (
    CosineEnvelope,
    Gaussian,
    GaussianDRAG,
    GaussianEdge,
    LinearRamp,
    Square,
    SquareWithGaussianEdges,
)

# Keep the Gaussian quadratures together because they share the first compilation.
GAUSSIAN_SHAPES = (Gaussian, GaussianDRAG, GaussianEdge, SquareWithGaussianEdges)
BUILT_INS = [
    Square(duration=20.0, amplitude=0.3),
    Gaussian(duration=20.0, sigmas=3.0, amplitude=0.7),
    GaussianDRAG(duration=24.0, sigmas=2.5, amplitude=0.4, beta=1.3),
    GaussianEdge(duration=60.0, edge_duration=12.0, sigmas=2.0, amplitude=0.2),
    SquareWithGaussianEdges(duration=50.0, amplitude=0.1, edge_frac=0.2, sigmas=3.0),
    LinearRamp(duration=60.0, ramp_duration=50.0, amplitude=4.0),
    CosineEnvelope(duration=30.0, amplitude=0.8),
]


@pytest.mark.unit
class TestSquare:
    """Tests for the constant-amplitude Square envelope."""

    def test_constant_amplitude(self):
        """All samples should equal the given amplitude (magnitude)."""
        amp = 2.5
        sq = Square(duration=50.0, amplitude=amp)
        t = np.linspace(0, 50.0, 100)
        w = sq.value(t)
        npt.assert_allclose(np.abs(w), amp, atol=1e-14)


@pytest.mark.unit
class TestGaussian:
    """Tests for the Gaussian window envelope."""


    def test_edge_value_analytical(self):
        """The edge-to-center ratio should equal exp(-sigmas² / 2)."""
        sigmas = 3.0
        amp = 1.0
        g = Gaussian(duration=50.0, sigmas=sigmas, amplitude=amp)
        edge = np.abs(g.value(np.asarray([0.0]))[0])
        peak = np.abs(g.value(np.asarray([25.0]))[0])
        expected_ratio = np.exp(-(sigmas**2) / 2)  # exp(-4.5)
        npt.assert_allclose(edge / peak, expected_ratio, rtol=1e-6)

    def test_amplitude_scaling(self):
        """The waveform magnitude at the center should equal the amplitude."""
        amp = 5.0
        g = Gaussian(duration=100.0, amplitude=amp)
        center = np.abs(g.value(np.asarray([50.0]))[0])
        npt.assert_allclose(center, amp, rtol=1e-10)


@pytest.mark.unit
class TestSquareWithGaussianEdges:
    """Tests for the flat-top pulse with Gaussian ramp edges."""


    def test_ramp_endpoints(self):
        """At t = edge, value is at the peak amplitude; at t = 0, attenuated by exp(-(2*sigmas)^2/2)."""
        # sigma = edge / (2 N_σ), so the boundary (t=0) sits 2 N_σ sigmas from the ramp peak (t=edge).
        sigmas = 3.0
        env = SquareWithGaussianEdges(duration=40.0, amplitude=1.0, edge_frac=0.25, sigmas=sigmas)
        peak = np.abs(env.value(np.asarray([10.0]))[0])
        start = np.abs(env.value(np.asarray([0.0]))[0])
        npt.assert_allclose(peak, 1.0, atol=1e-14)
        npt.assert_allclose(start, np.exp(-((2 * sigmas) ** 2) / 2), rtol=1e-6)

    def test_edge_frac_rejects_out_of_range(self):
        """edge_frac must be in (0, 0.5]."""
        with pytest.raises(ValueError):
            SquareWithGaussianEdges(duration=10.0, amplitude=1.0, edge_frac=0.0)
        with pytest.raises(ValueError):
            SquareWithGaussianEdges(duration=10.0, amplitude=1.0, edge_frac=0.6)


@pytest.mark.unit
class TestSample:
    """Verify ``sample(tlist)`` evaluates ``value(tlist)`` elementwise."""


    def test_sample_jax_traced(self):
        """Traced JAX input stays JAX-shaped; no Python-float concretization."""
        import jax
        import jax.numpy as jnp

        env = SquareWithGaussianEdges(duration=20.0, amplitude=0.5, edge_frac=0.25)

        @jax.jit
        def energy(tlist):
            # sum of |E(t)|^2, keeps the pipeline traced end-to-end.
            w = env.sample(tlist)
            return jnp.sum(jnp.abs(w) ** 2)

        t = jnp.linspace(0.0, 20.0, 41)
        val = float(energy(t))
        assert val > 0.0

    @pytest.mark.parametrize("jax_params", [False, True], ids=["floats", "jax"])
    @pytest.mark.parametrize("envelope", BUILT_INS, ids=lambda envelope: type(envelope).__name__)
    def test_numpy_times_match_jax_evaluation(self, envelope, jax_params):
        """NumPy times give JAX's samples and feature times, with float or concrete JAX parameters."""
        import jax.numpy as jnp

        from quchip.declarative.signals import EnvelopeRef
        from quchip.dynamics.sampling import signal_features

        if jax_params:
            envelope = envelope.with_params({k: jnp.asarray(v) for k, v in envelope.parameter_values().items()})
        knots = np.asarray(envelope.sampling_times())
        t = np.unique(np.concatenate([np.linspace(0.0, float(envelope.duration), 401), knots]))
        npt.assert_allclose(envelope.sample(t), np.asarray(envelope.value(jnp.asarray(t))), rtol=1e-14, atol=1e-15)
        [(times, _)] = signal_features(EnvelopeRef(envelope))
        npt.assert_allclose(times, knots, rtol=0, atol=1e-14)

    @pytest.mark.parametrize("envelope", BUILT_INS, ids=lambda envelope: type(envelope).__name__)
    def test_concrete_sampling_stays_on_the_host(self, envelope):
        """Float parameters and NumPy times sample each built-in envelope without a JAX transfer."""
        import jax

        from quchip.declarative.signals import EnvelopeRef
        from quchip.dynamics.sampling import signal_features

        t = np.linspace(0.0, float(envelope.duration), 101)
        with jax.transfer_guard("disallow"):
            envelope.sample(t)
            signal_features(EnvelopeRef(envelope))


class TestArea:
    """The closed-form areas agree with independent quadrature, and the general quadrature traces."""

    @pytest.mark.parametrize(
        "envelope",
        [pytest.param(shape, marks=pytest.mark.e2e if isinstance(shape, GAUSSIAN_SHAPES) else pytest.mark.unit)
         for shape in BUILT_INS],
        ids=lambda shape: type(shape).__name__,
    )
    def test_closed_forms_match_adaptive_quadrature(self, envelope):
        """Each closed form, and the general Gauss-Legendre rule, equals an adaptive integral of value()."""
        import warnings

        from scipy.integrate import IntegrationWarning, quad

        from quchip.control.envelopes import Envelope

        duration = float(envelope.duration)
        knots = np.asarray(envelope.sampling_times(), dtype=float)
        knots = knots[(knots > 0) & (knots < duration)]
        with warnings.catch_warnings():
            # The DRAG quadrature integrates to zero, so quad can only report round-off.
            warnings.simplefilter("ignore", IntegrationWarning)
            parts = [quad(lambda t, p=part: getattr(complex(np.asarray(envelope.value(np.asarray(t)))), p), 0.0,
                          duration, points=knots[:40], limit=500, epsabs=1e-14, epsrel=1e-13)[0]
                     for part in ("real", "imag")]
        reference = complex(*parts)
        npt.assert_allclose(complex(envelope.area()), reference, rtol=0, atol=1e-12)
        npt.assert_allclose(complex(Envelope.area(envelope)), reference, rtol=0, atol=1e-12)

    @pytest.mark.unit
    def test_general_quadrature_traces(self):
        """The general rule gives a raised cosine the area A τ / 2, and the amplitude derivative τ / 2 under jit."""
        import jax

        from quchip.control.envelopes import Envelope

        envelope = CosineEnvelope(duration=30.0, amplitude=0.8)
        npt.assert_allclose(complex(Envelope.area(envelope)), 12.0, rtol=0, atol=1e-13)
        slope = jax.jit(jax.grad(lambda a: Envelope.area(envelope.with_params({"amplitude": a})).real))(0.8)
        npt.assert_allclose(slope, 15.0, rtol=0, atol=1e-12)

    @pytest.mark.unit
    def test_closed_form_derivative_with_respect_to_width(self):
        """The Gaussian area A σ √(2π) erf(N/√2) is differentiable in its duration."""
        import jax
        from scipy.special import erf

        slope = jax.grad(lambda tau: Gaussian(duration=tau, sigmas=3.0, amplitude=0.5).area().real)(20.0)
        npt.assert_allclose(slope, 0.5 * np.sqrt(2 * np.pi) * erf(3.0 / np.sqrt(2)) / 6.0, rtol=1e-13)
