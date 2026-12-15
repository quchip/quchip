"""Closed-form envelope integrals and their derivatives."""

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
    def test_closed_form_derivative_with_respect_to_width(self):
        """The Gaussian area A σ √(2π) erf(N/√2) is differentiable in its duration."""
        import jax
        from scipy.special import erf

        slope = jax.grad(lambda tau: Gaussian(duration=tau, sigmas=3.0, amplitude=0.5).area().real)(20.0)
        npt.assert_allclose(slope, 0.5 * np.sqrt(2 * np.pi) * erf(3.0 / np.sqrt(2)) / 6.0, rtol=1e-13)
