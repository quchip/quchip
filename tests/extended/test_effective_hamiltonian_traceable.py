"""The inverse square root of an ill-conditioned Gram matrix with repeated eigenvalues."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

pytestmark = pytest.mark.optional_backend

pytest.importorskip("dynamiqs")

from quchip.analysis.sw import _inverse_sqrt_hermitian  # noqa: E402


def test_inverse_sqrt_handles_an_ill_conditioned_repeated_gram_spectrum():
    """The traceable inverse square root meets its stated residual tolerance."""
    eigenvalues = jnp.asarray([1.0, 1.0, 1e-2, 1e-2, 1e-4, 1e-4, 1e-8, 1e-8])
    gram = jnp.diag(eigenvalues)

    inverse_sqrt, _ = _inverse_sqrt_hermitian(gram)
    residual = inverse_sqrt @ gram @ inverse_sqrt - jnp.eye(gram.shape[0])

    assert float(jnp.linalg.norm(residual, ord=2)) < 1e-9
