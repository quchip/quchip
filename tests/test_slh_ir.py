"""Channel phases and decay rates of resolved SLH models."""

from __future__ import annotations

import numpy as np
import pytest

from quchip.engine import ResolvedSLH
from quchip.engine.ir import CollapseTerm
from quchip.algebra.canonical import CanonicalOperator


pytestmark = pytest.mark.unit


def test_channel_coupling_applies_rate_and_phase_without_densifying() -> None:
    """The physical L keeps sparse layout while applying exp(i phase) sqrt(rate)."""
    lowering = CanonicalOperator.from_csr(
        values=np.array([1.0 + 0.0j]),
        indices=np.array([1]),
        indptr=np.array([0, 1, 1]),
        shape=(2, 2),
        dims=(2,),
        subsystem_labels=("readout",),
        tag="lowering",
    )
    collapse = CollapseTerm(
        operator=lowering, rate=0.25, source="readout", channel="external_coupling",
        frame_frequency=6.0, phase=np.pi / 2,
    )
    coupling = ResolvedSLH.from_terms(static_terms=(), dynamic_terms=(), collapse_terms=(collapse,)).L[0]

    assert coupling.layout == "csr"
    assert coupling.tag == "slh:external.readout.external_coupling"
    np.testing.assert_allclose(coupling.values, np.array([0.5j]))
    np.testing.assert_allclose(coupling.to_dense(), 0.5j * lowering.to_dense())


def test_channel_coupling_rate_is_jittable_and_differentiable() -> None:
    """A traced Lindblad rate reaches the physical L without host concretization."""
    import jax
    import jax.numpy as jnp

    operator = CanonicalOperator.from_dense(
        np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex),
        dims=(2,),
        subsystem_labels=("q",),
    )

    def coupling_element(rate):
        collapse = CollapseTerm(operator=operator, rate=rate, source="q", channel="relaxation")
        slh = ResolvedSLH.from_terms(static_terms=(), dynamic_terms=(), collapse_terms=(collapse,))
        return jnp.real(slh.L[0].to_dense()[0, 1])

    value, gradient = jax.jit(jax.value_and_grad(coupling_element))(jnp.asarray(0.25))

    np.testing.assert_allclose(value, 0.5)
    np.testing.assert_allclose(gradient, 1.0)
