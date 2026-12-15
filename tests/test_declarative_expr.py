from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from quchip.declarative.expr import PhysicsExpr
from quchip.declarative.ops import EndpointOps
from quchip.devices.spaces import FockSpace


pytestmark = pytest.mark.unit


def test_cross_endpoint_matmul_errors_with_clear_message():
    """Composing cross-endpoint operators with ``@`` raises, naming ``*`` as the fix."""
    a = EndpointOps(label="a", space=FockSpace(3))
    b = EndpointOps(label="b", space=FockSpace(4))
    with pytest.raises(TypeError, match="different endpoints.*use \\*"):
        _ = a.x @ b.x


def test_overlapping_tensor_support_raises():
    """Tensoring an operator with an expression that already spans its endpoint raises."""
    a = EndpointOps(label="a", space=FockSpace(3))
    b = EndpointOps(label="b", space=FockSpace(3))
    with pytest.raises(TypeError, match="overlapping"):
        _ = a.n * (a.n * b.n)


def test_tensor_labels_preserve_authored_order_for_unequal_dimensions():
    """Tensor-product labels reflect authorship order, not endpoint dimension or sorting."""
    a = EndpointOps(label="a", space=FockSpace(3))
    b = EndpointOps(label="b", space=FockSpace(5))
    assert (a.n * b.n).labels == ("a", "b")
    assert (b.n * a.n).labels == ("b", "a")


def test_opaque_function_displays_arguments_and_stays_differentiable(jax_arrays):
    """A matrix function remains opaque in display while its bound values trace through JAX."""
    omega = PhysicsExpr.parameter(scope="q", name="freq", symbol=r"\omega")
    expr = PhysicsExpr.from_function(
        lambda value: jnp.diag(jnp.asarray([0.0, value], dtype=complex)),
        omega,
        labels=("q",),
        dims=(2,),
        name=r"\hat X",
    )

    assert expr.latex() == r"\hat X\!\left(\omega_{q}\right)"
    def loss(value):
        return jnp.real(expr.matrix({"q.freq": value}, backend=jax_arrays)[1, 1])

    assert jax.grad(loss)(jnp.asarray(5.0)) == pytest.approx(1.0)

    from quchip.declarative import DeviceModel, Scalar, parameter

    class OpaqueDevice(DeviceModel):
        freq: Scalar = parameter(symbol=r"\omega")

        def local_hamiltonian(self, op, p):
            _ = (op, p)
            return lambda freq: jnp.diag(jnp.asarray([0.0, freq], dtype=complex))

    device = OpaqueDevice(freq=5.0, levels=2, label="opaque")
    authored = device.unresolved_hamiltonian()
    assert authored.latex() == r"\hat H_{opaque}\!\left(\omega_{opaque}\right)"

    def device_loss(value):
        rebound = OpaqueDevice(freq=value, levels=2, label="opaque")
        return jnp.real(rebound.unresolved_hamiltonian().matrix(backend=jax_arrays)[1, 1])

    assert jax.grad(device_loss)(jnp.asarray(5.0)) == pytest.approx(1.0)


@pytest.mark.parametrize("dim", [3, 8, 40])
def test_authored_entry_support_of_products_matches_brute_force(dim):
    """The support of authored products and sums equals an entry-by-entry reference, empty rows included."""
    import numpy as np

    from quchip.declarative.expr import authored_entry_support

    rng = np.random.default_rng(dim)
    sa, sb, sc = (rng.random((dim, dim)) < density for density in (0.1, 0.3, 0.7))
    sa[rng.integers(dim), :] = sb[:, rng.integers(dim)] = False
    a, b, c = (
        PhysicsExpr.from_matrix(np.where(s, rng.standard_normal((dim, dim)), 0.0), labels=("q",), dims=(dim,))
        for s in (sa, sb, sc)
    )

    def product(x, y):
        return np.array([[any(x[i, k] and y[k, j] for k in range(dim)) for j in range(dim)] for i in range(dim)])

    np.testing.assert_array_equal(authored_entry_support(a @ b), product(sa, sb))
    np.testing.assert_array_equal(
        authored_entry_support(a @ b @ c + 2.0 * c @ a), product(product(sa, sb), sc) | product(sc, sa)
    )
