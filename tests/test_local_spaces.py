from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from quchip.devices.fluxonium import Fluxonium
from quchip.devices.transmon.charge_basis import ChargeBasisTransmon
from quchip.declarative.basis import resolve_local_basis


@pytest.mark.validation
@pytest.mark.parametrize("device, value", [
    (lambda x: Fluxonium(E_C=1.0, E_J=4.0, E_L=1.0, phi_ext=x, levels=3, num_basis=60), 0.3),
    (lambda x: Fluxonium(E_C=1.0, E_J=4.0, E_L=1.0, phi_ext=0.3, levels=3, num_basis=60, phi_max=x), 15.0),
    (lambda x: ChargeBasisTransmon(E_C=0.3, E_J=6.0, n_g=x, levels=3, num_basis=21), 0.2),
])
def test_space_device_frequency_gradients_match_central_differences(device, value) -> None:
    gradient = jax.grad(lambda x: device(x).freq)(value)
    step = 1e-5
    reference = (device(value + step).freq - device(value - step).freq) / (2 * step)
    assert gradient == pytest.approx(reference, rel=1e-5, abs=1e-9)


@pytest.mark.unit
def test_eigen_basis_record_exposes_and_applies_the_local_transform() -> None:
    """The local projector is Hermitian and idempotent, and its transformed Hamiltonian is diagonal."""
    hamiltonian = jnp.asarray([[1.0, 0.2, 0.0], [0.2, 2.0, 0.0], [0.0, 0.0, 5.0]])

    basis = resolve_local_basis(hamiltonian, basis="eigen", levels=2)

    assert basis.native_dim == 3
    assert basis.resolved_dim == 2
    np.testing.assert_allclose(basis.projector, basis.projector.conj().T)
    np.testing.assert_allclose(basis.projector @ basis.projector, basis.projector, atol=1e-12)
    np.testing.assert_allclose(basis.transform_operator(hamiltonian), np.diag(basis.energies), atol=1e-12)


@pytest.mark.unit
def test_eigen_basis_requires_an_explicit_retained_dimension() -> None:
    with pytest.raises(ValueError, match="levels"):
        resolve_local_basis(jnp.eye(3), basis="eigen")


@pytest.mark.validation
def test_local_basis_gradient_ignores_degeneracy_confined_to_discarded_levels() -> None:
    operator = jnp.diag(jnp.asarray([1.0, -1.0, 0.0, 0.0]))

    def observable(coupling):
        hamiltonian = jnp.asarray(
            [
                [0.0, coupling, 0.0, 0.0],
                [coupling, 2.0, 0.0, 0.0],
                [0.0, 0.0, 10.0, 0.0],
                [0.0, 0.0, 0.0, 10.0],
            ]
        )
        basis = resolve_local_basis(hamiltonian, basis="eigen", levels=2)
        projected = basis.transform_operator(operator)
        return basis.energies[1] + jnp.real(projected[0, 0])

    gradient = jax.jit(jax.grad(observable))(0.3)
    finite_difference = (observable(0.300001) - observable(0.299999)) / 0.000002

    assert jnp.isfinite(gradient)
    assert gradient == pytest.approx(finite_difference, rel=1e-5)
