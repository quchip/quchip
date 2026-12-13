"""Captured reduction maps preserve retained-state norm and observable meaning."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quchip import Capacitive, Chip, DuffingTransmon, Exact, Resonator, eliminate


def _model(backend, g=0.05):
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3, label="q")
    r = Resonator(freq=7.0, levels=3, label="r")
    return Chip([q, r], [Capacitive(q, r, g=g)], backend=backend, approximation=Exact())


@pytest.mark.parametrize("method", ["sw", "exact"])
def test_reduction_map_gradient_matches_finite_difference(method):
    def population(g):
        model = _model("dynamiqs", g)
        mapping = eliminate(model, "r", method=method).mapping
        lifted = mapping.lift_state(jnp.array([0., 1., 0.])).to_array()
        return jnp.real(jnp.abs(lifted[1, 0]) ** 2)

    g, step = .05, 1e-5
    expected = (population(g + step) - population(g - step)) / (2 * step)
    assert jax.jit(jax.grad(population))(g) == pytest.approx(float(expected), rel=1e-6, abs=1e-10)


def test_sw_map_preserves_norm_while_dynamics_converge_perturbatively():
    from scipy.linalg import expm

    errors = []
    h_errors = []
    for g in (.1, .05, .025):
        source = _model("qutip", g)
        result = eliminate(source, "r")
        b = np.asarray(result.mapping.embedding)
        h = np.asarray(source.resolve(frame="lab").hamiltonian().matrix())
        hr = np.asarray(result.chip.resolve(frame="lab").hamiltonian().matrix())
        ket = np.array([0., 1., 0.])
        errors.append(np.linalg.norm(expm(-2j * np.pi * h * .3) @ b @ ket - b @ expm(-2j * np.pi * hr * .3) @ ket))
        h_errors.append(np.linalg.norm(b.conj().T @ h @ b - hr))
        np.testing.assert_allclose(b.conj().T @ b, np.eye(3), atol=1e-12)
    # This parity-symmetric model has fourth-order projected-H error;
    # its omitted subspace leakage already affects full dynamics at second order.
    assert np.all(np.asarray(errors[:-1]) / errors[1:] > 3.8)
    assert np.all(np.asarray(h_errors[:-1]) / h_errors[1:] > 15.)
