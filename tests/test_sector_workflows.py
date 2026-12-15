"""Exact excitation sectors across static queries and inverse design."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


from quchip import ChargeDrive, Chip, DuffingTransmon, Exact, fit_a_dress
from quchip.declarative import CouplingModel, Scalar, parameter


class Exchange(CouplingModel):
    g: Scalar = parameter(unit="GHz")

    def interaction(self, a, b, p):
        return p.g * (a.adag * b.a + a.a * b.adag)


def pair(*, backend="qutip"):
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = DuffingTransmon(freq=5.4, anharmonicity=-0.22, levels=3, label="r")
    chip = Chip([q, r], [Exchange(q, r, g=0.04, label="qr")], approximation=Exact(), backend=backend)
    chip.wire(ChargeDrive(q, label="xy"))
    return chip


@pytest.mark.optional_backend
@pytest.mark.validation
def test_exact_sector_frequency_and_drive_gradients_match_analytic_exchange():
    """JIT keeps the exact sector and matches derivatives of the two-mode mixing angle."""
    pytest.importorskip("dynamiqs")
    chip = pair(backend="dynamiqs")

    def outputs(g):
        bound = chip.with_params({"qr.g": g})
        assert bound.analysis.sector_model() is not None
        return jnp.stack([bound.freq("q"), jnp.abs(bound.drive_matrix_elements("q")["xy"])])

    def reference(g):
        gap = jnp.sqrt(0.2**2 + g**2)
        return jnp.stack([5.2 - gap, jnp.sqrt((1 + 0.2 / gap) / 2)])

    actual = jax.jit(lambda g: (outputs(g), jax.jacrev(outputs)(g)))
    def expected(g):
        return reference(g), jax.jacrev(reference)(g)
    for g in (0.02, 0.07):
        np.testing.assert_allclose(actual(g), expected(g), rtol=1e-10, atol=1e-12)


@pytest.mark.validation
@pytest.mark.optional_backend
def test_traced_counter_rotating_frequency_uses_the_full_eigensystem_as_eager():
    """A traced frequency keeps the full eigensystem that plain evaluation uses for counter-rotating terms."""
    pytest.importorskip("dynamiqs")
    from quchip import Capacitive, Resonator

    q = DuffingTransmon(freq=5., anharmonicity=-.25, levels=3, label="q")
    r = Resonator(freq=6., levels=3, label="r")
    chip = Chip([q, r], [Capacitive(q, r, g=.06)], approximation=Exact(), backend="dynamiqs")

    def frequency(x):
        bound = chip.with_params({"q.freq": x})
        assert bound.analysis.sector_model() is None
        return bound.freq("q")

    value, derivative = jax.jit(jax.value_and_grad(frequency))(5.)
    step = 1e-4
    difference = (frequency(5. + step) - frequency(5. - step)) / (2 * step)
    # Plain and compiled calls diagonalize the same 9 x 9 Hamiltonian, so only round-off differs.
    np.testing.assert_allclose(value, frequency(5.), atol=1e-12)
    np.testing.assert_allclose(jax.grad(frequency)(5.), derivative, atol=1e-12)
    # The central difference has O(step²) truncation error near 1e-10 and round-off divided by the step.
    np.testing.assert_allclose(derivative, difference, atol=1e-9)


def test_projected_cascade_port_is_not_declared_conserving():
    """A retained map that mixes a cascaded port's levels defeats the proof, so the default state is dressed."""
    from quchip import EffectiveTerms, PortNetwork, QuantumSequence
    from quchip.chip.effective import OperatorProjection

    a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=2, label="a")
    b = DuffingTransmon(freq=5.2, anharmonicity=-0.25, levels=2, label="b")
    network = PortNetwork(label="line")
    upstream, downstream = network.port("a_out", target=a, rate=1.0), network.port("b_out", target=b, rate=1.0)
    network.cascade(upstream, downstream)
    network.expose("line", input=upstream.input, output=downstream.output)
    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
    rotated = EffectiveTerms(("a",), (2,), np.zeros((2, 2)), label="rotated",
                             projection=OperatorProjection(("a",), (2,), ("a",), (2,), hadamard))
    chip = Chip([a, b], port_network=network, effective_terms=[rotated], approximation=Exact())
    # The Hadamard map gives the upstream port weights -1, 0, 1. Multiplying by b† subtracts
    # one from each. The Hermitian conjugate supplies the opposite changes of the cascade.
    lower = np.array([[0., 1.], [0., 0.]])
    product = np.kron(hadamard.T @ lower @ hadamard, lower.T)
    lab = np.diag([0., 5.2, 5., 10.2]) + (product - product.T) / (4j * np.pi)
    np.testing.assert_allclose(chip.resolve(frame="lab").hamiltonian().matrix(), lab, rtol=0., atol=1.e-14)
    structure = chip.excitation_structure()
    assert not structure.conserves
    assert [(term.label, term.changes) for term in structure.breaking] == [
        ("a_out -> b_out", frozenset({-2, -1, 0, 1, 2})), ("a_out", frozenset({-1, 0, 1})),
    ]
    default = QuantumSequence(chip).build_problem([0.0, 1.0]).initial_state
    default = np.ravel(np.asarray(chip.backend.to_array(default)))
    np.testing.assert_allclose(default, np.ravel(np.asarray(chip.backend.to_array(chip.state({})))), atol=1e-12)
    assert abs(default[0]) < 1 - 1e-6


@pytest.mark.optional_backend
def test_traced_sector_state_matches_the_eager_state_and_central_differences():
    """A traced sector state equals the eager state, and its derivative matches central differences."""
    pytest.importorskip("dynamiqs")
    chip = pair(backend="dynamiqs")

    def state(g):
        bound = chip.with_params({"qr.g": g})
        return jnp.ravel(bound.state(q=1).to_array())

    np.testing.assert_allclose(jax.jit(state)(0.04), state(0.04), atol=1e-12)
    _, tangent = jax.jvp(jax.jit(state), (0.04,), (1.0,))
    central = (state(0.04 + 1e-6) - state(0.04 - 1e-6)) / 2e-6
    np.testing.assert_allclose(tangent, central, atol=1e-8)
    assert float(jnp.max(jnp.abs(tangent))) > 0.1


@pytest.mark.optional_backend
def test_fit_rechecks_dimension_when_tracing_cannot_prove_conservation():
    """Opaque traced matrix support cannot expand a fit beyond its requested dimension limit."""
    pytest.importorskip("dynamiqs")

    class MatrixExchange(Exchange):
        def interaction(self, a, b, p):
            lowering = np.diag(np.sqrt(np.arange(1, 3)), 1)
            return self.g * (np.kron(lowering.T, lowering) + np.kron(lowering, lowering.T))

    q, r = pair().devices
    chip = Chip([q, r], [MatrixExchange(q, r, g=.04, label="qr")], approximation=Exact(), backend="dynamiqs")
    assert chip.excitation_structure().largest_block(1) == 2
    with pytest.raises(ValueError, match="dimension 9, exceeding max_hilbert_dim=2"):
        fit_a_dress(chip, constraints={"q": {"freq": 4.95, "anharmonicity": None},
                                      "r": {"freq": None, "anharmonicity": None},
                                      "qr": {"coupling_strength": None}},
                     vary={"qr": ["g"]}, max_hilbert_dim=2)


@pytest.mark.optional_backend
def test_eager_sector_derivatives_match_central_differences():
    """Eager jacrev and grad of dressed sector queries match central differences."""
    pytest.importorskip("dynamiqs")
    chip = pair(backend="dynamiqs")
    queries = {"freq": lambda bound: bound.freq("q"),
               "dispersive_shift": lambda bound: bound.dispersive_shift("q", "r"),
               "kerr_matrix": lambda bound: bound.kerr_matrix().values.ravel()}
    point, steps = np.array([5.0, 0.04]), np.diag([1e-4, 1e-5])
    for name, read in queries.items():
        def query(x, read=read):
            return read(chip.with_params({"q.freq": x[0], "qr.g": x[1]}))
        central = np.stack([(np.asarray(query(point + step)) - np.asarray(query(point - step))) / (2 * step.sum())
                            for step in steps], axis=-1)
        jacobian = np.asarray(jax.jacrev(query)(jnp.asarray(point)))
        np.testing.assert_allclose(jacobian, central, rtol=1e-6, atol=1e-9, err_msg=name)
        if name != "kerr_matrix":
            np.testing.assert_allclose(jax.grad(query)(jnp.asarray(point)), jacobian, rtol=1e-12, err_msg=name)
