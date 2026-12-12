"""Check explicit export against bipartite states, oscillator spectra and a rotating carrier."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import sparse

from quchip import Chip, Resonator, RWA
from quchip.algebra import ArrayOperator, CanonicalOperator
from quchip.declarative.expr import PhysicsExpr
from quchip.declarative.signals import Carrier


@pytest.fixture(params=["qutip", pytest.param("dynamiqs", marks=pytest.mark.optional_backend)])
def library(request):
    """Use the target library directly, independently of the chip's selected backend."""
    return pytest.importorskip(request.param)


def _pair():
    return Chip([Resonator(freq=5., levels=2, label="a"), Resonator(freq=7., levels=3, label="b")],
                frame="lab", approximation=RWA())


def _matrix(native):
    return native.full() if hasattr(native, "full") else np.asarray(native)


def test_entangled_state_keeps_its_subsystems_and_relative_phase(library):
    """A 2 × 3 state has reduced purity 0.58 and a purely imaginary |00⟩⟨12| coherence."""
    chip = _pair()
    ket = np.sqrt(.7) * chip.bare_state() + 1j * np.sqrt(.3) * chip.bare_state(a=1, b=2)
    key = library.__name__
    state, bra, rho = [x.to_backend(key) for x in (ket, ket.dag(), ket @ ket.dag())]
    if key == "qutip":
        assert isinstance(state, library.Qobj)
        assert (state.dims, bra.dims, rho.dims) == ([[2, 3], [1]], [[1], [2, 3]], [[2, 3], [2, 3]])
    else:
        assert isinstance(state, library.QArray)
        assert state.dims == bra.dims == rho.dims == (2, 3)
    # Only roundoff from the two square roots, products and partial trace.
    np.testing.assert_array_equal(_matrix(bra), _matrix(state).conj().T)
    assert abs(_matrix(rho)[0, 5] + 1j * np.sqrt(.21)) < 1e-15
    for x in (state, rho):
        reduced = _matrix(x.ptrace(0))
        np.testing.assert_allclose(reduced, np.diag([.7, .3]), rtol=0, atol=1e-15)
        assert abs(np.trace(reduced @ reduced) - .58) < 1e-15


def test_hamiltonian_keeps_sparse_storage_and_ordinary_frequencies(library, monkeypatch):
    """The chip gives H/h in GHz and its resolved terms give 2π H/h in rad/ns."""
    chip = _pair()
    model = chip.resolve()
    expected = np.diag([0., 7., 14., 5., 12., 19.])
    key = library.__name__

    def reject_dense(*args, **kwargs):
        pytest.fail("The sparse Hamiltonian should reach the solver without a dense copy.")

    with monkeypatch.context() as patch:
        patch.setattr(CanonicalOperator, "to_dense", reject_dense)
        patch.setattr(sparse.csr_array, "toarray", reject_dense)
        exports = [h.to_backend(key) for h in
                   (chip.hamiltonian(), chip.unresolved_hamiltonian(), model.hamiltonian())]
        generators = [(term.coefficient, term.operator.to_backend(key)) for term in model.static_terms]
    for native in exports:
        if key == "qutip":
            assert native.dims == [[2, 3], [2, 3]] and isinstance(native.data, library.data.CSR)
        else:
            assert native.dims == (2, 3) and native.layout is library.dia
        # At most a few roundoff units for conversion into angular units and back.
        np.testing.assert_allclose(_matrix(native), expected, rtol=1e-15, atol=0)
    total = sum(scale * _matrix(operator) for scale, operator in generators)
    np.testing.assert_allclose(total, 2 * np.pi * expected, rtol=1e-15, atol=0)


@pytest.mark.unit
def test_tiny_quadratures_survive_export(library):
    """A component smaller than QuTiP's sparse tidy-up threshold must survive even beside a large one."""
    entries = np.array([[0., 1. + 1.e-18j], [1.e-18, 0.]])
    native = ArrayOperator(sparse.csr_array(entries)).to_backend(library.__name__)
    np.testing.assert_array_equal(_matrix(native), entries)


def test_expression_uses_given_time_and_parameter(library):
    """A quarter cycle rotates a coefficient by −i."""
    weight = PhysicsExpr.parameter(scope="q", name="a")
    carrier = PhysicsExpr.from_signal(Carrier(2 * np.pi))
    expression = (weight * carrier) * PhysicsExpr.from_matrix(np.diag([0., 1.]), labels=("q",), dims=(2,))
    key = library.__name__
    with pytest.raises(ValueError, match="t is required"):
        expression.to_backend(key, bindings={"q.a": 2.})
    native = expression.to_backend(key, t=.25, bindings={"q.a": 2.})
    np.testing.assert_allclose(_matrix(native), np.diag([0., -2j]), rtol=0, atol=1e-15)


@pytest.mark.optional_backend
@pytest.mark.validation
def test_jit_and_gradient_through_both_hamiltonian_exports():
    """The one-excitation energy is the mode frequency with derivative one on both sparse paths."""
    dq = pytest.importorskip("dynamiqs")
    for hamiltonian in (Chip.hamiltonian, Chip.unresolved_hamiltonian):
        def energy(freq):
            chip = _pair().with_params({"a.freq": freq})
            native = hamiltonian(chip).to_backend("dynamiqs")
            assert native.layout is dq.dia
            return jnp.real(native.to_jax()[3, 3])

        values, slopes = jax.jit(jax.vmap(jax.value_and_grad(energy)))(jnp.array([4.1, 5.2]))
        np.testing.assert_allclose(values, [4.1, 5.2], rtol=1e-14)
        np.testing.assert_allclose(slopes, 1., rtol=1e-14)


@pytest.mark.unit
def test_invalid_backend_scalar_and_qutip_tracers_raise():
    """Scalar expressions, unknown backends and traced QuTiP inputs fail explicitly."""
    op = ArrayOperator(sparse.eye_array(2, format="csr"))
    with pytest.raises(ValueError, match="Unknown backend"):
        op.to_backend("other")
    with pytest.raises(TypeError, match="operator or a state"):
        PhysicsExpr.literal(2.).to_backend("qutip")
    with pytest.raises(ValueError, match="dynamiqs"):
        jax.make_jaxpr(lambda x: (x * op).to_backend("qutip"))(1.)
