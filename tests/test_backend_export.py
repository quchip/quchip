"""Check explicit export against bipartite states, oscillator spectra and a rotating carrier."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import sparse

from quchip import Capacitive, Chip, Resonator, RWA
from quchip.algebra import ArrayOperator, CanonicalOperator
from quchip.declarative.expr import PhysicsExpr
from quchip.declarative.signals import Carrier
from quchip.engine.bands import decompose_canonical_bands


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
    """A 2 × 3 state has reduced purity 0.58 and a purely imaginary |02⟩⟨10| coherence."""
    chip = _pair()
    ket = np.sqrt(.7) * chip.bare_state(b=2) + 1j * np.sqrt(.3) * chip.bare_state(a=1)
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
    assert abs(_matrix(rho)[2, 3] + 1j * np.sqrt(.21)) < 1e-15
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


def _repeated_csr(values):
    return CanonicalOperator.from_csr(values, np.array([1, 1, 0, 0]), np.array([0, 2, 4]),
                                      shape=(2, 2), dims=(2,), subsystem_labels=("q",))


def _padded_dia(values):
    return CanonicalOperator.from_dia(values, np.array([1]), shape=(2, 2), dims=(2,), subsystem_labels=("q",))


def _repeated_dia(values):
    return CanonicalOperator.from_dia(values, np.array([0, 0]), shape=(2, 2), dims=(2,), subsystem_labels=("q",),
                                      support=np.array([[True, False], [True, True]]))


def _masked_dia(values):
    return CanonicalOperator.from_dia(values, np.array([0]), shape=(2, 2), dims=(2,), subsystem_labels=("q",),
                                      support=np.array([[True, False]]))


@pytest.mark.unit
def test_canonical_export_adds_repeated_coordinates_and_skips_padding(library):
    """CSR contributions combine at (0,1) and cancel at (1,0). DIA column 0 has no row on offset +1."""
    for operator, entry in [(_repeated_csr(np.array([1., 2j, -1e13, 1e13])), 1. + 2j),
                            (_padded_dia(np.array([[99., 2.]])), 2.)]:
        expected = [[0., entry], [0., 0.]]
        np.testing.assert_array_equal(operator.to_dense(), expected)
        # The cancelled pair contributes nothing to the relative cutoff of the surviving band.
        bands = decompose_canonical_bands(operator, 2)
        assert list(bands) == [1]
        np.testing.assert_array_equal(bands[1].to_dense(), expected)
        native = operator.to_backend(library.__name__)
        if library.__name__ == "qutip":
            assert isinstance(native.data, library.data.CSR)
        else:
            assert native.layout is library.dia
        np.testing.assert_array_equal(_matrix(native), expected)


@pytest.mark.unit
def test_repeated_diagonal_adds_only_the_entries_in_each_row(library):
    """The first column cancels. Only the second stored diagonal contributes to the second column."""
    xp = jnp if library.__name__ == "dynamiqs" else np
    operator = _repeated_dia(xp.array([[2., 9.], [-2., 3.]]))
    assert isinstance(operator.values, xp.ndarray)
    expected = np.diag([0., 3.])
    np.testing.assert_array_equal(operator.to_dense(), expected)
    np.testing.assert_array_equal(_matrix(operator.to_backend(library.__name__)), expected)


@pytest.mark.unit
def test_canonical_support_is_owned_and_excludes_a_filled_position(library):
    """A stored 9 lies outside the support. A second diagonal holds only padding and a masked value."""
    from quchip.algebra.array import array_kernel
    from quchip.engine.bands import canonical_to_coo, prune_zero_diagonals

    support = np.array([[True, False, True, True], [True, True, False, True]])
    values = np.array([[2., 9., -1., 3.], [99., 0., 8., 0.]])
    meta = dict(shape=(4, 4), dims=(2, 2), subsystem_labels=("a", "b"))
    operator = CanonicalOperator.from_dia(values, np.array([0, 1]), support=support, **meta)
    key = operator.fingerprint()
    support[...] = True
    assert not operator.support.flags.writeable and not operator.support[0, 1]
    assert operator.fingerprint() == key
    assert CanonicalOperator.from_dia(values, np.array([0, 1]), support=support, **meta).fingerprint() != key
    expected = np.diag([2., 0., -1., 3.])
    np.testing.assert_array_equal(operator.diagonal(), np.diag(expected))
    np.testing.assert_array_equal(operator.to_dense(), expected)
    np.testing.assert_array_equal(array_kernel().from_canonical_operator(operator).to_array(), expected)
    np.testing.assert_array_equal(_matrix(operator.to_backend(library.__name__)), expected)
    rows, cols, entries = canonical_to_coo(operator)
    np.testing.assert_array_equal([rows, cols, entries], [[0, 2, 3], [0, 2, 3], [2., -1., 3.]])
    pruned = prune_zero_diagonals(operator)
    np.testing.assert_array_equal(pruned.offsets, [0])
    np.testing.assert_array_equal(pruned.support, [[True, False, True, True]])
    np.testing.assert_array_equal(pruned.to_dense(), expected)


@pytest.mark.optional_backend
@pytest.mark.validation
def test_sparse_export_derivative_distinguishes_cancellation_from_padding():
    """Each summand of a vanishing entry has derivative one. Padding has derivative zero."""
    dq = pytest.importorskip("dynamiqs")

    def sums(values, build):
        op = build(values)
        if build is _masked_dia:
            full = CanonicalOperator.from_dia(values, np.array([0]), shape=op.shape, dims=op.dims,
                                              subsystem_labels=op.subsystem_labels)
            assert full.fingerprint() != op.fingerprint()
        native = op.to_backend("dynamiqs")
        assert native.layout is dq.dia
        bands = decompose_canonical_bands(op, 2)
        return jnp.real(jnp.stack([op.to_dense().sum(), native.to_jax().sum(),
                                   sum(band.to_dense().sum() for band in bands.values())]))

    for build, values, expected in [(_repeated_csr, [1., 2., -3., 3.], [1., 1., 1., 1.]),
                                    (_padded_dia, [[99., 2.]], [[0., 1.]]),
                                    (_masked_dia, [[2., 0.]], [[1., 0.]]),
                                    (_repeated_dia, [[2., 0.], [-2., 3.]], [[1., 0.], [1., 1.]])]:
        slopes = jax.jit(jax.jacrev(sums), static_argnums=1)(jnp.asarray(values), build)
        np.testing.assert_array_equal(slopes, [expected, expected, expected])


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


@pytest.mark.optional_backend
@pytest.mark.validation
def test_rotating_exchange_export_keeps_the_zero_coupling_derivative():
    """The exchange element is g exp(−4πit) in GHz at a detuning of −2 GHz."""
    pytest.importorskip("dynamiqs")
    a, b = _pair().devices

    def exchange(g, t):
        chip = Chip([a, b], [Capacitive(a, b, g=g)], approximation=RWA(), frame={"a": 5., "b": 7.})
        return chip.hamiltonian().to_backend("dynamiqs", t=t).to_jax()[3, 1]

    slopes = jax.jit(jax.grad(lambda g, t: exchange(g, t).real, argnums=(0, 1)))
    # The phase at 1/8 ns is −π/2. Allow roundoff in the angular frequencies.
    np.testing.assert_allclose(exchange(.02, .125), -.02j, rtol=1e-14)
    np.testing.assert_allclose(slopes(0., 0.)[0], 1., rtol=1e-14)
    np.testing.assert_allclose(slopes(.02, .125)[1], -.08 * np.pi, rtol=1e-14)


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
