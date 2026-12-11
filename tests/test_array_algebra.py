"""The array kernel alone: its operators, their arithmetic, its storage and its eigensystem, with no solver."""

from __future__ import annotations

import math

import jax
import numpy as np
import pytest
from scipy import sparse

from quchip.algebra.diagonals import Diagonals
from quchip.algebra import (
    ArrayAlgebra,
    ArrayOperator,
    CanonicalOperator,
    OperatorAlgebra,
    active_algebra,
    algebra_context,
    scoped_algebra,
)

pytestmark = pytest.mark.unit


@pytest.fixture(params=[True, False], ids=["csr", "dense"])
def kernel(request) -> ArrayAlgebra:
    """The kernel with CSR product operators, and with dense ones."""
    return ArrayAlgebra(sparse=request.param)


def test_operator_arithmetic_follows_the_documented_rules(kernel: ArrayAlgebra) -> None:
    """Sums, scalar factors, the matrix product and dag give the matrix results, on local and product operators."""
    a = kernel.destroy(3)
    number = np.diag([0.0, 1.0, 2.0])
    np.testing.assert_allclose(np.asarray(kernel.dag(a) @ a), number)
    np.testing.assert_allclose(np.asarray(a.dag() @ a + 2 * a - a / 2 + 0), number + 1.5 * np.asarray(a))
    np.testing.assert_allclose(np.asarray(sum([a, a, -a])), np.asarray(a))
    np.testing.assert_allclose(np.asarray(0 - a), -np.asarray(a))
    wide = kernel.embed(a, 0, (3, 2))
    np.testing.assert_allclose(np.asarray(wide.dag() @ wide - 0.5j * wide), np.kron(number, np.eye(2))
                               - 0.5j * np.kron(np.asarray(a), np.eye(2)))
    np.testing.assert_allclose(np.asarray(np.asarray(a) @ a), np.asarray(a) @ np.asarray(a))
    np.testing.assert_allclose(np.asarray(np.float64(2.0) * a), 2.0 * np.asarray(a))
    assert (wide + np.asarray(wide)).dims == (3, 2)


def test_arithmetic_raises_where_the_solver_backends_disagree(kernel: ArrayAlgebra) -> None:
    """A product of two operators, a scalar term, a bra times a ket and mismatched dims raise."""
    a = kernel.destroy(3)
    ket = kernel.basis(3, 1)
    with pytest.raises(TypeError, match="a @ b"):
        a * a
    with pytest.raises(TypeError, match="a @ b"):
        a * np.eye(3)
    with pytest.raises(TypeError, match="scalar"):
        a + 1.0
    with pytest.raises(TypeError, match="scalar"):
        2.0 - a
    with pytest.raises(TypeError, match="numpy.vdot"):
        ket.dag() @ ket
    with pytest.raises(ValueError, match="dims"):
        kernel.identity(6) + kernel.tensor(kernel.identity(2), kernel.identity(3))
    with pytest.raises(ValueError, match="dims"):
        kernel.identity(6) @ kernel.tensor(kernel.identity(2), kernel.identity(3))
    with pytest.raises(TypeError):
        a**2


def test_states_keep_their_subsystem_dimensions(kernel: ArrayAlgebra) -> None:
    """Six amplitudes are one six-level ket or a 2 x 3 ket, and each keeps its structure through the algebra."""
    amplitudes = np.arange(1.0, 7.0).reshape(6, 1) / np.sqrt(91.0)
    single = kernel.from_array(amplitudes)
    pair = kernel.from_array(amplitudes, dims=[[2, 3], [1, 1]])
    assert (single.dims, single.column_dims, single.shape) == ((6,), (1,), (6, 1))
    assert (pair.dims, pair.column_dims, pair.shape) == ((2, 3), (1,), (6, 1))
    assert pair.isket and not pair.isoper and pair.dag().isbra and pair.dag().column_dims == (2, 3)
    assert kernel.is_ket(pair) and not kernel.is_ket(kernel.state_to_dm(pair))
    assert kernel.state_to_dm(pair).dims == (2, 3)
    product = kernel.tensor_states(kernel.basis(2, 1), kernel.basis(3, 2))
    assert (product.dims, product.shape) == ((2, 3), (6, 1)) and np.asarray(product)[5, 0] == 1.0
    assert kernel.ptrace(pair, 1, [2, 3]).dims == (3,)
    assert kernel.permute_state(pair, (2, 3), (1, 0)).dims == (3, 2)
    assert kernel.from_array(amplitudes.reshape(-1)).shape == (6, 1)
    assert kernel.norm(pair) == pytest.approx(1.0)
    assert kernel.is_native_state(pair) and not kernel.is_native_state(amplitudes)
    with pytest.raises(ValueError, match="dims"):
        kernel.from_array(amplitudes, dims=[[2, 2], [1, 1]])


def test_product_operators_with_numbers_are_csr_and_traced_ones_are_diagonals() -> None:
    """Local operators are NumPy arrays, product operators CSR, traced operators diagonals, traced kets JAX arrays."""
    kernel = ArrayAlgebra()
    a = kernel.destroy(3)
    assert isinstance(a.data, np.ndarray)
    products = [
        kernel.embed(a, 1, (2, 3)),
        kernel.tensor(kernel.identity(2), a),
        kernel.embed_two_body(kernel.tensor(a, kernel.identity(2)), 2, 0, (2, 4, 3)),
        kernel.diag(np.arange(6.0), dims=[[2, 3], [2, 3]]),
        kernel.compact_operator([0, 1], [1, 0], [1.0, 1.0], 3),
    ]
    assert all(sparse.issparse(op.data) for op in products)
    assert sparse.issparse((products[0] @ products[1] + 2.0 * products[0]).data)
    assert isinstance(kernel.tensor_states(kernel.basis(2, 0), kernel.basis(3, 0)).data, np.ndarray)
    dense = ArrayAlgebra(sparse=False)
    assert isinstance(dense.embed(dense.destroy(3), 1, (2, 3)).data, np.ndarray)

    def traced_storage(x):
        scaled = x * kernel.embed(a, 1, (2, 3))
        embedded = kernel.embed(x * a, 1, (2, 3))
        assert isinstance(scaled.data, Diagonals) and isinstance(embedded.data, Diagonals)
        assert isinstance(kernel.embed_two_body(kernel.tensor(x * a, kernel.identity(2)), 2, 0, (2, 4, 3)).data,
                          Diagonals)
        state = kernel.coherent(3, x)
        assert isinstance(state.data, jax.Array)
        return kernel.to_array(scaled + embedded @ embedded.dag()).trace().real + kernel.expect(x * a, state).real

    # Tracing alone runs the assertions on traced values, and compiles nothing.
    jax.make_jaxpr(traced_storage)(0.7)


@pytest.mark.parametrize("layout", ["dense", "csr", "dia"])
def test_canonical_round_trip_keeps_values_dims_and_layout(kernel: ArrayAlgebra, layout: str) -> None:
    """A canonical operator in each layout converts to a kernel operator and back with its values and dims."""
    banded = (np.diag(np.arange(1.0, 7.0)) + np.diag(np.arange(1.0, 5.0) * 1j, 2)).astype(complex)
    common = {"dims": (2, 3), "subsystem_labels": ("0", "1")}
    if layout == "dense":
        canonical = CanonicalOperator.from_dense(banded, **common)
    elif layout == "csr":
        csr = sparse.csr_array(banded)
        canonical = CanonicalOperator.from_csr(csr.data, csr.indices, csr.indptr, shape=(6, 6), **common)
    else:
        dia = sparse.dia_array(banded)
        canonical = CanonicalOperator.from_dia(dia.data, dia.offsets, shape=(6, 6), **common)
    native = kernel.from_canonical_operator(canonical)
    assert native.dims == (2, 3)
    np.testing.assert_array_equal(np.asarray(native), banded)
    back = kernel.to_canonical_operator(native)
    assert back.dims == (2, 3) and back.subsystem_labels == ("0", "1")
    assert back.layout == ("dense" if layout == "dense" or not kernel.sparse else "csr")
    np.testing.assert_array_equal(np.asarray(back.to_dense()), banded)
    with pytest.raises(ValueError, match="square"):
        kernel.to_canonical_operator(kernel.basis(3, 0))


def test_eigensystem_matches_an_analytic_two_level_problem(kernel: ArrayAlgebra) -> None:
    """A two-level matrix gives its analytic eigenvalues, orthonormal eigenvectors and kets with the operator's dims."""
    delta, g = 0.6, 0.2
    matrix = np.array([[0.0, g], [g, delta]], dtype=complex)
    system = kernel.eigensystem_data(kernel.from_array(matrix))
    split = math.sqrt(delta**2 + 4 * g**2)
    np.testing.assert_allclose(system.eigenvalues, [(delta - split) / 2, (delta + split) / 2], atol=1e-14)
    vectors = system.eigenvector_matrix
    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(2), atol=1e-14)
    np.testing.assert_allclose(matrix @ vectors, vectors * system.eigenvalues, atol=1e-14)
    np.testing.assert_allclose(kernel.eigenenergies(kernel.from_array(matrix)), system.eigenvalues, atol=1e-14)
    wide = kernel.eigensystem_data(kernel.tensor(kernel.from_array(matrix), kernel.identity(3)))
    assert wide.eigenstates[0].dims == (2, 3) and wide.eigenstates[0].isket
    projector = wide.eigenvector_matrix[:, :3] @ wide.eigenvector_matrix[:, :3].conj().T
    lowest = vectors[:, :1] @ vectors[:, :1].conj().T
    np.testing.assert_allclose(projector, np.kron(lowest, np.eye(3)), atol=1e-12)


def test_eigensystem_reads_only_the_lower_triangle(kernel: ArrayAlgebra) -> None:
    """The kernel always solves the Hermitian problem, so an asymmetric upper triangle changes nothing."""
    lower = np.array([[1.0, 0.0], [2.0, 3.0]], dtype=complex)
    skewed = lower + np.array([[0.0, 2.0 + 1e-6], [0.0, 0.0]])
    np.testing.assert_array_equal(
        kernel.eigensystem_data(kernel.from_array(skewed)).eigenvalues, np.linalg.eigvalsh(lower)
    )


def test_gradient_passes_through_the_eigensystem() -> None:
    """A traced coupling gives the analytic derivative of the lowest eigenvalue."""
    kernel = ArrayAlgebra()
    delta, g = 0.6, 0.2

    def lowest(coupling):
        matrix = delta * kernel.number(2) + coupling * (kernel.destroy(2) + kernel.create(2))
        return kernel.eigensystem_data(matrix).eigenvalues[0]

    assert jax.grad(lowest)(g) == pytest.approx(-2 * g / math.sqrt(delta**2 + 4 * g**2), abs=1e-12)


@pytest.mark.parametrize("levels", [2, 5, 30])
def test_default_coherent_state_is_the_displaced_vacuum_of_the_kernel(kernel: ArrayAlgebra, levels: int) -> None:
    """The coherent state that a custom algebra inherits equals the kernel's at 2, 5 and 30 levels, with norm 1."""
    for alpha in (1.0, 0.5 + 0.2j):
        state = OperatorAlgebra.coherent(kernel, levels, alpha)
        assert state.shape == (levels, 1)
        assert kernel.norm(state) == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(np.asarray(state), np.asarray(kernel.coherent(levels, alpha)), rtol=0, atol=1e-14)
    # The analytic series, cut at two levels, is exp(-1/2) (1, 1) for alpha = 1.
    two = np.asarray(OperatorAlgebra.coherent(kernel, 2, 1.0)).reshape(-1)
    np.testing.assert_allclose(two, [np.cos(1.0), np.sin(1.0)], rtol=0, atol=1e-14)


def test_operator_is_a_pytree_whose_leaf_is_its_matrix(kernel: ArrayAlgebra) -> None:
    """contains_tracer sees a traced operator, a tree map keeps the dims, and no scope means the shared kernel."""
    from quchip.algebra.array import array_kernel
    from quchip.utils.jax_utils import contains_tracer

    ket = kernel.tensor_states(kernel.basis(2, 1), kernel.basis(3, 0))
    doubled = jax.tree_util.tree_map(lambda matrix: 2 * matrix, ket)
    assert isinstance(doubled, ArrayOperator) and (doubled.dims, doubled.column_dims) == ((2, 3), (1,))
    np.testing.assert_array_equal(np.asarray(doubled), 2 * np.asarray(ket))
    assert not contains_tracer(ket)
    seen = []
    jax.make_jaxpr(lambda x: seen.append(contains_tracer(x * ket)) or x)(0.5)
    assert seen == [True]
    assert active_algebra() is array_kernel()


def test_algebra_context_scopes_the_active_algebra(kernel: ArrayAlgebra) -> None:
    """Inside a scope the kernel is the active algebra, a nested scope wins, and the scope ends with its block."""
    from quchip import DuffingTransmon

    assert scoped_algebra() is None
    inner = ArrayAlgebra()
    with algebra_context(kernel):
        assert scoped_algebra() is kernel and active_algebra() is kernel
        with algebra_context(inner):
            assert active_algebra() is inner
        assert active_algebra() is kernel
        lowering = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q").lowering_operator()
    assert scoped_algebra() is None
    assert isinstance(lowering, ArrayOperator)
    np.testing.assert_allclose(np.asarray(lowering), np.diag(np.sqrt([1.0, 2.0]), 1))


def test_product_operators_are_canonical_csr_below_and_above_the_dense_product_size() -> None:
    """A tensor product and an embedding equal the Kronecker products, as CSR arrays in canonical form."""
    kernel = ArrayAlgebra()
    rng = np.random.default_rng(7)
    for dims in ((3, 2, 4), (5, 9, 7)):
        factors = [rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)) for dim in dims]
        factors[1][0, :] = 0.0
        product = kernel.tensor(*(ArrayOperator(factor) for factor in factors))
        middle = kernel.embed(ArrayOperator(factors[1]), 1, dims)
        outer = kernel.embed_two_body(ArrayOperator(np.kron(factors[2], factors[0])), 2, 0, dims)
        ends = np.einsum("ab,cd,ef->acebdf", factors[0], np.eye(dims[1]), factors[2]).reshape(product.shape)
        expected = (
            (product, np.kron(np.kron(factors[0], factors[1]), factors[2])),
            (middle, np.kron(np.kron(np.eye(dims[0]), factors[1]), np.eye(dims[2]))),
            (outer, ends),
        )
        for operator, dense in expected:
            assert sparse.issparse(operator.data) and operator.data.has_canonical_format
            assert operator.dims == dims and operator.data.dtype == complex
            np.testing.assert_allclose(operator.data.toarray(), dense, atol=1e-14)
