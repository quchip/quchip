"""The diagonal layout of the kernel: each rule against the dense computation, and the structure it keeps."""

from __future__ import annotations

import copy
import pickle
import tracemalloc
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse

from quchip import (
    RWA,
    Capacitive,
    ChargeDrive,
    Chip,
    Coupling,
    DuffingTransmon,
    Exact,
    ExcitationCutoff,
    PortNetwork,
    QuantumSequence,
    Resonator,
    Square,
)
from quchip.algebra import ArrayAlgebra, ArrayOperator, CanonicalOperator, diagonals
from quchip.algebra.diagonals import Diagonals
from quchip.control.field import CoherentInput
from quchip.algebra.dims import embed_array
from quchip.engine.bands import _decompose_product_canonical_bands
from quchip.utils.jax_utils import contains_tracer
from tools import write_refactor_references as references

KERNEL = ArrayAlgebra()
DIMS = [(2, 3), (3, 2), (3, 3, 4)]


def _random(size: int, seed: int) -> np.ndarray:
    """A complex matrix with an entry on every diagonal."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))


def _ends(size: int) -> np.ndarray:
    """A matrix whose entries sit at both ends of the two diagonals next to the main one."""
    matrix = np.zeros((size, size), dtype=complex)
    matrix[0, 1], matrix[size - 2, size - 1], matrix[1, 0], matrix[size - 1, size - 2] = 1.0, 2.0j, 3.0, -4.0j
    return matrix


def _rules(z: Any, dims: tuple[int, ...], algebra: Any) -> list[Any]:
    """Each rule on operators with the traced factor z: with the kernel, or with dense arrays for algebra None."""
    size, rest = prod(dims), prod(dims[1:])
    local = [_random(dim, seed) for seed, dim in enumerate(dims)]
    ends, last = _ends(size), len(dims) - 1
    if algebra is None:
        product = jnp.asarray(z * local[0])
        for matrix in local[1:]:
            product = jnp.kron(product, jnp.conj(z) * matrix)
        first = jnp.kron(z * local[0], np.eye(rest))
        second = jnp.asarray(embed_array((z * z) * np.kron(local[last], local[0]), (last, 0), dims, jnp))
        return [product, first, second, first @ product, product @ (z * ends), product.conj().T, (z * ends).conj().T,
                2.0 * product + z * first - second + ends * z / 3.0]
    product = algebra.tensor(z * algebra.from_array(local[0]),
                             *(jnp.conj(z) * algebra.from_array(matrix) for matrix in local[1:]))
    first = algebra.embed(z * algebra.from_array(local[0]), 0, dims)
    pair = algebra.tensor(algebra.from_array(local[last]), algebra.from_array(local[0]))
    second = algebra.embed_two_body((z * z) * pair, last, 0, dims)
    edge = algebra.from_array(ends, dims=[list(dims), list(dims)])
    results = [product, first, second, first @ product, product @ (z * edge), product.dag(), (z * edge).dag(),
               algebra.linear_combination([(2.0, product), (z, first), (-1, second)]) + edge * z / 3.0]
    assert all(isinstance(result.data, Diagonals) for result in results)
    return [result.to_array() for result in results]


@pytest.mark.unit
@pytest.mark.parametrize("dims", DIMS[:2], ids=str)
def test_each_rule_gives_the_dense_result_under_jit(dims: tuple[int, ...]) -> None:
    """Under jit, the tensor product, embeddings, products, daggers and sum equal the dense computation."""
    point = 0.7 - 0.4j
    layout = jax.jit(lambda z: _rules(z, dims, KERNEL))(point)
    for got, wanted in zip(layout, _rules(point, dims, None), strict=True):
        np.testing.assert_allclose(np.asarray(got), np.asarray(wanted), rtol=0, atol=1e-12 * np.max(np.abs(wanted)))


@pytest.mark.parametrize("dims", [
    pytest.param(DIMS[0], marks=pytest.mark.e2e),
    pytest.param(DIMS[1], marks=pytest.mark.validation),
    pytest.param(DIMS[2], marks=pytest.mark.e2e),
], ids=str)
def test_each_rule_gives_the_dense_derivatives(dims: tuple[int, ...]) -> None:
    """Under vmap, grad, jvp and vjp with real and imaginary directions, each rule equals the dense computation."""
    point, batch = 0.7 - 0.4j, jnp.asarray([0.3 + 0.1j, -1.1j, 0.0])
    cotangent = [jnp.asarray(_random(prod(dims), 10 + index)) for index in range(8)]

    def everything(algebra: Any) -> Any:
        def rules(z: Any) -> list[Any]:
            return _rules(z, dims, algebra)

        def scalar(parts: Any) -> Any:
            results = rules(parts[0] + 1j * parts[1])
            return sum(jnp.sum(jnp.real(results[index] * cotangent[index])) for index in (3, 7))

        def transforms(z: Any) -> Any:
            values, push = jax.linearize(rules, z)
            pull = jax.vjp(rules, z)[1]
            return (values, jax.vmap(rules)(batch), push(jnp.asarray(1.0 + 0j)), push(jnp.asarray(1j)),
                    pull(cotangent), pull([1j * matrix for matrix in cotangent]),
                    jax.grad(scalar)(jnp.stack([jnp.real(z), jnp.imag(z)])))

        return jax.jit(transforms)(point)

    layout, dense = everything(KERNEL), everything(None)
    for got, wanted in zip(jax.tree_util.tree_leaves(layout), jax.tree_util.tree_leaves(dense), strict=True):
        scale = max(float(np.max(np.abs(wanted))), 1.0)
        np.testing.assert_allclose(np.asarray(got), np.asarray(wanted), rtol=0, atol=1e-12 * scale)


@pytest.mark.unit
@pytest.mark.parametrize("order", [(0, 2), (2, 0)], ids=str)
def test_two_body_embedding_across_a_middle_subsystem_decodes_both_endpoints(order: tuple[int, int]) -> None:
    """On the endpoints of (2, 3, 2) the local offset +1 maps to +1 and +5, in both endpoint orders."""
    dims, matrix = (2, 3, 2), _random(4, 3)
    step = np.diag(np.ones(3), 1)
    seen: list[Any] = []

    def embedded(z: Any) -> Any:
        full = KERNEL.embed_two_body(z * KERNEL.from_array(matrix, dims=[[2, 2], [2, 2]]), *order, dims)
        seen.append(KERNEL.embed_two_body(z * KERNEL.from_array(step, dims=[[2, 2], [2, 2]]), *order, dims).data)
        return full.to_array()

    value = jax.jit(embedded)(1.0 + 0.5j)
    np.testing.assert_allclose(np.asarray(value), (1.0 + 0.5j) * embed_array(matrix, order, dims, np), atol=1e-14)
    # In the order (2, 0) the changes are (0, +1) and (+1, -1) on the subsystems 2 and 0, with strides 1 and 6.
    assert seen[0].offsets == ((1, 5) if order == (0, 2) else (-5, 6))
    assert int(seen[0].support.sum()) == 3 * 3


@pytest.mark.unit
def test_structure_is_concrete_and_a_zero_value_keeps_its_diagonal() -> None:
    """The offsets and the support follow from the operands, and a traced zero keeps every position."""
    lowering = KERNEL.destroy(3)
    seen: list[Diagonals] = []

    def build(z: Any) -> Any:
        operator = KERNEL.embed(z * lowering, 1, (2, 3)) + KERNEL.embed(z * lowering.dag() @ lowering, 1, (2, 3))
        seen.append(operator.data)
        canonical = KERNEL.to_canonical_operator(operator)
        assert canonical.layout == "dia" and canonical.support is operator.data.support
        return operator.to_array()

    zero, one = jax.jit(build)(0.0), jax.jit(build)(1.0)
    assert not np.asarray(zero).any() and np.asarray(one).any()
    for data in seen:
        assert data.offsets == (0, 1)
        # The main diagonal holds n = 1, 2 of each block, and the next one the two lowering entries of each block.
        np.testing.assert_array_equal(data.support, [[False, True, True, False, True, True],
                                                     [False, True, True, False, True, True]])


def _sparse_layout(size: int, seed: int, *, full: bool = False) -> tuple[tuple[int, ...], np.ndarray]:
    """Three offsets and a support that keeps both ends of each diagonal and has a hole in each of three or more
    positions, or every position for full."""
    rng = np.random.default_rng(seed)
    offsets = tuple(sorted(rng.choice(np.arange(1 - size, size), size=min(3, 2 * size - 1), replace=False).tolist()))
    valid = diagonals.inside(offsets, size)
    support = valid & (rng.random(valid.shape) < 0.6)
    for row, offset in enumerate(offsets):
        support[row, [max(offset, 0), size - 1 + min(offset, 0)]] = True
        if size - abs(offset) > 2:
            support[row, max(offset, 0) + 1] = False
    return offsets, valid if full else support


def _entries_of(offsets: tuple[int, ...], support: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The diagonal, the row and the column of each entry of a support."""
    diagonal, columns = np.nonzero(support)
    return diagonal, columns - np.asarray(offsets)[diagonal], columns


RULES = {
    "kron": ((3, 2), lambda a, b: diagonals.kron(a, b), lambda a, b: jnp.kron(a, b)),
    "matmul": ((6, 6), diagonals.matmul, lambda a, b: a @ b),
    "combination": ((6, 6), lambda a, b: diagonals.combination([(0.5 - 2.0j, a), (1, b)]),
                    lambda a, b: (0.5 - 2.0j) * a + b),
    "dagger": ((6, 6), lambda a, b: diagonals.matmul(diagonals.dagger(a), b), lambda a, b: a.conj().T @ b),
    "scaled": ((6, 6), lambda a, b: diagonals.combination([(1, diagonals.scaled(a, 3.0j)),
                                                           (1, diagonals.scaled(b, 2.0, divide=True))]),
               lambda a, b: 3.0j * a + b / 2.0),
    "embedded": ((4, 3), lambda a, b: diagonals.matmul(diagonals.embedded(a, (2, 0), (2, 3, 2)),
                                                       diagonals.embedded(b, (1,), (2, 3, 2))),
                 lambda a, b: embed_array(a, (2, 0), (2, 3, 2), jnp) @ embed_array(b, (1,), (2, 3, 2), jnp)),
}


@pytest.mark.e2e
@pytest.mark.parametrize("name", list(RULES))
def test_each_rule_follows_every_entry_alone_and_no_stored_position_that_is_no_entry(name: str) -> None:
    """Each rule, its action on a ket and its trace follow the dense rule in every entry, and no other stored value."""
    sizes, rule, dense_rule = RULES[name]
    layouts = [_sparse_layout(size, 20 + index) for index, size in enumerate(sizes)]
    entries = [_entries_of(*layout) for layout in layouts]
    # The first operand has a stored position inside the matrix that is no entry.
    assert (~layouts[0][1] & diagonals.inside(layouts[0][0], sizes[0])).any()
    rng = np.random.default_rng(5)
    # The real and the imaginary part of every stored value, also outside the support and outside the matrix.
    point = [jnp.asarray(rng.normal(size=(2, *support.shape))) for _, support in layouts]
    ket = jnp.asarray(_random(12 if name == "embedded" else 6, 9)[:, :2])

    def with_layout(parts: Any) -> Any:
        result = rule(*(Diagonals(offsets, part[0] + 1j * part[1], support)
                        for (offsets, support), part in zip(layouts, parts)))
        return diagonals.to_dense(result), diagonals.apply(result, ket), diagonals.trace(result)

    def with_dense(parts: Any) -> Any:
        result = dense_rule(*(
            jnp.zeros((size, size), dtype=complex).at[rows, columns].set((part[0] + 1j * part[1])[diagonal, columns])
            for size, (diagonal, rows, columns), part in zip(sizes, entries, parts)))
        return result, result @ ket, jnp.trace(result)

    values, slopes, dense_values, dense_slopes = jax.jit(lambda parts: (
        with_layout(parts), jax.jacfwd(with_layout)(parts), with_dense(parts), jax.jacfwd(with_dense)(parts)))(point)
    for one, other in zip(values, dense_values, strict=True):
        np.testing.assert_allclose(np.asarray(one), np.asarray(other), rtol=0, atol=1e-12)
    for output, dense_output in zip(slopes, dense_slopes, strict=True):
        for (offsets, support), size, slope, dense_slope in zip(layouts, sizes, output, dense_output, strict=True):
            padding = ~diagonals.inside(offsets, size)
            assert padding.any()
            np.testing.assert_allclose(np.asarray(slope)[..., support], np.asarray(dense_slope)[..., support],
                                       rtol=0, atol=1e-12)
            assert not np.asarray(slope)[..., ~support].any()
    # A NaN at each stored position that is no entry changes no value and no derivative, forward or reverse.
    marked = [part + np.where(support, 0.0, np.nan) for part, (_, support) in zip(point, layouts)]
    weights = [jnp.asarray(_random(ket.shape[0], 30)), jnp.asarray(_random(ket.shape[0], 31)[:, :2]), 0.3 - 0.8j]

    def total(function: Any) -> Any:
        return lambda parts: sum(jnp.sum(jnp.real(output * weight))
                                 for output, weight in zip(function(parts), weights, strict=True))

    nan_values, nan_slopes, reverse, dense_reverse = jax.jit(lambda parts: (
        with_layout(parts), jax.jacfwd(with_layout)(parts), jax.grad(total(with_layout))(parts),
        jax.grad(total(with_dense))(parts)))(marked)
    for one, other in zip(jax.tree_util.tree_leaves((nan_values, nan_slopes)),
                          jax.tree_util.tree_leaves((values, slopes)), strict=True):
        np.testing.assert_array_equal(np.asarray(one), np.asarray(other))
    for (_, support), slope, dense_slope in zip(layouts, reverse, dense_reverse, strict=True):
        np.testing.assert_allclose(np.asarray(slope)[..., support], np.asarray(dense_slope)[..., support],
                                   rtol=0, atol=1e-12)
        assert np.abs(np.asarray(dense_slope)[..., support]).max() > 1e-3
        assert not np.asarray(slope)[..., ~support].any()


@pytest.mark.unit
@pytest.mark.parametrize("name", list(RULES))
def test_result_of_each_rule_stores_zero_wherever_a_position_is_no_entry(name: str) -> None:
    """From operands that store 1 + 2j at every position, each rule stores zero outside its entries."""
    sizes, rule, _ = RULES[name]
    operands = [Diagonals(offsets, np.full(support.shape, 1.0 + 2.0j), support)
                for offsets, support in (_sparse_layout(size, 20 + index) for index, size in enumerate(sizes))]
    results = [rule(*operands), diagonals.dagger(operands[0]), diagonals.scaled(operands[0], 2.0),
               diagonals.embedded(operands[1], (1,), (2, sizes[1])), diagonals.combination([(1, operands[0])])]
    for result in results:
        assert not result.support[~diagonals.inside(result.offsets, result.shape[0])].any()
        assert np.asarray(result.values)[result.support].all()
        assert not np.asarray(result.values)[~result.support].any()
        np.testing.assert_array_equal(np.asarray(diagonals.entry_values(result)), np.asarray(result.values))


@pytest.mark.e2e
def test_support_of_a_product_is_computed_when_both_operands_hold_every_position() -> None:
    """kron(1, a) has no entry at |01><10| and a a† none at |1><1|, so a traced 1 (x) a gives the one band (0, 1)."""
    lowering = Diagonals((1,), jnp.asarray([[0.0, 1.0]], dtype=complex))
    identity = Diagonals((0,), jnp.ones((1, 2), dtype=complex))
    assert lowering.support is None and identity.support is None
    product = diagonals.kron(identity, lowering)
    np.testing.assert_array_equal(product.support, [[False, True, False, True]])
    np.testing.assert_array_equal(diagonals.matmul(lowering, diagonals.dagger(lowering)).support, [[True, False]])
    seen: list[dict] = []

    def bands(z: Any) -> Any:
        operator = ArrayOperator(diagonals.kron(identity, diagonals.scaled(lowering, z)), (2, 2))
        seen.append(_decompose_product_canonical_bands(KERNEL.to_canonical_operator(operator), (2, 2)))
        return jnp.real(jnp.sum(operator.to_array()))

    jax.make_jaxpr(bands)(2.0)
    assert [set(found) for found in seen] == [{(0, 1)}]


@pytest.mark.e2e
@pytest.mark.parametrize("name", list(RULES))
def test_support_of_each_rule_is_the_entries_of_the_dense_rule(name: str) -> None:
    """With positive values, the support of each rule marks the nonzero entries of the dense rule, and no other."""
    sizes, rule, dense_rule = RULES[name]
    if name in ("combination", "scaled"):
        rule, dense_rule = (lambda a, b: diagonals.combination([(2.0, a), (1, b)])), (lambda a, b: 2.0 * a + b)
    for full in (False, True):
        layouts = [_sparse_layout(size, 20 + index, full=full) for index, size in enumerate(sizes)]
        operands = [Diagonals(offsets, np.where(support, 1.0 + 0j, 0.0), None if full else support)
                    for offsets, support in layouts]
        result = rule(*operands)
        wanted = np.asarray(dense_rule(*(np.asarray(diagonals.to_dense(operand)) for operand in operands))) != 0
        # None stands for every position inside the matrix, which a sum of such operands keeps.
        support = diagonals.inside(result.offsets, wanted.shape[0]) if result.support is None else result.support
        for layout in (result, *operands):
            assert layout.support is None or not _can_be_written(layout.support)
        _, rows, columns = _entries_of(result.offsets, support)
        found = np.zeros(wanted.shape, dtype=bool)
        found[rows, columns] = True
        np.testing.assert_array_equal(found, wanted)
        assert found.sum() == support.sum()


def _can_be_written(array: np.ndarray) -> bool:
    """Return if *array*, or an array that it is a view of, takes a write."""
    while isinstance(array, np.ndarray):
        if array.flags.writeable:
            return True
        array = array.base
    return array is not None


@pytest.mark.unit
def test_no_support_of_a_layout_is_a_view_of_an_array_that_can_be_written() -> None:
    """The identity of D = 1 on no subsystem of (1,) keeps support None, and no rule or constructor keeps a view."""
    one = Diagonals((0,), np.ones((1, 1), dtype=complex))
    assert diagonals.embedded(one, (), (1,)).support is None
    assert diagonals.embedded(one, (), (2, 3)).support is None
    mask = np.array([[True, False, True, True], [True, True, False, True]])
    hole = Diagonals((0, 1), np.ones((2, 4), dtype=complex), mask[:, :])
    zero = Diagonals((0,), np.ones((1, 1), dtype=complex), np.array([[False]]))
    layouts = [
        hole, diagonals.embedded(zero, (), (2, 3)), diagonals.scaled(hole, 2.0), diagonals.dagger(hole),
        diagonals.combination([(1, hole), (2.0, diagonals.dagger(hole))]), diagonals.kron(hole, hole),
        diagonals.matmul(hole, hole), diagonals.embedded(hole, (1,), (2, 4, 2)),
        diagonals.from_entries([0, 1], [1, 0], np.ones(2), 3),
        diagonals.from_diagonals((0, 1), np.ones((2, 4)), mask.T[:2, :2].repeat(2, axis=1).view(), 4),
        copy.deepcopy(hole), pickle.loads(pickle.dumps(hole)), jax.tree_util.tree_map(lambda values: values, hole),
    ]
    for layout in layouts:
        assert layout.support is not None and not _can_be_written(layout.support)
    mask[...] = True
    assert complex(diagonals.trace(hole)) == 3.0
    assert not np.asarray(diagonals.to_dense(layouts[1])).any()


@pytest.mark.unit
def test_import_of_a_canonical_operator_keeps_no_entry_outside_the_matrix() -> None:
    """A traced dia operator that marks or fills a position outside the matrix gives the dense matrix of its form."""
    seen: list[Diagonals] = []

    def dense(values: Any, marked: bool) -> Any:
        canonical = CanonicalOperator.from_dia(
            values, np.asarray([1]), shape=(2, 2), dims=(2,), subsystem_labels=("0",),
            support=np.array([[True, True]]) if marked else None)
        operator = KERNEL.from_canonical_operator(canonical)
        seen.append(operator.data)
        return jnp.stack([operator.to_array(), canonical.to_dense()])

    for marked in (True, False):
        kernel, canonical = jax.jit(lambda values: dense(values, marked))(jnp.asarray([[7.0, 1.0]], dtype=complex))
        np.testing.assert_array_equal(np.asarray(kernel), [[0.0, 1.0], [0.0, 0.0]])
        np.testing.assert_array_equal(np.asarray(kernel), np.asarray(canonical))
    np.testing.assert_array_equal(seen[0].support, [[False, True]])
    assert seen[1].support is None
    slope = jax.grad(lambda values: jnp.real(jnp.sum(KERNEL.to_canonical_operator(KERNEL.from_canonical_operator(
        CanonicalOperator.from_dia(values, np.asarray([1]), shape=(2, 2), dims=(2,), subsystem_labels=("0",),
                                   support=np.array([[True, True]])))).values)))(jnp.asarray([[7.0, 1.0]]))
    np.testing.assert_array_equal(np.asarray(slope), [[0.0, 1.0]])


@pytest.mark.e2e
def test_embedding_on_no_subsystem_is_the_scalar_times_the_identity() -> None:
    """A traced 1 x 1 operator on no subsystem of (2,) is z times the identity, with the derivative 1 on each entry."""
    def embedded(z: Any) -> Any:
        return diagonals.to_dense(diagonals.embedded(Diagonals((0,), jnp.reshape(z + 0j, (1, 1))), (), (2,)))

    np.testing.assert_array_equal(np.asarray(jax.jit(embedded)(3.0)), 3.0 * np.eye(2))
    np.testing.assert_array_equal(np.asarray(jax.jacfwd(lambda z: jnp.real(embedded(z)))(3.0)), np.eye(2))
    empty = diagonals.embedded(Diagonals((0,), jnp.ones((1, 1), dtype=complex), np.array([[False]])), (), (2, 2))
    assert empty.shape == (4, 4) and not empty.support.any() and not np.asarray(empty.values).any()


@pytest.mark.e2e
def test_operator_of_numbers_in_a_sparse_layout_acts_on_a_traced_ket_and_bra() -> None:
    """A CSR lowering operator maps the traced ket (0, z) to (z, 0), and the traced bra (z, 0) to (0, z)."""
    lowering = ArrayOperator(scipy.sparse.csr_array(np.array([[0, 1], [0, 0]], dtype=complex)))

    def acted(z: Any) -> Any:
        ket = KERNEL.from_array(jnp.stack([0j * z, z + 0j]).reshape(2, 1))
        bra = KERNEL.from_array(jnp.stack([z + 0j, 0j * z]).reshape(1, 2))
        return jnp.concatenate([(lowering @ ket).to_array().reshape(-1), (bra @ lowering).to_array().reshape(-1)])

    np.testing.assert_array_equal(np.asarray(jax.jit(acted)(2.0)), [2.0, 0.0, 0.0, 2.0])
    np.testing.assert_array_equal(np.asarray(jax.jacfwd(acted, holomorphic=True)(2.0 + 0j)), [1.0, 0.0, 0.0, 1.0])


@pytest.mark.unit
def test_layout_with_numpy_values_takes_the_dagger_the_embedding_and_the_action() -> None:
    """The dagger, the embedding and the action on a ket of a layout from NumPy entries equal the dense ones."""
    matrix = _ends(4) + np.diag([1.0, 0.0, 2.0j, 0.0])
    rows, columns = np.nonzero(matrix)
    layout = diagonals.from_entries(rows, columns, matrix[rows, columns], 4)
    assert isinstance(layout.values, np.ndarray)
    ket = _random(4, 1)[:, :2]
    np.testing.assert_allclose(np.asarray(diagonals.to_dense(layout)), matrix, atol=0)
    np.testing.assert_allclose(np.asarray(diagonals.to_dense(diagonals.dagger(layout))), matrix.conj().T, atol=0)
    np.testing.assert_allclose(np.asarray(diagonals.apply(layout, ket)), matrix @ ket, atol=1e-15)
    np.testing.assert_allclose(np.asarray(diagonals.apply(layout, jnp.asarray(ket))), matrix @ ket, atol=1e-15)
    embedded = diagonals.embedded(layout, (2, 0), (2, 3, 2))
    np.testing.assert_allclose(np.asarray(diagonals.to_dense(embedded)), embed_array(matrix, (2, 0), (2, 3, 2), np),
                               atol=0)


@pytest.mark.unit
def test_layout_holds_its_own_read_only_support() -> None:
    """A mask that the caller changes after a compilation changes neither the layout nor the compiled result."""
    mask = np.array([[True, False]])
    values = jnp.asarray([[0.0, 2.0]], dtype=complex)
    compiled = jax.jit(lambda layout: diagonals.embedded(layout, (0,), (2,)).values)
    first = Diagonals([0], values, mask)
    assert first.offsets == (0,) and not first.support.flags.writeable and first.support is not mask
    np.testing.assert_array_equal(np.asarray(compiled(first)), [[0.0, 0.0]])
    mask[...] = [[False, True]]
    np.testing.assert_array_equal(first.support, [[True, False]])
    np.testing.assert_array_equal(np.asarray(compiled(first)), [[0.0, 0.0]])
    np.testing.assert_array_equal(np.asarray(compiled(Diagonals((0,), values, mask))), [[0.0, 2.0]])
    with pytest.raises(ValueError, match="read-only"):
        first.support[0, 0] = False


@pytest.mark.unit
def test_layout_copies_a_read_only_support_that_has_a_writable_view() -> None:
    """A read-only mask [False] set to [True] through an older view leaves the layout, and A @ A, at zero."""
    mask = np.array([[False]])
    view = mask.view()
    mask.flags.writeable = False
    layout = Diagonals((0,), jnp.asarray([[2.0]], dtype=complex), mask)
    square = jax.jit(lambda matrix: diagonals.to_dense(diagonals.matmul(matrix, matrix)))
    assert complex(square(layout)[0, 0]) == 0
    view[...] = True
    assert mask.all() and not layout.support.any()
    eager = diagonals.to_dense(diagonals.matmul(layout, layout))
    assert complex(eager[0, 0]) == complex(square(layout)[0, 0]) == 0
    marked = Diagonals((0,), layout.values, mask)
    assert complex(diagonals.to_dense(diagonals.matmul(marked, marked))[0, 0]) == complex(square(marked)[0, 0]) == 4


@pytest.mark.unit
def test_stored_value_outside_the_support_gives_no_entry_and_no_derivative() -> None:
    """For D = 1 and the support [False], the dense matrix, trace, action and export are 0 for every stored value."""
    def outputs(value: Any) -> Any:
        layout = Diagonals((0,), jnp.reshape(value + 0j, (1, 1)), np.array([[False]]))
        exported = KERNEL.to_canonical_operator(ArrayOperator(layout))
        total = diagonals.combination([(1, layout), (2.0, Diagonals((0,), np.ones((1, 1), dtype=complex)))])
        product = diagonals.kron(layout, Diagonals((0,), np.ones((1, 1), dtype=complex)))
        return jnp.real(jnp.stack([
            diagonals.to_dense(layout)[0, 0], diagonals.trace(layout), diagonals.apply(layout, jnp.ones((1, 1)))[0, 0],
            exported.values[0, 0], exported.to_dense()[0, 0], diagonals.to_dense(total)[0, 0] - 2.0,
            diagonals.to_dense(product)[0, 0]]))

    for value in (0.0, 3.0):
        np.testing.assert_array_equal(np.asarray(outputs(value)), np.zeros(7))
        np.testing.assert_array_equal(np.asarray(jax.jacfwd(outputs)(value)), np.zeros(7))


@pytest.mark.unit
def test_layout_is_fixed_after_it_is_built() -> None:
    """No attribute of a layout takes an assignment, so the zero operator at D = 1 keeps the trace 0, also as a copy."""
    layout = diagonals.scaled(Diagonals((0,), np.ones((1, 1), dtype=complex), np.array([[False]])), 1)
    built = Diagonals((0,), np.ones((1, 1), dtype=complex), np.array([[False]]))
    for fixed in (layout, built, copy.deepcopy(layout), pickle.loads(pickle.dumps(layout)),
                  jax.tree_util.tree_map(lambda values: values, layout)):
        for name, value in (("values", np.ones((1, 1))), ("offsets", (1,)), ("support", None), ("_zeroed", False)):
            with pytest.raises(AttributeError, match="fixed"):
                setattr(fixed, name, value)
        with pytest.raises(AttributeError, match="fixed"):
            del fixed.values
        assert fixed.support is not None and not fixed.support.flags.writeable
        assert complex(diagonals.trace(fixed)) == 0.0


@pytest.mark.unit
def test_pickle_with_out_of_band_buffers_restores_values_that_the_buffers_cannot_write() -> None:
    """The zero operator at D = 1, restored from bytearray buffers of protocol 5: 9 in the buffer leaves the trace 0."""
    layout = diagonals.scaled(Diagonals((0,), np.ones((1, 1), dtype=complex), np.array([[False]])), 1)
    buffers: list[pickle.PickleBuffer] = []
    data = pickle.dumps(layout, protocol=5, buffer_callback=buffers.append)
    writable = [bytearray(buffer) for buffer in buffers]
    restored = pickle.loads(data, buffers=writable)
    assert complex(diagonals.trace(restored)) == 0.0
    values = [np.frombuffer(memory, dtype=complex) for memory in writable if len(memory) == 16]
    assert len(values) == 1
    values[0][:] = 9.0
    assert complex(diagonals.trace(restored)) == 0.0 and not restored.values.flags.writeable


@pytest.mark.unit
def test_pickled_pytree_structure_restores_a_support_that_no_other_array_can_write() -> None:
    """The structure and the false mask at D = 1 in one pickle: a view of the loaded mask set to True leaves trace 0."""
    layout = Diagonals((0,), np.ones((1, 1), dtype=complex), np.array([[False]]))
    structure, mask = pickle.loads(pickle.dumps((jax.tree.structure(layout), layout.support), protocol=4))
    view = mask.view()
    restored = jax.tree.unflatten(structure, [np.full((1, 1), 3.0 + 0j)])
    view[:] = True
    assert not restored.support.any() and complex(diagonals.trace(restored)) == 0.0
    assert jax.tree.structure(restored) == jax.tree.structure(layout)


@pytest.mark.unit
def test_constructor_and_pytree_functions_borrow_the_values_of_the_caller() -> None:
    """A read-only broadcast of [1.] at D = 1: base[0] = 9 moves the trace of both layouts from 1 to 9."""
    base = np.array([1.0])
    values = np.broadcast_to(base, (1, 1))
    built = Diagonals((0,), values)
    unflattened = jax.tree.unflatten(jax.tree.structure(built), [values])
    assert [complex(diagonals.trace(layout)) for layout in (built, unflattened)] == [1.0, 1.0]
    base[0] = 9.0
    assert [complex(diagonals.trace(layout)) for layout in (built, unflattened)] == [9.0, 9.0]


@pytest.mark.unit
def test_result_of_a_rule_with_numpy_values_is_read_only() -> None:
    """diag(1, 0) from the one entry (0, 0) rejects a write at the stored position (1, 1), and its trace stays 1."""
    layout = diagonals.from_entries([0], [0], np.array([1.0 + 0j]), 2)
    assert isinstance(layout.values, np.ndarray)
    for result in (layout, diagonals.scaled(layout, 1.0), diagonals.dagger(layout),
                   diagonals.embedded(layout, (0,), (2,))):
        assert isinstance(result.values, np.ndarray)
        with pytest.raises(ValueError, match="read-only"):
            result.values[0, 1] = 7.0
        assert complex(diagonals.trace(result)) == 1.0


@pytest.mark.unit
def test_product_with_a_stored_nan_that_is_no_entry_has_the_derivative_zero() -> None:
    """For D = 1, A with a NaN under the support [False] and B = [x]: A @ B and its derivatives are 0 at x = 1."""
    def product(x: Any) -> Any:
        hidden = Diagonals((0,), jnp.asarray([[np.nan]], dtype=complex), np.array([[False]]))
        other = Diagonals((0,), jnp.reshape(x + 0j, (1, 1)))
        return jnp.real(diagonals.to_dense(diagonals.matmul(hidden, other))[0, 0])

    assert [float(product(1.0)), float(jax.grad(product)(1.0)), float(jax.jacfwd(product)(1.0))] == [0.0, 0.0, 0.0]


@pytest.mark.unit
def test_gradient_of_the_dense_matrix_reads_no_position_outside_the_matrix() -> None:
    """For a = |0><1| on offset +1, the entry (0, 0) of the dense matrix is zero for every stored value."""
    def corner(values: Any) -> Any:
        return jnp.real(diagonals.to_dense(Diagonals((1,), values))[0, 0])

    np.testing.assert_array_equal(np.asarray(jax.grad(corner)(jnp.asarray([[0.0, 1.0]]))), [[0.0, 0.0]])
    np.testing.assert_array_equal(np.asarray(diagonals.to_dense(Diagonals((1,), jnp.asarray([[7.0, 1.0]])))),
                                  [[0.0, 1.0], [0.0, 0.0]])


@pytest.mark.unit
def test_dagger_and_product_of_a_traced_operator_between_two_spaces_swap_and_join_the_dims() -> None:
    """For a traced A with row dims (2, 2) and column dims (4,), A† has them swapped and A A† has (2, 2) twice."""
    seen: list[tuple] = []

    def build(z: Any) -> Any:
        operator = ArrayOperator(Diagonals((0,), (z + 0j) * jnp.ones((1, 4), dtype=complex)), (2, 2), (4,))
        dagger = operator.dag()
        product = operator @ dagger
        seen.append((dagger.dims, dagger.column_dims, product.dims, product.column_dims, type(product.data)))
        return product.to_array()

    value = jax.jit(build)(2.0)
    numbers = ArrayOperator(2.0 * np.eye(4, dtype=complex), (2, 2), (4,))
    wanted = (numbers.dag().dims, numbers.dag().column_dims, (numbers @ numbers.dag()).dims,
              (numbers @ numbers.dag()).column_dims)
    assert seen == [(*wanted, Diagonals)] and wanted == ((4,), (2, 2), (2, 2), (2, 2))
    np.testing.assert_array_equal(np.asarray(value), 4.0 * np.eye(4))


@pytest.mark.e2e
def test_traced_exchange_operator_has_the_bands_of_the_eager_route() -> None:
    """|01><10| with a traced factor gives the one band (1, -1), as its numbers do, eagerly and under jit."""
    matrix = np.zeros((4, 4), dtype=complex)
    matrix[1, 2] = 1.0
    operator = KERNEL.from_array(matrix, dims=[[2, 2], [2, 2]])
    eager = _decompose_product_canonical_bands(KERNEL.to_canonical_operator(operator), (2, 2))
    assert set(eager) == {(1, -1)}
    seen: list[dict] = []

    def bands(z: Any) -> Any:
        found = _decompose_product_canonical_bands(KERNEL.to_canonical_operator(z * operator), (2, 2))
        seen.append(found)
        return jnp.real(jnp.sum(found[(1, -1)].to_dense()))

    jax.make_jaxpr(bands)(2.0)
    assert float(jax.grad(bands)(2.0)) == 1.0
    assert [set(found) for found in seen] == [{(1, -1)}, {(1, -1)}]


def _positions(operator: Any) -> set[tuple[int, int]]:
    """The entries of a canonical operator, from its values for numbers and from its structure for traced values."""
    if not isinstance(operator.values, jax.core.Tracer):
        rows, columns = np.nonzero(np.asarray(operator.to_dense()))
    elif operator.layout == "csr":
        columns = np.asarray(operator.indices)
        rows = np.repeat(np.arange(operator.shape[0]), np.diff(np.asarray(operator.indptr)))
    else:
        assert operator.layout == "dia"
        support = operator.support
        if support is None:
            support = diagonals.inside(operator.offsets, operator.shape[0])
        index, columns = np.nonzero(support)
        rows = columns - np.asarray(operator.offsets)[index]
    return set(zip(rows.tolist(), columns.tolist()))


REFERENCE_CHIPS = {
    "transmon_resonator": references.transmon_resonator,
    "two_transmons": references.two_transmons,
    "charge_transmon": references.charge_transmon,
    "ported_resonator": references.ported_resonator,
    "bus_pair": references.bus_pair,
}


def _charges(operator: Any) -> set[tuple[int, ...]]:
    """The level changes, column minus row on each subsystem, of the entries of a canonical operator."""
    rows, columns = (np.asarray(part, dtype=int) for part in zip(*sorted(_positions(operator))))
    changes = np.stack(np.unravel_index(columns, operator.dims)) - np.stack(np.unravel_index(rows, operator.dims))
    return {tuple(int(change) for change in column) for column in changes.T}


def _terms(resolved: Any, xp: Any) -> dict[str, list[Any]]:
    """Each term of a resolved model: its complex operator, its carrier, its signal at 0.05 ns, and the frame."""
    signals = [term.time_dependence.signal for term in resolved.dynamic_terms]
    return {
        "static": [xp.asarray(term.coefficient) * xp.asarray(term.operator.to_dense())
                   for term in resolved.static_terms],
        "dynamic": [xp.asarray(term.operator.to_dense()) for term in resolved.dynamic_terms],
        "carrier": [xp.asarray(signal.sign * signal.freq, dtype=float) for signal in signals],
        # 0.05 ns separates two carriers that differ by 10 GHz, which 0, 3.7 and 9 ns do not.
        "signal": [xp.asarray(signal.evaluate(0.05, xp=xp), dtype=complex) for signal in signals],
        "frame": [xp.asarray(value, dtype=float) for value in resolved.resolved_frame.frequencies.values()],
    }


@pytest.mark.parametrize("name", [
    pytest.param("two_transmons", marks=pytest.mark.validation),
    pytest.param("ported_resonator", marks=pytest.mark.e2e),
    pytest.param("transmon_resonator", marks=pytest.mark.validation),
    pytest.param("charge_transmon", marks=pytest.mark.validation),
    pytest.param("bus_pair", marks=pytest.mark.validation),
])
def test_traced_model_of_a_reference_chip_has_the_terms_of_its_numbers(name: str) -> None:
    """Eagerly and under jit, each rotating-frame traced term has the operator, charge and carrier of its numbers."""
    chip = REFERENCE_CHIPS[name]()
    paths = [path for path, value in chip.parameters.items() if value is not None]
    point = jnp.asarray([chip.parameters[path] for path in paths], dtype=float)
    reference = chip.resolve(frame="rotating")
    wanted = _terms(reference, np)
    seen: list[Any] = []

    def traced(values: Any) -> Any:
        seen.append(chip.with_params(dict(zip(paths, list(values)))).resolve(frame="rotating"))
        return _terms(seen[-1], jnp)

    eager, _ = jax.jvp(traced, (point,), (jnp.ones_like(point),))
    compiled = jax.jit(traced)(point)
    for resolved in seen:
        assert list(resolved.resolved_frame.frequencies) == list(reference.resolved_frame.frequencies)
        assert len(resolved.dynamic_terms) == len(reference.dynamic_terms)
        for got, term in zip(resolved.dynamic_terms, reference.dynamic_terms, strict=True):
            assert got.operator.layout in ("dia", "csr") or name in ("charge_transmon", "ported_resonator")
            assert _positions(got.operator) == _positions(term.operator)
            assert _charges(got.operator) == _charges(term.operator)
            assert type(got.time_dependence.signal) is type(term.time_dependence.signal)
    for got in (eager, compiled):
        assert {key: len(parts) for key, parts in got.items()} == {key: len(parts) for key, parts in wanted.items()}
        for key, parts in wanted.items():
            for one, other in zip(got[key], parts, strict=True):
                scale = max(float(np.max(np.abs(other), initial=0.0)), 1e-300)
                np.testing.assert_allclose(np.asarray(one), other, rtol=0, atol=1e-12 * scale, err_msg=key)


def _lab_generator(resolved: Any, time: float, xp: Any, labels: tuple[str, ...] = ("a", "b")) -> Any:
    """The generator of a model of two-level devices at one time, transformed back to the lab frame."""
    frame = [xp.asarray(resolved.resolved_frame.frequencies[label]) for label in labels]
    levels = np.stack(np.unravel_index(np.arange(2 ** len(labels)), (2,) * len(labels)))
    # A device at level n has the phase 2 pi f n t in its frame, in rad for f in GHz and t in ns.
    phase = 2 * np.pi * time * sum(frequency * level for frequency, level in zip(frame, levels))
    generator = sum(xp.asarray(term.coefficient) * xp.asarray(term.operator.to_dense())
                    for term in resolved.static_terms)
    for term in resolved.dynamic_terms:
        generator = generator + (xp.asarray(term.time_dependence.signal.evaluate(time, xp=xp))
                                 * xp.asarray(term.operator.to_dense()))
    return xp.exp(-1j * phase)[:, None] * generator * xp.exp(1j * phase)[None, :] + xp.diag(phase / time)


@pytest.mark.e2e
def test_traced_coupling_with_a_known_structure_plans_the_frame_of_its_numbers() -> None:
    """Under jit, z * from_array(M) plans the frames (5, 6) of its numbers, and from_array(z * M) keeps (5, 5)."""
    matrix = np.kron(np.eye(2), np.array([[0, 1], [1, 0]], dtype=complex))
    wanted = 2 * np.pi * (np.diag([0.0, 6.0, 5.0, 11.0]) + 0.03 * matrix)

    def resolved(z: Any, traced_matrix: bool) -> Any:
        a = Resonator(freq=5.0, levels=2, label="a")
        b = Resonator(freq=6.0, levels=2, label="b")
        a.reference_freq, b.reference_freq = 5.0, 6.0

        def interaction(first: Any, second: Any, algebra: Any) -> Any:
            if traced_matrix:
                return algebra.from_array(z * jnp.asarray(matrix), dims=[[2, 2], [2, 2]])
            return z * algebra.from_array(matrix, dims=[[2, 2], [2, 2]])

        chip = Chip([a, b], [Coupling(a, b, g=1.0, interaction=interaction, label="ab")], approximation=Exact())
        return chip.resolve(frame="auto")

    for traced_matrix, frames, count in ((False, (5.0, 6.0), 2), (True, (5.0, 5.0), 6)):
        numbers = resolved(0.03, traced_matrix)
        # 0.05 ns separates the carriers. At 0, 3.7 and 9 ns a carrier f equals f + 10 GHz.
        np.testing.assert_allclose(_lab_generator(numbers, 0.05, np), wanted, rtol=0, atol=1e-12)
        seen: list[Any] = []

        def lab(z: Any) -> Any:
            seen.append(resolved(z, traced_matrix))
            return _lab_generator(seen[-1], 0.05, jnp)

        np.testing.assert_allclose(np.asarray(jax.jit(lab)(0.03)), wanted, rtol=0, atol=1e-12)
        got = seen[0].resolved_frame.frequencies
        assert [float(got[label]) for label in ("a", "b")] == list(frames)
        assert len(seen[0].dynamic_terms) == count
        assert [float(numbers.resolved_frame.frequencies[label]) for label in ("a", "b")] == [5.0, 6.0]
        assert len(numbers.dynamic_terms) == 2


@pytest.mark.e2e
def test_traced_tone_amplitudes_plan_the_frame_of_the_first_tone() -> None:
    """Tones at 5.2 and 5.0 GHz with amplitudes 0.01 and 0.05 plan 5.0 GHz with numbers and 5.2 GHz when traced."""
    def resolved(first: Any, second: Any) -> Any:
        resonator = Resonator(freq=5.1, levels=2, label="r")
        chip = Chip([resonator])
        drive = ChargeDrive(resonator, label="d")
        chip.wire(drive)
        sequence = QuantumSequence(chip)
        sequence.schedule(drive, envelope=Square(duration=40.0, amplitude=first), freq=5.2)
        sequence.schedule(drive, envelope=Square(duration=40.0, amplitude=second), freq=5.0)
        return sequence.resolve(frame="auto")

    numbers = resolved(0.01, 0.05)
    seen: list[Any] = []

    def lab(amplitudes: Any) -> Any:
        seen.append(resolved(amplitudes[0], amplitudes[1]))
        # One time in each tone.
        return (jnp.asarray(seen[-1].resolved_frame.frequencies["r"], dtype=float),
                jnp.stack([_lab_generator(seen[-1], time, jnp, ("r",)) for time in (7.3, 47.3)]))

    frame, generators = jax.jit(lab)(jnp.asarray([0.01, 0.05]))
    # A traced amplitude gives its tone an unknown weight, and the first tone defined sets the frame.
    assert float(numbers.resolved_frame.frequencies["r"]) == 5.0 and float(frame) == 5.2
    assert len(seen[0].dynamic_terms) == len(numbers.dynamic_terms) == 4
    for time, generator in zip((7.3, 47.3), np.asarray(generators), strict=True):
        wanted = _lab_generator(numbers, time, np, ("r",))
        assert abs(wanted[0, 1]) > 1e-3
        np.testing.assert_allclose(generator, wanted, rtol=0, atol=1e-12)


@pytest.mark.e2e
@pytest.mark.parametrize("position", [(1, 2), (0, 3)])
def test_band_below_the_pruning_bound_differs_between_numbers_and_a_traced_call(position: tuple[int, int]) -> None:
    """A band of 5e-13 GHz beside a unit term: RWA gives 0 against the band it keeps, Exact -2 pi g against 2 pi g."""
    exchange = 5e-13
    matrix = np.zeros((4, 4), dtype=complex)
    matrix[3, 3], matrix[position], matrix[position[::-1]] = 1.0, exchange, exchange
    # RWA keeps the exchange band at (01, 10) and rejects the band at (00, 11), which then is zero in both calls.
    kept = 2 * np.pi * exchange if position == (1, 2) else 0.0

    def element(strength: Any, approximation: Any, xp: Any) -> Any:
        a = Resonator(freq=5.0, levels=2, label="a")
        b = Resonator(freq=6.0, levels=2, label="b")
        coupling = Coupling(a, b, g=strength, label="ab",
                            interaction=lambda first, second, bk: bk.from_array(matrix, dims=[[2, 2], [2, 2]]))
        model = Chip([a, b], [coupling], approximation=approximation).resolve(frame="auto")
        # At 0.5 ns each band between the frames 5 and 6 GHz has the phase pi or 11 pi, so exp(i phase) = -1.
        return _lab_generator(model, 0.5, xp)[position]

    for approximation, wanted, traced_wanted in (
            (RWA(), 0.0, kept), (Exact(), -2 * np.pi * exchange, 2 * np.pi * exchange)):
        numbers = element(1.0, approximation, np)
        traced = complex(jax.jit(lambda strength: element(strength, approximation, jnp))(1.0))
        assert numbers == pytest.approx(wanted, abs=1e-24) and traced == pytest.approx(traced_wanted, abs=1e-24)


@pytest.mark.e2e
def test_band_of_known_entries_below_the_pruning_bound_is_a_frame_constraint_only_when_traced() -> None:
    """A unit |11><11| term and an exchange of 5e-13 GHz under Exact: frames (5, 6) with numbers, (5, 5) traced."""
    matrix = np.zeros((4, 4), dtype=complex)
    matrix[3, 3], matrix[1, 2], matrix[2, 1] = 1.0, 5e-13, 5e-13

    def frames(strength: Any, xp: Any) -> Any:
        a = Resonator(freq=5.0, levels=2, label="a")
        b = Resonator(freq=6.0, levels=2, label="b")
        coupling = Coupling(a, b, g=strength, label="ab",
                            interaction=lambda first, second, bk: bk.from_array(matrix, dims=[[2, 2], [2, 2]]))
        model = Chip([a, b], [coupling], approximation=Exact()).resolve(frame="auto")
        return [xp.asarray(model.resolved_frame.frequencies[label], dtype=float) for label in ("a", "b")]

    assert [float(frame) for frame in frames(1.0, np)] == [5.0, 6.0]
    assert [float(frame) for frame in jax.jit(lambda strength: frames(strength, jnp))(1.0)] == [5.0, 5.0]


@pytest.mark.e2e
@pytest.mark.parametrize("approximation", [RWA(), Exact()], ids=["rwa", "exact"])
def test_drive_band_below_the_pruning_bound_is_dropped_with_numbers_and_kept_traced(approximation: Any) -> None:
    """A unit square drive of n + g X at 0 GHz, g = 5e-13: the lab element (0, 1) is 0 with numbers, 2 pi g traced."""
    class NumberAndX(ChargeDrive):
        strength: Any = 5e-13

        def hamiltonian(self, device: Any, signal: Any) -> Any:
            op = device._local_ops()
            return signal.i * (op.adag @ op.a + self.strength * (op.a + op.adag))

    def element(strength: Any, xp: Any) -> Any:
        resonator = Resonator(freq=5.0, levels=2, label="r")
        chip = Chip([resonator], approximation=approximation)
        drive = NumberAndX(resonator, label="d")
        drive.strength = strength
        chip.wire(drive)
        sequence = QuantumSequence(chip)
        sequence.schedule(drive, envelope=Square(duration=40.0, amplitude=1.0), freq=0.0)
        return _lab_generator(sequence.resolve(frame="auto"), 7.3, xp, ("r",))[0, 1]

    assert element(5e-13, np) == 0.0
    traced = complex(jax.jit(lambda strength: element(strength, jnp))(5e-13))
    assert traced == pytest.approx(2 * np.pi * 5e-13, abs=1e-24)


@pytest.mark.e2e
def test_traced_carriers_are_planned_as_symbols_and_not_by_their_values() -> None:
    """A traced carrier of 0 GHz sets the frame 0 where numbers give 5.1 GHz, and equal traced carriers do not merge."""
    def resolved(carriers: Any, amplitudes: tuple[float, ...]) -> Any:
        resonator = Resonator(freq=5.1, levels=2, label="r")
        chip = Chip([resonator])
        drive = ChargeDrive(resonator, label="d")
        chip.wire(drive)
        sequence = QuantumSequence(chip)
        for carrier, amplitude in zip(carriers, amplitudes, strict=True):
            sequence.schedule(drive, envelope=Square(duration=40.0, amplitude=amplitude), freq=carrier)
        return sequence.resolve(frame="auto")

    # With numbers a tone at 0 GHz is no constraint, and the reference frequency sets the frame. With numbers
    # the two tones at 5.0 GHz add their weights, 0.05 each, and pass the tone at 5.2 GHz of weight 0.072.
    for carriers, amplitudes, wanted, traced_frame, weight in (
            ((0.0,), (0.02,), 5.1, 0.0, 0.032), ((5.2, 5.0, 5.0), (0.03, 0.025, 0.025), 5.0, 5.2, 0.072)):
        numbers = resolved(carriers, amplitudes)
        seen: list[Any] = []

        def lab(values: Any) -> Any:
            seen.append(resolved(list(values), amplitudes))
            return (jnp.asarray(seen[-1].resolved_frame.frequencies["r"], dtype=float),
                    _lab_generator(seen[-1], 7.3, jnp, ("r",)))

        frame, generator = jax.jit(lab)(jnp.asarray(carriers))
        assert float(numbers.resolved_frame.frequencies["r"]) == wanted and float(frame) == traced_frame
        assert [tone.weight for tone in seen[0].resolved_frame.plan.tones] == [pytest.approx(weight)]
        assert len(seen[0].dynamic_terms) == len(numbers.dynamic_terms)
        reference = _lab_generator(numbers, 7.3, np, ("r",))
        assert abs(reference[0, 1]) > 1e-3
        np.testing.assert_allclose(np.asarray(generator), reference, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", [
    pytest.param("feedline", marks=pytest.mark.e2e),
    pytest.param("cascade_pair", marks=pytest.mark.e2e),
])
def test_traced_port_network_plans_the_frame_and_the_terms_of_its_numbers(name: str) -> None:
    """Under jit with frame="auto", a chip whose port network compiles dense operators has the frame of its numbers."""
    chip = {"feedline": references.feedline, "cascade_pair": references.cascade_pair}[name]()
    paths = [path for path, value in chip.parameters.items() if value is not None]
    point = jnp.asarray([chip.parameters[path] for path in paths], dtype=float)
    seen: list[tuple[int, ...]] = []

    def counts(model: Any) -> tuple[int, ...]:
        return len(model.static_terms), len(model.dynamic_terms), len(model.slh.channels)

    def frames(values: Any) -> Any:
        model = chip.with_params(dict(zip(paths, list(values)))).resolve(frame="auto", approximation=Exact())
        seen.append(counts(model))
        return {label: jnp.asarray(value, dtype=float) for label, value in model.resolved_frame.frequencies.items()}

    numbers = chip.resolve(frame="auto", approximation=Exact())
    traced = jax.jit(frames)(point)
    assert seen == [counts(numbers)] and any(term.origin == "network" for term in numbers.static_terms)
    for label, value in numbers.resolved_frame.frequencies.items():
        assert float(traced[label]) == pytest.approx(float(value), abs=1e-12)


@pytest.mark.e2e
def test_traced_port_network_keeps_a_zero_static_term_only_when_the_traced_value_enters_it() -> None:
    """Two equal cascaded ports on one resonator: a traced rate gives a network term of zeros, a later phase none."""
    def resolved(rate: Any, phase: Any) -> Any:
        resonator = Resonator(freq=5.0, levels=3, label="r")
        network = PortNetwork(label="line")
        first = network.port("p1", target=resonator, rate=rate)
        second = network.port("p2", target=resonator, rate=0.04)
        # The phase shifter comes after both ports, so its phase is in no product of the cascade Hamiltonian.
        shifter = network.phase_shift("phi", phase=phase)
        network.cascade(first, second, shifter)
        network.expose("feedline", input=first.input, output=shifter.output)
        return Chip([resonator], port_network=network).resolve(frame="auto")

    seen: list[list[str]] = []

    def largest(rate: Any, phase: Any) -> Any:
        model = resolved(rate, phase)
        seen.append([term.origin for term in model.static_terms])
        term = model.static_terms[-1]
        return jnp.max(jnp.abs(jnp.asarray(term.coefficient) * jnp.asarray(term.operator.to_dense())))

    assert [term.origin for term in resolved(0.04, 1.0).static_terms] == ["device"]
    assert float(jax.jit(lambda rate: largest(rate, 1.0))(0.04)) == 0.0
    jax.jit(lambda phase: largest(0.04, phase))(1.0)
    assert seen == [["device", "network"], ["device"]]


@pytest.mark.e2e
def test_traced_routing_gain_below_the_zero_test_keeps_the_cascade_constraint() -> None:
    """Two resonators through a beam splitter arm of gain 1e-9: frames (5, 6) with numbers, (5, 5) with a traced eta."""
    def resolved(eta: Any) -> Any:
        a = Resonator(freq=5.0, levels=2, label="a")
        b = Resonator(freq=6.0, levels=2, label="b")
        a.reference_freq, b.reference_freq = 5.0, 6.0
        network = PortNetwork(label="line")
        first = network.port("p1", target=a, rate=1.0)
        second = network.port("p2", target=b, rate=1.0)
        splitter = network.beam_splitter("bs", eta=eta)
        network.cascade(first, splitter.input_terminal("left"))
        network.cascade(splitter.output_terminal("left"), second)
        network.expose("line", input=first.input, output=second.output)
        network.expose("idle", input=splitter.input_terminal("right"), output=splitter.output_terminal("right"))
        return Chip([a, b], port_network=network).resolve(frame="auto")

    def lab(eta: Any) -> Any:
        model = resolved(eta)
        frames = [jnp.asarray(model.resolved_frame.frequencies[label], dtype=float) for label in ("a", "b")]
        return frames, _lab_generator(model, 0.3, jnp)[1, 2]

    # The gain sqrt(eta) = 1e-9 is below 1e-8, the absolute tolerance of the zero test of a call with numbers.
    numbers = resolved(1e-18)
    frames, element = jax.jit(lab)(1e-18)
    assert [float(numbers.resolved_frame.frequencies[label]) for label in ("a", "b")] == [5.0, 6.0]
    assert [float(frame) for frame in frames] == [5.0, 5.0]
    # The cascade term is (gain / 2i) b^dagger a + h.c. in rad/ns, with unit rates: -5e-10 i at (01, 10).
    assert _lab_generator(numbers, 0.3, np)[1, 2] == 0.0
    assert complex(element) == pytest.approx(-5e-10j, abs=1e-22)


@pytest.mark.e2e
def test_gain_below_the_zero_test_still_reaches_the_port_through_the_scattering() -> None:
    """A unit input through a beam splitter arm of gain 1e-9 drives the port with 1e-9 i rad/ns in each call."""
    def element(eta: Any, xp: Any) -> Any:
        resonator = Resonator(freq=5.0, levels=2, label="r")
        network = PortNetwork(label="line")
        port = network.port("p", target=resonator, rate=1.0)
        splitter = network.beam_splitter("bs", eta=eta)
        network.cascade(splitter.output_terminal("left"), port)
        network.expose("line", input=splitter.input_terminal("left"), output=port.output)
        network.expose("idle", input=splitter.input_terminal("right"), output=splitter.output_terminal("right"))
        sequence = QuantumSequence(Chip([resonator], port_network=network))
        sequence.schedule(CoherentInput("line"), envelope=Square(duration=40.0, amplitude=1.0), freq=0.0)
        model = sequence.resolve(frame="auto")
        return xp.asarray(model.slh.scattering)[0, 0], _lab_generator(model, 7.3, xp, ("r",))[0, 1]

    for gain, drive in (element(1e-18, np), jax.jit(lambda eta: element(eta, jnp))(1e-18)):
        assert complex(gain) == pytest.approx(1e-9, abs=1e-22) and complex(drive) == pytest.approx(1e-9j, abs=1e-22)


@pytest.mark.e2e
def test_output_channel_of_a_gain_below_the_zero_test_has_no_carrier_with_numbers() -> None:
    """A splitter of gain 1e-9 after a 5 GHz port, driven at its free input: K_01 is -2e-9 i with numbers, 0 traced."""
    def model(eta: Any) -> Any:
        resonator = Resonator(freq=5.0, levels=2, label="r")
        network = PortNetwork(label="line")
        port = network.port("p", target=resonator, rate=1.0)
        splitter = network.beam_splitter("bs", eta=eta)
        network.cascade(port, splitter.input_terminal("left"))
        network.expose("main", input=port.input, output=splitter.output_terminal("left"))
        network.expose("side", input=splitter.input_terminal("right"), output=splitter.output_terminal("right"))
        sequence = QuantumSequence(Chip([resonator], port_network=network))
        sequence.schedule(CoherentInput("side"), envelope=Square(duration=40.0, amplitude=1.0), freq=0.0)
        return sequence.resolve(frame="auto")

    def summary(eta: Any, xp: Any) -> Any:
        resolved = model(eta)
        assert [term.origin for term in resolved.static_terms] == ["device"]
        # At 0.1 ns the frame of 5 GHz has the phase pi.
        return (xp.asarray(resolved.resolved_frame.frequencies["r"], dtype=float), xp.asarray(resolved.slh.scattering),
                _lab_generator(resolved, 0.1, xp, ("r",))[0, 1])

    frame, scattering, element = summary(1e-18, np)
    traced_frame, traced_scattering, traced_element = jax.jit(lambda eta: summary(eta, jnp))(1e-18)
    assert float(frame) == float(traced_frame) == 5.0
    np.testing.assert_array_equal(np.asarray(traced_scattering), scattering)
    assert complex(element) == pytest.approx(-2e-9j, abs=1e-22) and complex(traced_element) == 0.0


@pytest.mark.e2e
def test_network_shift_below_the_round_off_threshold_is_left_out_with_numbers_and_kept_traced() -> None:
    """Two unit ports on one resonator with 1e-14 rad between them: the shift of |1> is 0 against 1e-14 rad/ns."""
    def shift(phase: Any, xp: Any) -> Any:
        resonator = Resonator(freq=5.0, levels=2, label="r")
        network = PortNetwork(label="line")
        first = network.port("p1", target=resonator, rate=1.0)
        second = network.port("p2", target=resonator, rate=1.0)
        network.cascade(first, network.phase_shift("phi", phase=phase), second)
        network.expose("feedline", input=first.input, output=second.output)
        terms = Chip([resonator], port_network=network).resolve(frame="lab").static_terms
        return sum((xp.asarray(term.coefficient) * xp.asarray(term.operator.to_dense()))[1, 1]
                   for term in terms if term.origin == "network")

    assert shift(1e-14, np) == 0
    assert complex(jax.jit(lambda phase: shift(phase, jnp))(1e-14)) == pytest.approx(1e-14, abs=1e-26)


@pytest.mark.e2e
def test_traced_compact_operator_on_every_diagonal_plans_the_frame_of_its_numbers() -> None:
    """The entries of 1 (x) X + X (x) 1 with a traced value, under ExcitationCutoff(1): frames (5, 6), four terms."""
    rows, columns = np.nonzero(np.kron(np.eye(2), [[0, 1], [1, 0]]) + np.kron([[0, 1], [1, 0]], np.eye(2)))

    def resolved(frequency: Any) -> Any:
        a = Resonator(freq=frequency, levels=2, label="a")
        b = Resonator(freq=6.0, levels=2, label="b")
        a.reference_freq, b.reference_freq = 5.0, 6.0

        def interaction(first: Any, second: Any, algebra: Any) -> Any:
            # Four entries on the four diagonals of a 4 x 4 operator, each 0.006 f_a = 0.03 GHz.
            operator = algebra.compact_operator(rows, columns, 0.006 * frequency * np.ones(rows.size), 4)
            return algebra.from_array(operator, dims=[[2, 2], [2, 2]])

        chip = Chip([a, b], [Coupling(a, b, g=1.0, interaction=interaction, label="ab")], approximation=Exact())
        return chip.with_space(ExcitationCutoff(1)).resolve(frame="auto")

    seen: list[Any] = []
    jax.jit(lambda frequency: (seen.append(resolved(frequency)), frequency)[1])(5.0)
    assert all(term.operator.layout == "dia" for term in seen[0].dynamic_terms)
    for model in (resolved(5.0), seen[0]):
        assert [float(model.resolved_frame.frequencies[label]) for label in ("a", "b")] == [5.0, 6.0]
        assert len(model.dynamic_terms) == 4 and len(model.static_terms) == len(seen[0].static_terms)


def _chain(count: int, levels: int) -> tuple[Chip, list[str], Any]:
    """A chain of transmons with its parameter paths and their values."""
    devices = [DuffingTransmon(freq=5.0 + 0.2 * (index % 2) + 0.03 * index, anharmonicity=-0.25 + 0.005 * index,
                               levels=levels, label=f"q{index}") for index in range(count)]
    links = [Capacitive(devices[index], devices[index + 1], g=0.005 + 0.0005 * index, label=f"c{index}")
             for index in range(count - 1)]
    chip = Chip(devices, links)
    paths = [path for path, value in chip.parameters.items() if value is not None]
    return chip, paths, jnp.asarray([chip.parameters[path] for path in paths], dtype=float)


def _array_sizes(jaxpr: Any) -> list[int]:
    """The number of entries of every array that a traced program makes, with its constants and nested programs."""
    sizes = [int(np.size(constant)) for constant in jaxpr.consts]
    stack = [jaxpr.jaxpr]
    while stack:
        current = stack.pop()
        for equation in current.eqns:
            sizes += [prod(variable.aval.shape) for variable in equation.outvars if hasattr(variable.aval, "shape")]
            for value in equation.params.values():
                inner = getattr(value, "jaxpr", value)
                if hasattr(inner, "eqns"):
                    stack.append(inner)
    return sizes


@pytest.mark.e2e
def test_traced_model_of_a_large_chip_is_sparse_and_its_build_makes_no_dense_array() -> None:
    """At dimension 4,096 each traced term holds diagonals, and no array of the build has 4,096 x 4,096 entries."""
    chip, paths, point = _chain(6, 4)
    dimension = 4 ** 6
    seen: list[Any] = []

    def stored(values: Any) -> Any:
        resolved = chip.with_params(dict(zip(paths, list(values)))).resolve()
        seen.append(resolved)
        return sum(jnp.sum(jnp.real(term.operator.values)) for term in resolved.static_terms)

    # The trace lists every JAX array of the build and of its gradient, and runs none of them.
    tracemalloc.start()
    program = jax.make_jaxpr(jax.value_and_grad(stored))(point)
    host_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    terms = seen[0].static_terms + seen[0].dynamic_terms + seen[0].collapse_terms
    assert terms and all(term.operator.layout == "dia" for term in terms)
    # The main diagonal, and the two exchange diagonals of each of the five couplings.
    assert [np.shape(term.operator.values) for term in seen[0].static_terms] == [(11, dimension)]
    assert max(_array_sizes(program)) < dimension ** 2 // 64
    # One dense complex matrix has 16 bytes for each of its entries. The host holds index arrays only.
    assert host_peak < 16 * dimension ** 2 // 8


@pytest.mark.e2e
def test_layout_passes_through_jit_grad_and_vmap_with_its_structure_as_numbers() -> None:
    """A layout is a pytree whose values are the leaf: it enters and leaves jit, grad and vmap, and its offsets stay."""
    support = np.array([[True, True, False], [False, True, True]])
    layout = Diagonals((0, 1), jnp.asarray(np.where(support, 1.5, 0.0)), support)
    assert jax.tree_util.tree_leaves(layout) == [layout.values]
    assert not contains_tracer(layout)
    seen = []

    def doubled(matrix: Diagonals) -> Diagonals:
        seen.append(contains_tracer(matrix))
        return diagonals.scaled(diagonals.matmul(matrix, matrix), 2.0)

    wanted = 2.0 * np.asarray(diagonals.to_dense(layout)) @ np.asarray(diagonals.to_dense(layout))
    compiled = jax.jit(doubled)
    result = compiled(layout)
    again = compiled(Diagonals((0, 1), layout.values, support.copy()))
    assert seen == [True] and result.offsets == again.offsets == (0, 1, 2)
    np.testing.assert_allclose(np.asarray(diagonals.to_dense(result)), wanted, atol=1e-14)
    batch = jax.vmap(lambda s: doubled(diagonals.scaled(layout, s)))(jnp.arange(3.0))
    assert batch.offsets == (0, 1, 2) and batch.values.shape == (3, 3, 3)
    np.testing.assert_allclose(np.asarray(batch.values[2]), 4.0 * np.asarray(result.values), atol=1e-13)
    slope = jax.grad(lambda matrix: jnp.real(diagonals.trace(doubled(matrix))))(layout)
    assert slope.offsets == (0, 1) and np.array_equal(slope.support, support)
    # An equal support reuses the compiled function, and another structure compiles again.
    every = compiled(Diagonals((0, 1), layout.values, None))
    np.testing.assert_array_equal(every.support, diagonals.inside((0, 1, 2), 3))
    assert seen == [True] * 4


@pytest.mark.e2e
def test_operator_in_the_layout_passes_through_jit_grad_and_vmap_and_shows_its_traced_values() -> None:
    """A kernel operator in the layout enters and leaves jit, grad and vmap, and the tracer check sees its values."""
    support = np.array([[True, True, False, True, True, False], [False, True, True, False, True, True]])
    operator = ArrayOperator(Diagonals((0, 1), jnp.asarray(np.where(support, 1.5, 0.0)), support), (2, 3))
    assert jax.tree_util.tree_leaves(operator) == [operator.data.values]
    assert not contains_tracer(operator)
    seen = []

    def doubled(op: ArrayOperator) -> ArrayOperator:
        seen.append(contains_tracer(op) and contains_tracer({"cache": (op,)}) and _tracers(op) != [])
        return 2.0 * (op @ op)

    wanted = 2.0 * np.asarray(operator.to_array()) @ np.asarray(operator.to_array())
    result = jax.jit(doubled)(operator)
    assert isinstance(result.data, Diagonals) and result.data.offsets == (0, 1, 2) and result.dims == (2, 3)
    np.testing.assert_allclose(np.asarray(result.to_array()), wanted, atol=1e-14)
    batch = jax.vmap(lambda s: doubled(s * operator))(jnp.arange(3.0))
    assert isinstance(batch.data, Diagonals) and batch.data.values.shape == (3, 3, 6)
    np.testing.assert_allclose(np.asarray(batch.data.values[2]), 4.0 * np.asarray(result.data.values), atol=1e-13)
    slope = jax.grad(lambda op: jnp.real(jnp.sum(doubled(op).to_array())))(operator)
    assert isinstance(slope.data, Diagonals) and np.array_equal(slope.data.support, support)
    assert slope.dims == (2, 3)
    assert seen == [True] * 3 and _tracers(result) == []


def _tracers(root: Any) -> list[str]:
    """The paths of the traced values that an object of quchip holds, through its attributes and containers."""
    found: list[str] = []
    seen: set[int] = set()
    stack = [("chip", root)]
    while stack:
        path, value = stack.pop()
        if id(value) in seen or value is None or isinstance(value, (str, bytes, int, float, complex, np.ndarray)):
            continue
        seen.add(id(value))
        if isinstance(value, jax.core.Tracer):
            found.append(path)
        elif isinstance(value, dict):
            stack += [(f"{path}[{key!r}]", item) for key, item in value.items()] + [(path, key) for key in value]
        elif isinstance(value, (list, tuple, set, frozenset)):
            stack += [(f"{path}[{index}]", item) for index, item in enumerate(value)]
        elif type(value).__module__.startswith("quchip"):
            names = list(getattr(value, "__dict__", {}))
            names += [name for cls in type(value).__mro__ for name in getattr(cls, "__slots__", ())]
            stack += [(f"{path}.{name}", getattr(value, name, None)) for name in names]
    return found


def _model_sum(chip: Chip, frame: str) -> Any:
    return jnp.sum(jnp.real(jnp.asarray(chip.resolve(frame=frame).static_terms[0].operator.to_dense())))


_CHIP_CALLS = {
    "rotating": lambda chip: _model_sum(chip, "rotating"),
    "lab": lambda chip: _model_sum(chip, "lab"),
    "freq": lambda chip: jnp.real(chip.freq("q1")),
    "dress": lambda chip: jnp.sum(jnp.real(jnp.asarray(chip.dress().eigenvalues))),
}
# These two compile the longest programs of the traced copy.
_SLOW_CACHE_CASES = {("rotating", False), ("dress", False)}
_TRANSFORMS = {
    "jit": lambda function: jax.jit(function)(1.0),
    "grad": lambda function: jax.value_and_grad(function)(1.0)[0],
    "vmap": lambda function: jax.vmap(function)(jnp.ones(2))[0],
}


@pytest.mark.parametrize(("call", "warm"), [
    pytest.param(call, warm, id=f"{'warm' if warm else 'cold'}-{call}",
                 marks=pytest.mark.validation if (call, warm) in _SLOW_CACHE_CASES else pytest.mark.e2e)
    for warm in (False, True) for call in _CHIP_CALLS
])
def test_chip_holds_no_tracer_after_traced_calls(call: str, warm: bool) -> None:
    """After a call inside jit, grad or vmap, no cache of a chip with numbers holds a traced value."""
    read = _CHIP_CALLS[call]
    wanted = float(read(references.two_transmons()))
    for name, transform in _TRANSFORMS.items():
        chip = references.two_transmons()
        if warm:
            read(chip)
        # The chip holds numbers, and the traced call gives them.
        assert float(transform(lambda x: x * read(chip))) == pytest.approx(wanted, rel=1e-12, abs=1e-12), name
        assert _tracers(chip) == [], name
        # A traced copy leaves the chip as it was, also where dress() refuses the traced copy.
        if call == "dress":
            with pytest.raises(RuntimeError, match="not traceable"):
                transform(lambda g: read(chip.with_params({"g.g": 0.01 * g})))
        else:
            assert np.isfinite(float(transform(lambda g: read(chip.with_params({"g.g": 0.01 * g}))))), name
        assert _tracers(chip) == [], name
        assert float(read(chip)) == pytest.approx(wanted, rel=1e-12, abs=1e-12), name


@pytest.mark.e2e
def test_statics_gradient_of_two_resonators_through_the_diagonal_layout() -> None:
    """Two two-level resonators at 5 and 6 GHz with g = 0.1 GHz under RWA have d f_a / d g = -0.196116135138."""
    a = Resonator(freq=5.0, levels=2, label="a")
    b = Resonator(freq=6.0, levels=2, label="b")
    chip = Chip([a, b], [Capacitive(a, b, g=0.1, label="ab")], approximation=RWA())
    slope = jax.grad(lambda g: jnp.real(chip.with_params({"ab.g": g}).freq("a")))(0.1)
    # f_a = (11 - sqrt(1 + 4 g^2)) / 2 in GHz.
    assert float(slope) == pytest.approx(-0.196116135138, abs=1e-11)
    assert float(chip.freq("a")) == pytest.approx((11.0 - np.sqrt(1.04)) / 2.0, abs=1e-12)


@pytest.mark.validation
def test_statics_gradient_builds_local_terms_and_one_dense_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under jax.grad, Exact statics of three transmons read dense terms on two devices only, and diagonalize once."""
    devices = [DuffingTransmon(freq=5.0 + 0.3 * index, anharmonicity=-0.25, levels=3, label=f"q{index}")
               for index in range(3)]
    links = [Capacitive(devices[index], devices[index + 1], g=0.02, label=f"g{index}") for index in range(2)]
    chip = Chip(devices, links, approximation=Exact())
    dense: list[tuple[int, int]] = []
    solved: list[tuple[int, ...]] = []
    to_dense, eigh = diagonals.to_dense, jnp.linalg.eigh
    monkeypatch.setattr(diagonals, "to_dense", lambda matrix: (dense.append(matrix.shape), to_dense(matrix))[1])
    monkeypatch.setattr(jnp.linalg, "eigh", lambda matrix, *args, **kwargs: (
        solved.append(tuple(matrix.shape)), eigh(matrix, *args, **kwargs))[1])

    def frequency(g: Any) -> Any:
        return jnp.real(chip.with_params({"g0.g": g}).freq("q0"))

    slope = float(jax.grad(frequency)(0.02))
    assert dense and set(dense) == {(9, 9)} and solved == [(27, 27)]
    monkeypatch.undo()
    step = 1e-6
    assert slope == pytest.approx(float(frequency(0.02 + step) - frequency(0.02 - step)) / (2 * step), abs=1e-7)
