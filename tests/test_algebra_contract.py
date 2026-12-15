"""Kernel operators and states, and their conversions to QuTiP and dynamiqs."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pytest
import qutip

from quchip.algebra import ArrayAlgebra, ArrayOperator, CanonicalOperator

pytestmark = [pytest.mark.unit, pytest.mark.optional_backend]

ATOL = 1e-12
DIMS2 = (2, 3)
DIMS3 = (2, 3, 4)
RNG = np.random.default_rng(7)


def _matrix(size: int) -> np.ndarray:
    return RNG.normal(size=(size, size)) + 1j * RNG.normal(size=(size, size))


def _vector(size: int) -> np.ndarray:
    vector = RNG.normal(size=(size, 1)) + 1j * RNG.normal(size=(size, 1))
    return vector / np.linalg.norm(vector)


A2, B3, C4 = _matrix(2), _matrix(3), _matrix(4)
AB = _matrix(6)
BC = _matrix(12)
AC = _matrix(8)
FULL2 = _matrix(6)
HERMITIAN = FULL2 + FULL2.conj().T
KET2, KET3, KET6, KET24 = _vector(2), _vector(3), _vector(6), _vector(24)
PSD = KET6 @ KET6.conj().T + 0.5 * np.eye(6)
# Each eigenvalue of this matrix is threefold degenerate, and the matrix is not diagonal.
DEGENERATE = np.kron(np.array([[1.0, 0.4 - 0.3j], [0.4 + 0.3j, -0.5]]), np.eye(3)).astype(complex)
# Two identical uncoupled three-level transmons: a diagonal matrix with exact ties.
LEVELS = np.array([0.0, 5.0, 9.75])
UNCOUPLED = np.diag((LEVELS[:, None] + LEVELS[None, :]).reshape(-1)).astype(complex)


@pytest.fixture(scope="module")
def algebras() -> dict[str, Any]:
    """The array kernel with CSR and with dense product operators, QuTiP and dynamiqs."""
    pytest.importorskip("dynamiqs")
    from quchip.backend import coerce_backend

    return {
        "kernel": ArrayAlgebra(),
        "dense kernel": ArrayAlgebra(sparse=False),
        "qutip": coerce_backend("qutip"),
        "dynamiqs": coerce_backend("dynamiqs"),
    }


def _structure(native: Any) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the subsystem dimensions of the rows and the shape of a native operator or state."""
    if isinstance(native, ArrayOperator):
        return native.dims, native.shape
    dims = native.dims
    rows = dims[0] if isinstance(dims[0], (list, tuple)) else dims
    return tuple(int(d) for d in rows), tuple(int(n) for n in native.shape)


def _op(algebra: ArrayAlgebra, matrix: np.ndarray, dims: tuple[int, ...] | None = None) -> Any:
    dims = (matrix.shape[0],) if dims is None else dims
    return algebra.from_array(matrix, dims=[list(dims), list(dims)])


def _ket(algebra: ArrayAlgebra, vector: np.ndarray, dims: tuple[int, ...] | None = None) -> Any:
    dims = (vector.shape[0],) if dims is None else dims
    return algebra.from_array(vector, dims=[list(dims), [1] * len(dims)])


def _canonical(layout: str) -> CanonicalOperator:
    """The same banded matrix on DIMS2 in each canonical layout."""
    from scipy import sparse

    banded = np.diag(np.arange(1.0, 7.0)) + np.diag(np.arange(1.0, 5.0) * 1j, 2) + np.diag(np.arange(2.0, 5.0), -3)
    labels = ("0", "1")
    if layout == "dense":
        return CanonicalOperator.from_dense(banded.astype(complex), dims=DIMS2, subsystem_labels=labels)
    if layout == "csr":
        csr = sparse.csr_array(banded.astype(complex))
        return CanonicalOperator.from_csr(csr.data, csr.indices, csr.indptr, shape=(6, 6), dims=DIMS2,
                                          subsystem_labels=labels)
    dia = sparse.dia_array(banded.astype(complex))
    return CanonicalOperator.from_dia(dia.data, dia.offsets, shape=(6, 6), dims=DIMS2,
                                      subsystem_labels=labels)


# Exercise distinct product layouts and native state conversions. The array tests cover
# elementary arithmetic and the displacement formula independently of the solver adapters.
NATIVE_CASES: dict[str, Callable[[ArrayAlgebra], Any]] = {
    "from_array operator": lambda k: _op(k, AB, DIMS2),
    "from_array ket": lambda k: _ket(k, KET6, DIMS2),
    "compact_operator": lambda k: k.compact_operator([0, 2, 2, 3], [1, 2, 2, 0], [1.0, 2.0j, 0.5, -1.0], 4),
    "from_canonical dense": lambda k: k.from_canonical_operator(_canonical("dense")),
    "from_canonical csr": lambda k: k.from_canonical_operator(_canonical("csr")),
    "from_canonical dia": lambda k: k.from_canonical_operator(_canonical("dia")),
    "tensor three": lambda k: k.tensor(_op(k, A2), _op(k, B3), _op(k, C4)),
    "embed three, middle": lambda k: k.embed(_op(k, B3), 1, DIMS3),
    "embed_two_body adjacent": lambda k: k.embed_two_body(_op(k, BC, (3, 4)), 1, 2, DIMS3),
    "embed_two_body apart, reversed": lambda k: k.embed_two_body(_op(k, AC.T.copy(), (4, 2)), 2, 0, DIMS3),
    "embed_two_body on two": lambda k: k.embed_two_body(_op(k, AB.T.copy(), (3, 2)), 1, 0, DIMS2),
    "tensor_states": lambda k: k.tensor_states(_ket(k, KET2), _ket(k, KET3)),
    "state_to_dm": lambda k: k.state_to_dm(_ket(k, KET6, DIMS2)),
    "as_density_matrix": lambda k: k.as_density_matrix(_op(k, PSD, DIMS2)),
    "ptrace ket": lambda k: k.ptrace(_ket(k, KET24, DIMS3), [0, 2], list(DIMS3)),
    "ptrace density matrix": lambda k: k.ptrace(k.state_to_dm(_ket(k, KET24, DIMS3)), 1, list(DIMS3)),
    "callback with native arithmetic": lambda k: (
        lambda ab, a, b: sum([k.dag(ab) @ ab, 2.0 * ab @ k.tensor(a, k.dag(b)), -k.tensor(k.dag(a), b) / 2])
    )(_op(k, AB, DIMS2), _op(k, A2), _op(k, B3)),
    "permute_state ket": lambda k: k.permute_state(_ket(k, KET24, DIMS3), DIMS3, (2, 0, 1)),
    "permute_state density matrix": lambda k: k.permute_state(_op(k, PSD, DIMS2), DIMS2, (1, 0)),
}


@pytest.mark.parametrize("name", list(NATIVE_CASES))
def test_native_results_agree(algebras, name: str) -> None:
    """For each kernel layout the solvers receive the same matrix, dimensions and shape."""
    expected = NATIVE_CASES[name](algebras["dense kernel"])
    operator = NATIVE_CASES[name](algebras["kernel"])
    np.testing.assert_allclose(np.asarray(operator), np.asarray(expected), rtol=0, atol=ATOL)
    assert _structure(operator) == _structure(expected)
    if name.startswith("from_canonical "):
        for kernel, value in ((algebras["kernel"], operator), (algebras["dense kernel"], expected)):
            back = kernel.to_canonical_operator(value)
            assert back.dims == DIMS2 and back.shape == (6, 6)
            np.testing.assert_allclose(back.to_dense(), np.asarray(expected), rtol=0, atol=ATOL)
    for label in ("qutip", "dynamiqs"):
        solver = algebras[label]
        if name.startswith(("tensor_states", "state_to_dm", "as_density", "ptrace", "permute_state", "from_")):
            native = NATIVE_CASES[name](solver)
        elif operator.isket:
            native = solver.coerce_state(operator, operator.dims)
        else:
            native = solver.native_operator(operator)
        np.testing.assert_allclose(solver.to_array(native), np.asarray(expected), rtol=0, atol=ATOL, err_msg=label)
        if not (label == "dynamiqs" and name.startswith("permute_state")):
            assert _structure(native) == _structure(expected), label


def test_kernel_norms() -> None:
    """A positive matrix has trace norm equal to its trace. A ket has its Euclidean norm."""
    kernel = ArrayAlgebra()
    np.testing.assert_allclose(kernel.norm(_ket(kernel, 3.0 * KET6, DIMS2)), 3.0, rtol=0, atol=ATOL)
    np.testing.assert_allclose(kernel.norm(_op(kernel, PSD, DIMS2)), np.trace(PSD).real, rtol=0, atol=ATOL)


def test_compact_operator_memory_limit(monkeypatch) -> None:
    """Two dense complex 4 by 4 operators occupy exactly 512 bytes."""
    from quchip.utils import memory

    monkeypatch.setattr(memory, "available_memory_bytes", lambda: 512)
    kernel = ArrayAlgebra()
    assert kernel.compact_operators_fit(4, 2)
    assert not kernel.compact_operators_fit(4, 3)


def test_state_and_expectation_values_agree(algebras) -> None:
    """Both solvers and the kernel agree with direct vector and density matrix expectations."""
    for name in ("kernel", "qutip", "dynamiqs"):
        algebra = algebras[name]
        op, rho, ket = _op(algebra, AB, DIMS2), _op(algebra, PSD, DIMS2), _ket(algebra, KET6, DIMS2)
        assert algebra.is_ket(ket) and not algebra.is_ket(rho)
        np.testing.assert_allclose(algebra.to_array(op), AB, rtol=0, atol=ATOL)
        np.testing.assert_allclose(algebra.expect(op, ket), np.vdot(KET6, AB @ KET6), rtol=0, atol=ATOL)
        np.testing.assert_allclose(algebra.expect(op, rho), np.trace(AB @ PSD), rtol=0, atol=ATOL)


def _projectors(evals: np.ndarray, vectors: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """Return each distinct eigenvalue with the projector onto its eigenspace."""
    groups: list[list[int]] = []
    for index, value in enumerate(evals):
        if groups and abs(value - evals[groups[-1][0]]) < 1e-9:
            groups[-1].append(index)
        else:
            groups.append([index])
    return [(float(evals[g[0]]), vectors[:, g] @ vectors[:, g].conj().T) for g in groups]


@pytest.mark.parametrize(
    ("matrix", "dims", "eigenspaces"),
    [(HERMITIAN, DIMS2, 6), (DEGENERATE, DIMS2, 2), (UNCOUPLED, (3, 3), 6)],
    ids=["non-degenerate", "degenerate", "uncoupled pair"],
)
def test_eigensystems_agree_on_eigenvalues_and_eigenspaces(matrix, dims, eigenspaces: int) -> None:
    """The eigenvalues and projectors of a dense input agree with an independent NumPy eigensolve."""
    kernel = ArrayAlgebra()
    op = _op(kernel, matrix, dims)
    system = kernel.eigensystem_data(op)
    expected_evals, expected_vectors = np.linalg.eigh(matrix)
    reference = _projectors(expected_evals, expected_vectors)
    assert len(reference) == eigenspaces
    evals = np.asarray(system.eigenvalues)
    np.testing.assert_allclose(evals, expected_evals, rtol=0, atol=ATOL)
    np.testing.assert_allclose(kernel.eigenenergies(op), expected_evals, rtol=0, atol=ATOL)
    for (value, projector), (expected_value, expected) in zip(
        _projectors(evals, np.asarray(system.eigenvector_matrix)), reference, strict=True
    ):
        assert abs(value - expected_value) < ATOL
        np.testing.assert_allclose(projector, expected, rtol=0, atol=ATOL)
    ket = system.eigenstates[0]
    assert kernel.is_ket(ket) and _structure(ket) == (dims, (matrix.shape[0], 1))


@pytest.mark.parametrize("matrix", [DEGENERATE, UNCOUPLED, HERMITIAN], ids=["degenerate", "uncoupled pair", "generic"])
def test_kernel_eigenvectors_are_those_of_qobj_eigenstates(matrix) -> None:
    """Inside a degenerate eigenspace the kernel returns the basis that Qobj.eigenstates() computes on this machine."""
    evals, kets = qutip.Qobj(matrix, dims=[[2, 3], [2, 3]] if matrix.shape[0] == 6 else None).eigenstates()
    expected = np.column_stack([ket.full().reshape(-1) for ket in kets])
    kernel = ArrayAlgebra()
    system = kernel.eigensystem_data(kernel.from_array(matrix))
    np.testing.assert_allclose(system.eigenvalues, evals, rtol=0, atol=1e-14)
    np.testing.assert_allclose(system.eigenvector_matrix, expected, rtol=0, atol=1e-14)


def test_kernel_coherent_state_of_a_traced_amplitude_is_that_of_a_number(algebras) -> None:
    """A traced amplitude gives the coherent state of QuTiP at three levels, with the derivative of a difference."""
    import jax

    kernel, alpha, step = algebras["kernel"], 0.9 - 0.4j, 1e-6

    def amplitudes(scale: Any) -> Any:
        return kernel.to_array(kernel.coherent(3, scale * alpha)).reshape(-1)

    reference = qutip.coherent(3, alpha).full().reshape(-1)
    value, slope = jax.jvp(amplitudes, (1.0,), (1.0,))
    np.testing.assert_allclose(np.asarray(value), reference, rtol=0, atol=ATOL)
    difference = (np.asarray(amplitudes(1.0 + step)) - np.asarray(amplitudes(1.0 - step))) / (2 * step)
    np.testing.assert_allclose(np.asarray(slope), difference, rtol=0, atol=1e-8)


def test_default_backend_is_shared() -> None:
    """The default is the shared instance that backend="qutip" names."""
    from quchip import Chip
    from quchip.backend import coerce_backend, get_default_backend, reset_default_backend

    default = get_default_backend()
    assert default is coerce_backend("qutip")
    assert Chip([], backend="qutip").backend is default and Chip([]).backend is default
    reset_default_backend()
    assert get_default_backend() is default
