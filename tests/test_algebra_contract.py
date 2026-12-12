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


# Each case builds a native operator or state with one method. The algebras must agree on its
# dense matrix, its subsystem dimensions and its shape.
NATIVE_CASES: dict[str, Callable[[ArrayAlgebra], Any]] = {
    "destroy": lambda k: k.destroy(4),
    "create": lambda k: k.create(4),
    "number": lambda k: k.number(4),
    "identity": lambda k: k.identity(3),
    "from_array operator": lambda k: _op(k, AB, DIMS2),
    "from_array ket": lambda k: _ket(k, KET6, DIMS2),
    "diag": lambda k: k.diag(np.arange(6) * (1.0 + 0.5j), dims=[list(DIMS2), list(DIMS2)]),
    "compact_operator": lambda k: k.compact_operator([0, 2, 2, 3], [1, 2, 2, 0], [1.0, 2.0j, 0.5, -1.0], 4),
    "from_canonical dense": lambda k: k.from_canonical_operator(_canonical("dense")),
    "from_canonical csr": lambda k: k.from_canonical_operator(_canonical("csr")),
    "from_canonical dia": lambda k: k.from_canonical_operator(_canonical("dia")),
    "dag": lambda k: k.dag(_op(k, AB, DIMS2)),
    "matmul": lambda k: k.matmul(_op(k, AB, DIMS2), _op(k, FULL2, DIMS2)),
    "linear_combination": lambda k: k.linear_combination(
        [(1, _op(k, AB, DIMS2)), (0.5 - 2.0j, _op(k, FULL2, DIMS2)), (-1.0, _op(k, HERMITIAN, DIMS2))]
    ),
    "tensor two": lambda k: k.tensor(_op(k, A2), _op(k, B3)),
    "tensor three": lambda k: k.tensor(_op(k, A2), _op(k, B3), _op(k, C4)),
    "embed two, first": lambda k: k.embed(_op(k, A2), 0, DIMS2),
    "embed two, second": lambda k: k.embed(_op(k, B3), 1, DIMS2),
    "embed three, first": lambda k: k.embed(_op(k, A2), 0, DIMS3),
    "embed three, middle": lambda k: k.embed(_op(k, B3), 1, DIMS3),
    "embed three, last": lambda k: k.embed(_op(k, C4), 2, DIMS3),
    "embed_two_body adjacent": lambda k: k.embed_two_body(_op(k, BC, (3, 4)), 1, 2, DIMS3),
    "embed_two_body adjacent, reversed": lambda k: k.embed_two_body(_op(k, BC.T.copy(), (4, 3)), 2, 1, DIMS3),
    "embed_two_body apart": lambda k: k.embed_two_body(_op(k, AC, (2, 4)), 0, 2, DIMS3),
    "embed_two_body apart, reversed": lambda k: k.embed_two_body(_op(k, AC.T.copy(), (4, 2)), 2, 0, DIMS3),
    "embed_two_body on two": lambda k: k.embed_two_body(_op(k, AB.T.copy(), (3, 2)), 1, 0, DIMS2),
    "basis": lambda k: k.basis(4, 2),
    # At two levels the truncation sets the state: the analytic series differs from it by 0.23.
    "coherent, two levels": lambda k: k.coherent(2, 1.0),
    "tensor_states": lambda k: k.tensor_states(_ket(k, KET2), _ket(k, KET3)),
    "state_to_dm": lambda k: k.state_to_dm(_ket(k, KET6, DIMS2)),
    "as_density_matrix": lambda k: k.as_density_matrix(_op(k, PSD, DIMS2)),
    "ptrace ket": lambda k: k.ptrace(_ket(k, KET24, DIMS3), [0, 2], list(DIMS3)),
    "ptrace density matrix": lambda k: k.ptrace(k.state_to_dm(_ket(k, KET24, DIMS3)), 1, list(DIMS3)),
    "callback with native arithmetic": lambda k: (
        lambda ab, a, b: sum([k.dag(ab) @ ab, 2.0 * ab @ k.tensor(a, k.dag(b)), -k.tensor(k.dag(a), b) / 2])
    )(_op(k, AB, DIMS2), _op(k, A2), _op(k, B3)),
    "coerce_operator": lambda k: k.coerce_operator(_op(k, AB, DIMS2)),
    "permute_state ket": lambda k: k.permute_state(_ket(k, KET24, DIMS3), DIMS3, (2, 0, 1)),
    "permute_state density matrix": lambda k: k.permute_state(_op(k, PSD, DIMS2), DIMS2, (1, 0)),
    "coherent, three levels": lambda k: k.coherent(3, 1.0j),
    "coherent, five levels": lambda k: k.coherent(5, -1.3 + 0.8j),
    "coherent, thirty levels": lambda k: k.coherent(30, 0.3 - 0.2j),
}
# Each case returns a number, or a plain array.
VALUE_CASES: dict[str, Callable[[ArrayAlgebra], Any]] = {
    "to_array": lambda k: k.to_array(_op(k, AB, DIMS2)),
    "norm ket": lambda k: k.norm(_ket(k, 3.0 * KET6, DIMS2)),
    "norm positive operator": lambda k: k.norm(_op(k, PSD, DIMS2)),
    "expect ket": lambda k: k.expect(_op(k, AB, DIMS2), _ket(k, KET6, DIMS2)),
    "expect density matrix": lambda k: k.expect(_op(k, AB, DIMS2), _op(k, PSD, DIMS2)),
    "eigenenergies": lambda k: k.eigenenergies(_op(k, HERMITIAN, DIMS2)),
    "is_ket": lambda k: (k.is_ket(_ket(k, KET6, DIMS2)), k.is_ket(_op(k, PSD, DIMS2))),
    "is_native_state": lambda k: (k.is_native_state(_ket(k, KET6, DIMS2)), k.is_native_state(KET6)),
    "compact_operators_fit": lambda k: k.compact_operators_fit(4, 2),
    "to_canonical dense": lambda k: _round_trip(k, "dense"),
    "to_canonical csr": lambda k: _round_trip(k, "csr"),
    "to_canonical dia": lambda k: _round_trip(k, "dia"),
}


def _round_trip(algebra: ArrayAlgebra, layout: str) -> np.ndarray:
    canonical = algebra.to_canonical_operator(algebra.from_canonical_operator(_canonical(layout)))
    assert canonical.dims == DIMS2 and canonical.shape == (6, 6)
    return np.asarray(canonical.to_dense())


@pytest.mark.parametrize("name", list(NATIVE_CASES))
def test_native_results_agree(algebras, name: str) -> None:
    """For each kernel layout the solvers receive the same matrix, dimensions and shape."""
    expected = NATIVE_CASES[name](algebras["dense kernel"])
    operator = NATIVE_CASES[name](algebras["kernel"])
    np.testing.assert_allclose(np.asarray(operator), np.asarray(expected), rtol=0, atol=ATOL)
    assert _structure(operator) == _structure(expected)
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


@pytest.mark.parametrize("name", list(VALUE_CASES))
def test_values_agree(algebras, name: str) -> None:
    """The kernel layouts agree on scalars and arrays, as do the solvers for state operations."""
    reference = np.asarray(VALUE_CASES[name](algebras["dense kernel"]))
    for label, algebra in algebras.items():
        if isinstance(algebra, ArrayAlgebra) or name.startswith(("to_array", "expect", "is_ket")):
            value = np.asarray(VALUE_CASES[name](algebra))
            np.testing.assert_allclose(value, reference, rtol=0, atol=ATOL, err_msg=label)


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
def test_eigensystems_agree_on_eigenvalues_and_eigenspaces(algebras, matrix, dims, eigenspaces: int) -> None:
    """Eigenvalues and projectors of both kernel layouts agree with an independent NumPy eigensolve."""
    systems = {label: k.eigensystem_data(_op(k, matrix, dims))
               for label, k in algebras.items() if isinstance(k, ArrayAlgebra)}
    expected_evals, expected_vectors = np.linalg.eigh(matrix)
    reference = _projectors(expected_evals, expected_vectors)
    assert len(reference) == eigenspaces
    for label, system in systems.items():
        evals = np.asarray(system.eigenvalues)
        np.testing.assert_allclose(evals, expected_evals, rtol=0, atol=ATOL, err_msg=label)
        for (value, projector), (expected_value, expected) in zip(
            _projectors(evals, np.asarray(system.eigenvector_matrix)), reference, strict=True
        ):
            assert abs(value - expected_value) < ATOL
            np.testing.assert_allclose(projector, expected, rtol=0, atol=ATOL, err_msg=label)
        ket = system.eigenstates[0]
        assert algebras[label].is_ket(ket) and _structure(ket) == (dims, (matrix.shape[0], 1)), label


@pytest.mark.parametrize("matrix", [DEGENERATE, UNCOUPLED, HERMITIAN], ids=["degenerate", "uncoupled pair", "generic"])
def test_kernel_eigenvectors_are_those_of_qobj_eigenstates(matrix) -> None:
    """Inside a degenerate eigenspace the kernel returns the basis that Qobj.eigenstates() computes on this machine."""
    evals, kets = qutip.Qobj(matrix, dims=[[2, 3], [2, 3]] if matrix.shape[0] == 6 else None).eigenstates()
    expected = np.column_stack([ket.full().reshape(-1) for ket in kets])
    for kernel in (ArrayAlgebra(), ArrayAlgebra(sparse=False)):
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


def test_device_coherent_state_on_the_kernel_is_that_of_qutip() -> None:
    """A three-level coherent state agrees with the QuTiP displacement."""
    from quchip import Resonator

    mode = Resonator(freq=5.0, levels=3, label="r")
    state, reference = mode.coherent_state(0.8 - 0.6j), qutip.coherent(3, 0.8 - 0.6j)
    assert isinstance(state, ArrayOperator) and _structure(state) == _structure(reference)
    np.testing.assert_allclose(np.asarray(state), reference.full(), rtol=0, atol=1e-14)


def test_kernel_reads_the_lower_triangle_as_the_hermitian_solver_of_qutip() -> None:
    """A matrix that is Hermitian to 1e-13 gets the eigenvalues of QuTiP, from the lower triangle."""
    matrix = np.array([[1.0, 2.0 + 1e-13], [2.0, 3.0]], dtype=complex)
    kernel = ArrayAlgebra()
    np.testing.assert_array_equal(kernel.eigenenergies(kernel.from_array(matrix)), qutip.Qobj(matrix).eigenenergies())
    lower = np.array([[1.0, 2.0], [2.0, 3.0]])
    np.testing.assert_array_equal(kernel.eigensystem_data(kernel.from_array(matrix)).eigenvalues,
                                  np.linalg.eigvalsh(lower))


def test_operator_product_never_gives_another_operator(algebras) -> None:
    """dag(a) * a is the number operator on QuTiP, and the kernel raises where a plain array gives zero."""
    number = np.diag(np.arange(4.0))
    lowering = qutip.destroy(4)
    np.testing.assert_allclose((lowering.dag() * lowering).full(), number, atol=ATOL)
    plain = lowering.full()
    assert not (plain.conj().T * plain).any()
    for label in ("kernel", "dense kernel"):
        kernel = algebras[label]
        with pytest.raises(TypeError, match="a @ b"):
            kernel.dag(kernel.destroy(4)) * kernel.destroy(4)
        np.testing.assert_allclose(kernel.to_array(kernel.dag(kernel.destroy(4)) @ kernel.destroy(4)), number,
                                   atol=ATOL)


def test_coupling_callback_converts_to_the_same_interaction_on_each_solver(algebras) -> None:
    """The callback combines kernel operators. Both conversions agree with the interaction built in QuTiP."""
    from quchip import Coupling, DuffingTransmon, Resonator

    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    coupling = Coupling(q, r, g=0.02, interaction=lambda a, b, bk: (
        bk.tensor(bk.dag(a.lowering_operator()), b.lowering_operator())
        + bk.tensor(a.lowering_operator(), bk.dag(b.lowering_operator()))
        + 0.5 * bk.tensor(a.number_operator(), b.number_operator()) @ bk.tensor(a.number_operator(), b.identity())
    ))
    a, b = qutip.destroy(3), qutip.destroy(4)
    expected = 0.02 * (qutip.tensor(a.dag(), b) + qutip.tensor(a, b.dag())
                       + 0.5 * qutip.tensor(a.dag() @ a, b.dag() @ b) @ qutip.tensor(a.dag() @ a, qutip.qeye(4)))
    operator = coupling.interaction_hamiltonian()
    for label in ("qutip", "dynamiqs"):
        solver = algebras[label]
        native = solver.native_operator(operator)
        np.testing.assert_allclose(solver.to_array(native), expected.full(), rtol=0, atol=ATOL, err_msg=label)
        assert _structure(native) == ((3, 4), (12, 12)), label


def test_default_backend_is_shared() -> None:
    """The default is the shared instance that backend="qutip" names."""
    from quchip import Chip
    from quchip.backend import coerce_backend, get_default_backend, reset_default_backend

    default = get_default_backend()
    assert default is coerce_backend("qutip")
    assert Chip([], backend="qutip").backend is default and Chip([]).backend is default
    reset_default_backend()
    assert get_default_backend() is default
