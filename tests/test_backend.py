"""Tests for Backend protocol and QuTiPBackend implementation."""

from __future__ import annotations

import warnings

import numpy as np
import numpy.testing as npt
import pytest

from quchip.backend import compute_two_body_permutation
from quchip.backend.qutip import QuTiPBackend


pytestmark = pytest.mark.unit


class TestEmbedSingleBody:
    """Single-body operator embedding into composite Hilbert space."""

    def test_embed_trace_device_0(self, backend: QuTiPBackend) -> None:
        """embed(number(3), 0, [3, 5]) has trace = (0+1+2)×5 = 15."""
        op = backend.embed(backend.number(3), 0, [3, 5])
        assert op.shape == (15, 15)
        npt.assert_allclose(op.tr(), 15.0, atol=1e-10)

    def test_embed_trace_device_1(self, backend: QuTiPBackend) -> None:
        """embed(number(5), 1, [3, 5]) has trace = (0+1+2+3+4)×3 = 30."""
        op = backend.embed(backend.number(5), 1, [3, 5])
        assert op.shape == (15, 15)
        npt.assert_allclose(op.tr(), 30.0, atol=1e-10)


class TestEmbedTwoBody:
    """Two-body operator embedding, including reorder/permute logic."""

    def test_embed_two_body_adjacent(self, backend: QuTiPBackend) -> None:
        """In a 2-device system, adjacent embedding is just the operator itself."""
        a3 = backend.destroy(3)
        c5 = backend.create(5)
        op_ab = backend.tensor(a3, c5)
        embedded = backend.embed_two_body(op_ab, 0, 1, [3, 5])
        npt.assert_allclose(embedded.full(), op_ab.full(), atol=1e-12)

    def test_embed_two_body_non_adjacent(self, backend: QuTiPBackend) -> None:
        """3-device system [3, 4, 5], devices 0 and 2: correct placement."""
        dims = [3, 4, 5]
        a3 = backend.destroy(3)
        c5 = backend.create(5)
        op_02 = backend.tensor(a3, c5)  # acts on devices 0 ⊗ 2
        embedded = backend.embed_two_body(op_02, 0, 2, dims)

        total = 3 * 4 * 5
        assert embedded.shape == (total, total)

        # a|1> = |0>, c†|0> = |1>, so embedded maps |1,0,0> to |0,0,1> with unit amplitude.
        b = backend
        psi_in = b.tensor_states(b.basis(3, 1), b.basis(4, 0), b.basis(5, 0))
        psi_out = b.tensor_states(b.basis(3, 0), b.basis(4, 0), b.basis(5, 1))
        bra_out = psi_out.dag()
        mel = bra_out * embedded * psi_in
        val = mel.full()[0, 0] if hasattr(mel, "full") else complex(mel)
        npt.assert_allclose(val, 1.0, atol=1e-12)

    def test_embed_two_body_reversed_indices(self, backend: QuTiPBackend) -> None:
        """Reversed indices (index_a > index_b) SWAP-permute to match the natural-order embedding."""
        dims = [3, 5]
        a3 = backend.destroy(3)
        c5 = backend.create(5)
        op_ba = backend.tensor(c5, a3)  # device_b(5) ⊗ device_a(3)
        embedded_reversed = backend.embed_two_body(op_ba, 1, 0, dims)

        op_ab = backend.tensor(a3, c5)  # device_a(3) ⊗ device_b(5), natural order
        embedded_natural = backend.embed_two_body(op_ab, 0, 1, dims)

        npt.assert_allclose(embedded_reversed.full(), embedded_natural.full(), atol=1e-12)

    def test_embed_two_body_three_devices_adjacent(self, backend: QuTiPBackend) -> None:
        """3-device system, adjacent pair (1, 2): identity on device 0."""
        dims = [2, 3, 4]
        n3 = backend.number(3)
        n4 = backend.number(4)
        op_12 = backend.tensor(n3, n4)
        embedded = backend.embed_two_body(op_12, 1, 2, dims)
        total = 2 * 3 * 4
        assert embedded.shape == (total, total)
        # Trace = tr(I₂) × tr(n₃) × tr(n₄) = 2 × (0+1+2) × (0+1+2+3) = 2×3×6 = 36
        npt.assert_allclose(embedded.tr(), 36.0, atol=1e-10)


class TestEmbedErrors:
    """Error handling for embedding methods."""

    def test_embed_dimension_mismatch_raises(self, backend: QuTiPBackend) -> None:
        """embed raises ValueError when operator size mismatches dims."""
        op = backend.number(3)
        with pytest.raises(ValueError, match="dimension"):
            backend.embed(op, 0, [5, 5])  # op is 3×3, but dims[0]=5

    def test_embed_index_out_of_range_raises(self, backend: QuTiPBackend) -> None:
        """embed raises ValueError for out-of-range device_index."""
        op = backend.number(3)
        with pytest.raises(ValueError, match="out of range"):
            backend.embed(op, 2, [3, 5])  # only 2 devices, index 2 invalid

    def test_embed_two_body_same_index_raises(self, backend: QuTiPBackend) -> None:
        """embed_two_body raises ValueError when index_a == index_b."""
        op = backend.tensor(backend.number(3), backend.number(3))
        with pytest.raises(ValueError, match="different"):
            backend.embed_two_body(op, 0, 0, [3, 3])

    def test_embed_two_body_index_out_of_range_raises(self, backend: QuTiPBackend) -> None:
        """embed_two_body raises ValueError for out-of-range index."""
        op = backend.tensor(backend.number(3), backend.number(5))
        with pytest.raises(ValueError, match="out of range"):
            backend.embed_two_body(op, 0, 3, [3, 5, 4])


class TestDeprecatedNames:
    """Names that quchip 0.7.0 removes warn and keep their results until then."""

    def test_compute_two_body_permutation_warns_and_returns_the_permutations(self) -> None:
        """compute_two_body_permutation warns with its removal release and returns (order, inverse)."""
        with pytest.warns(DeprecationWarning, match=r"compute_two_body_permutation.*no replacement.*quchip 0\.7\.0"):
            reorder, inverse = compute_two_body_permutation(1, 3, [2, 3, 4, 5])
        assert reorder == [1, 3, 0, 2]
        # inverse[old_pos] = new_pos: 0->2, 1->0, 2->3, 3->1
        assert inverse == [2, 0, 3, 1]

    def test_backend_eigenstates_warns_and_matches_eigensystem_data(self, backend: QuTiPBackend) -> None:
        """Backend.eigenstates warns, names eigensystem_data, and returns that result's values and states."""
        op = backend.number(3) + backend.destroy(3) + backend.create(3)
        with pytest.warns(DeprecationWarning, match=r"Backend\.eigenstates\(\).*eigensystem_data\(\).*quchip 0\.7\.0"):
            values, states = backend.eigenstates(op)
        data = backend.eigensystem_data(op)
        npt.assert_allclose(values, data.eigenvalues, atol=1e-14)
        for state, reference in zip(states, data.eigenstates, strict=True):
            npt.assert_allclose(backend.to_array(state), backend.to_array(reference), atol=1e-14)

    def test_backend_ptrace_over_time_warns_and_matches_ptrace(self, backend: QuTiPBackend) -> None:
        """Backend.ptrace_over_time warns, names ptrace, and returns the partial trace of each saved state."""
        dims = [2, 3]
        product = backend.tensor_states(backend.basis(2, 0), backend.basis(3, 1))
        bell = (backend.tensor_states(backend.basis(2, 0), backend.basis(3, 0))
                + backend.tensor_states(backend.basis(2, 1), backend.basis(3, 2))) / np.sqrt(2.0)
        with pytest.warns(DeprecationWarning, match=r"ptrace_over_time\(\).*Backend\.ptrace\(\).*quchip 0\.7\.0"):
            reduced = backend.ptrace_over_time(backend.stack_states([product, bell]), 1, dims)
        for row, state in zip(reduced, (product, bell), strict=True):
            npt.assert_allclose(row, backend.to_array(backend.ptrace(state, 1, dims)), atol=1e-14)


class TestCoerceOperator:
    """Array-like operands coerce to native form at composition entry points."""

    def test_coerce_operator_passthrough_for_native(self, backend: QuTiPBackend) -> None:
        """A Qobj passes through coerce_operator unchanged (same object)."""
        op = backend.destroy(3)
        assert backend.coerce_operator(op) is op

    def test_tensor_accepts_array_like_operand(self, backend: QuTiPBackend) -> None:
        """tensor(ndarray, Qobj) equals tensor(Qobj, Qobj) of the same matrices."""
        n_arr = np.diag(np.arange(3.0))  # number operator as a plain array
        a = backend.destroy(4)
        mixed = backend.tensor(n_arr, a + backend.dag(a))
        native = backend.tensor(backend.coerce_operator(n_arr), a + backend.dag(a))
        npt.assert_allclose(
            np.asarray(backend.to_array(mixed)), np.asarray(backend.to_array(native)), atol=1e-14
        )
        expected = np.kron(n_arr, np.asarray(backend.to_array(a)) + np.asarray(backend.to_array(a)).conj().T)
        npt.assert_allclose(np.asarray(backend.to_array(mixed)), expected, atol=1e-14)

    def test_dag_accepts_array_like(self, backend: QuTiPBackend) -> None:
        """dag(ndarray) returns the conjugate transpose as a native operator."""
        m = np.array([[0.0, 1.0 + 2.0j], [0.0, 0.0]])
        d = backend.dag(m)
        npt.assert_allclose(np.asarray(backend.to_array(d)), m.conj().T, atol=1e-14)


class TestExpectationsOverTime:
    """Expectation values over a stack of saved states."""

    def test_a_csr_operator_gives_the_dense_expectations(self, backend: QuTiPBackend) -> None:
        """A CSR operator and its dense form give the same values on kets and density matrices."""
        from qutip import Qobj
        from scipy import sparse

        rng = np.random.default_rng(1)
        matrix = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
        matrix[np.abs(matrix) < 1.0] = 0.0
        kets = rng.normal(size=(4, 6, 1)) + 1j * rng.normal(size=(4, 6, 1))
        densities = kets @ kets.conj().transpose(0, 2, 1)
        expected = {"kets": np.einsum("ti,ij,tj->t", kets[..., 0].conj(), matrix, kets[..., 0]),
                    "densities": np.einsum("tij,ji->t", densities, matrix)}
        for name, stacked in (("kets", kets), ("densities", densities)):
            for op in (Qobj(sparse.csr_matrix(matrix), dtype="CSR"), Qobj(matrix, dtype="Dense")):
                npt.assert_allclose(backend.expect_over_time(op, stacked), expected[name], rtol=1e-13)


class TestSuperoperatorMemory:
    """QuTiP keeps structurally sparse operators sparse and refuses Liouvillians that cannot fit."""

    def test_mostly_zero_dense_payloads_are_stored_sparse(self) -> None:
        """Dense payloads at most a quarter nonzero become CSR without changing their values."""
        from quchip.engine.ir import CanonicalOperator

        def stored(values: np.ndarray) -> object:
            canonical = CanonicalOperator.from_dense(values, dims=(4,), basis="fock", subsystem_labels=("0",))
            return QuTiPBackend._canonical_to_qobj(canonical)

        sparse_values = np.zeros((4, 4), dtype=complex)
        sparse_values[0, 1] = 2.0
        sparse, dense = stored(sparse_values), stored(np.ones((4, 4), dtype=complex))
        assert type(sparse.data).__name__ == "CSR"
        assert type(dense.data).__name__ == "Dense"
        npt.assert_array_equal(sparse.full(), sparse_values)

    def test_estimate_counts_dense_copies_and_sparse_entries(self) -> None:
        """The peak estimate counts dense copies per Hamiltonian part and sparse entries otherwise."""
        import qutip

        from quchip.backend.qutip import _superoperator_peak_bytes

        dense_h = qutip.Qobj(np.ones((5, 5)), dtype="Dense")
        drives = [qutip.Qobj(np.eye(5, k=k), dtype="Dense") for k in (1, 2)]
        evolving = qutip.QobjEvo([dense_h, [drives[0], lambda t: np.cos(t)], [drives[1], lambda t: np.sin(t)]])
        assert _superoperator_peak_bytes(dense_h, [qutip.destroy(5)]) == 6 * 16 * 5**4
        assert _superoperator_peak_bytes(evolving, [qutip.destroy(5)]) == (6 + 2 * 4) * 16 * 5**4
        assert _superoperator_peak_bytes(qutip.num(30), [qutip.destroy(30)]) < 16 * 30**4

    @pytest.mark.parametrize("tiny", [0.0, 1e-9], ids=["local-loss", "tiny-entries"])
    def test_sparse_estimate_follows_the_entries_qutip_stores(self, tiny: float) -> None:
        """The sparse estimate stays within a small factor above the assembled Liouvillian.

        Local loss keeps c†c diagonal, and QuTiP drops products below its
        tidy-up tolerance, so tiny entries store no pairs among themselves.
        """
        import qutip

        from quchip.backend.qutip import _superoperator_peak_bytes

        dims = (4, 4, 4)
        modes = [
            qutip.tensor(*[qutip.destroy(d) if index == k else qutip.qeye(d) for index, d in enumerate(dims)])
            for k in range(len(dims))
        ]
        hamiltonian = sum(mode.dag() * mode for mode in modes) + 0.01 * (
            modes[0].dag() * modes[1] + modes[1].dag() * modes[0]
        )
        noise = qutip.Qobj(np.random.default_rng(7).normal(size=(64, 64)), dims=modes[0].dims)
        jumps = [(np.sqrt(0.01) * mode + tiny * noise).to("CSR") for mode in modes]

        entry_bytes = 16 + np.dtype(qutip.core.data.base.idxint_dtype).itemsize
        stored = qutip.liouvillian(hamiltonian, jumps).data_as("csr_matrix").nnz * entry_bytes
        assert stored <= _superoperator_peak_bytes(hamiltonian.to("CSR"), jumps) <= 6 * stored

    def test_mesolve_uses_matrix_form_when_the_liouvillian_cannot_fit(
        self, backend: QuTiPBackend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without memory for the Liouvillian, mesolve warns, uses matrix_form, and matches the Liouvillian solve."""
        import qutip

        from quchip import AutoChoiceWarning
        from quchip.utils import memory as _memory

        hamiltonian = qutip.Qobj(np.ones((12, 12)), dtype="Dense")
        args = (hamiltonian, qutip.basis(12, 0), np.linspace(0.0, 1.0, 5))
        reference = backend.mesolve(*args, c_ops=[qutip.destroy(12)])
        monkeypatch.setattr(_memory, "available_memory_bytes", lambda: 10**6)
        with pytest.warns(AutoChoiceWarning, match="matrix_form"):
            fallback = backend.mesolve(*args, c_ops=[qutip.destroy(12)])
        for expected, found in zip(reference.states, fallback.states):
            npt.assert_allclose(found.full(), expected.full(), rtol=0, atol=1e-6)
        with warnings.catch_warnings():
            warnings.simplefilter("error", AutoChoiceWarning)
            backend.mesolve(*args, c_ops=[qutip.destroy(12)], options={"matrix_form": True})

    def test_mesolve_matches_qutip_for_driven_lossy_hamiltonians(self, backend: QuTiPBackend) -> None:
        """A driven lossy mode evolves as under QuTiP's own Liouvillian, with or without the drive's partner."""
        import qutip

        mode = qutip.destroy(5)
        drive = qutip.coefficient(lambda t: 0.3 * np.exp(-0.7j * t))
        hermitian = qutip.QobjEvo([0.2 * mode.dag() * mode, [mode, drive], [mode.dag(), drive.conj()]])
        one_sided = qutip.QobjEvo([0.2 * mode.dag() * mode, [mode.dag(), drive]])
        mixed = 0.7 * qutip.ket2dm(qutip.basis(5, 0)) + 0.3 * qutip.ket2dm(qutip.basis(5, 2))
        coherence = qutip.basis(5, 0) * qutip.basis(5, 1).dag()
        for method in ("vern9", "adams"):
            options = {"method": method, "rtol": 1e-10, "atol": 1e-12}
            for hamiltonian in (hermitian, one_sided):
                for state in (qutip.basis(5, 0), mixed, coherence):
                    expected = qutip.mesolve(hamiltonian, state, [0.0, 5.0], c_ops=[0.1 * mode],
                                             options=options).final_state
                    result = backend.mesolve(hamiltonian, state, [0.0, 5.0], c_ops=[0.1 * mode], options=options)
                    npt.assert_allclose(result.final_state.full(), expected.full(), atol=1e-9)

    def test_packed_hermitian_mesolve_matches_the_full_liouvillian(self, backend: QuTiPBackend) -> None:
        """Integrating the upper triangle of a Hermitian state reproduces every saved state and expectation."""
        import qutip
        from qutip.solver.mesolve import MESolver

        from quchip.backend.qutip import _HermitianMESolver, _lindblad_generator

        a, b = qutip.tensor(qutip.destroy(8), qutip.qeye(6)), qutip.tensor(qutip.qeye(8), qutip.destroy(6))
        drive = qutip.coefficient(lambda t: 0.4 * np.exp(1.3j * t) * np.sin(0.5 * t))
        hamiltonian = qutip.QobjEvo([0.3 * a.dag() * a + 0.05 * (a.dag() * b + b.dag() * a),
                                     [a, drive], [a.dag(), drive.conj()]])
        collapse = [0.2 * a, 0.1 * b, 0.05 * a.dag() * a]
        tlist = np.linspace(0.0, 4.0, 9)
        state = qutip.ket2dm((qutip.tensor(qutip.basis(8, 1), qutip.basis(6, 0))
                              + 1j * qutip.tensor(qutip.basis(8, 0), qutip.basis(6, 2))).unit())
        e_ops = [a.dag() * a, b.dag() * b, a + a.dag()]
        options = {"method": "vern9", "rtol": 1e-11, "atol": 1e-13, "store_states": True}
        generator, constant = _lindblad_generator(hamiltonian, collapse, tlist)
        packed = _HermitianMESolver(generator, constant, options=options).run(state, tlist, e_ops=e_ops)
        generator, constant = _lindblad_generator(hamiltonian, collapse, tlist)
        full = MESolver(generator, [constant], options=options).run(state, tlist, e_ops=e_ops)
        for ours, reference in zip(packed.states, full.states, strict=True):
            assert ours.isherm
            npt.assert_allclose(ours.full(), reference.full(), atol=1e-10)
        npt.assert_allclose(np.asarray(packed.expect), np.asarray(full.expect), atol=1e-10)

        for method in ("vern9", "adams"):
            options = {"method": method, "rtol": 1e-10, "atol": 1e-12}
            expected = qutip.mesolve(hamiltonian, state, tlist, c_ops=collapse, options=options).final_state
            result = backend.mesolve(hamiltonian, state, tlist, c_ops=collapse, options=options)
            npt.assert_allclose(result.final_state.full(), expected.full(), atol=1e-8)

    def test_threaded_packed_product_reproduces_one_thread(
        self, backend: QuTiPBackend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Splitting the packed product's rows over threads leaves the solution bit-for-bit unchanged."""
        import qutip

        from quchip.backend import qutip as qutip_backend

        a, b = qutip.tensor(qutip.destroy(8), qutip.qeye(6)), qutip.tensor(qutip.qeye(8), qutip.destroy(6))
        drive = qutip.coefficient(lambda t: 0.4 * np.exp(1.3j * t) * np.sin(0.5 * t))
        hamiltonian = qutip.QobjEvo([0.3 * a.dag() * a + 0.05 * (a.dag() * b + b.dag() * a),
                                     [a, drive], [a.dag(), drive.conj()]])
        collapse = [0.2 * a, 0.1 * b]
        state = qutip.ket2dm(qutip.tensor(qutip.basis(8, 1), qutip.basis(6, 0)))
        monkeypatch.setattr(qutip_backend, "_THREADED_PRODUCT_MIN_NNZ", 0)
        final = {}
        for threads in ("1", "3"):
            monkeypatch.setenv("QUCHIP_NUM_THREADS", threads)
            result = backend.mesolve(hamiltonian, state, [0.0, 3.0], c_ops=collapse, options={"method": "vern9"})
            final[threads] = result.final_state.full()
        assert np.array_equal(final["1"], final["3"])

    def test_packed_product_threads_follow_settings_and_worker_processes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """QUCHIP_NUM_THREADS wins, then one thread in a child process, then OMP_NUM_THREADS."""
        from quchip.backend import qutip as qutip_backend

        monkeypatch.delenv("QUCHIP_NUM_THREADS", raising=False)
        monkeypatch.setenv("OMP_NUM_THREADS", "2")
        assert qutip_backend._product_threads() == 2
        monkeypatch.setenv("QUCHIP_NUM_THREADS", "3")
        assert qutip_backend._product_threads() == 3
        monkeypatch.setattr(qutip_backend.multiprocessing, "parent_process", lambda: object())
        assert qutip_backend._product_threads() == 3
        monkeypatch.delenv("QUCHIP_NUM_THREADS")
        assert qutip_backend._product_threads() == 1
