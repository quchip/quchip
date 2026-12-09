"""The operator algebra that resolution and statics need, with no solver.

:class:`OperatorAlgebra` builds operators and states, combines them, converts them
to and from :class:`~quchip.algebra.canonical.CanonicalOperator` and
diagonalizes a Hermitian operator. The array kernel
(:class:`~quchip.algebra.array.ArrayAlgebra`) implements it in the core. A
solver backend (:class:`~quchip.backend.protocol.Backend`) extends it with the
solves.

Unit convention
---------------
An algebra never rescales. Every frequency that reaches it is ordinary (not
angular) GHz, with time in ns, unless the caller built an angular operator.

Aliases
-------
``Operator`` and ``State`` are both ``typing.Any``. Each algebra binds them to
its native type: :class:`~quchip.algebra.array.ArrayOperator` for the kernel,
``qutip.Qobj`` for QuTiP and ``dynamiqs.QArray`` for dynamiqs.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np
import scipy.linalg

from quchip.algebra.canonical import CanonicalOperator
from quchip.algebra.containers import EigensystemData
from quchip.algebra.dims import normalize_dims_from_list

Operator = Any
State = Any


def is_unit(coefficient: Any) -> bool:
    """True for a Python ``1``, which leaves an operator unscaled in a linear combination."""
    return type(coefficient) in (int, float) and coefficient == 1


class OperatorAlgebra(ABC):
    r"""Operators and states of a tensor-product space, and their eigensystems.

    An algebra has two surfaces:

    * Operator algebra: ``destroy``/``create``/``number``/``identity``,
      ``tensor``, ``embed``, ``dag``, ``matmul``, the conversion to and from
      :class:`~quchip.algebra.canonical.CanonicalOperator`, and the eigensystem
      of a Hermitian operator. A native operator supports ``+``, ``-``, ``@``
      and a scalar factor, so the algebra has no ``scale``/``add`` wrappers.
    * State algebra: ``basis``/``coherent``, ``overlap``, ``ptrace``, ``expect``,
      and the conversion between a ket and its density matrix.

    The NumPy-based defaults are correct for every algebra. A subclass
    overrides them only where it can do better.

    For operator and circuit-QED conventions, see Blais et al.,
    `Rev. Mod. Phys. 93, 025005 (2021) <https://doi.org/10.1103/RevModPhys.93.025005>`_.
    """

    # ------------------------------------------------------------------
    # Array and scalar surface
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def array_module(self) -> Any:
        """Return the array module used by backend-aware numeric code.

        Returns ``numpy`` for CPU-only backends and ``jax.numpy`` for
        JAX-traceable backends. Engine code that must stay differentiable
        (signal evaluation, frame assembly) routes array operations through
        this module, so the dynamiqs backend stays JAX-traceable end to end.
        """
        ...

    @abstractmethod
    def to_array(self, op: Operator) -> Any:
        r"""Return a dense array (native to :attr:`array_module`) for *op*.

        Parameters
        ----------
        op : Operator
            Backend-native operator.
        """
        ...

    def overlap(self, a: State, b: State) -> complex:
        r"""Return the scalar inner product ⟨a|b⟩ for two kets.

        Parameters
        ----------
        a, b : State
            Kets in the same Hilbert space, where the first is conjugated.
        """
        a_arr = np.asarray(self.to_array(a), dtype=complex)
        b_arr = np.asarray(self.to_array(b), dtype=complex)
        return complex(np.conj(a_arr).T @ b_arr)

    def norm(self, state_or_op: State | Operator) -> Any:
        r"""Return the Frobenius / ℓ²-norm of a state or operator.

        A concrete ``float`` for CPU-only backends. A JAX-traceable backend can
        return a native 0-d array instead, so a traced amplitude stays
        differentiable. A caller that needs a concrete value passes the result
        through :func:`~quchip.utils.jax_utils.maybe_concrete_scalar`.

        Parameters
        ----------
        state_or_op : State or Operator
            Ket or matrix whose Euclidean/Frobenius norm is required.
        """
        arr = np.asarray(self.to_array(state_or_op), dtype=complex)
        return float(np.linalg.norm(arr))

    def is_native_state(self, state: Any) -> bool:
        r"""Return whether *state* is already represented by this backend.

        Parameters
        ----------
        state : State
            Ket or density matrix to inspect or convert.
        """
        return False

    def trace(self, op: Operator) -> complex:
        r"""Return the scalar trace ``Tr(op)``.

        Parameters
        ----------
        op : Operator
            Backend-native operator.
        """
        arr = np.asarray(self.to_array(op), dtype=complex)
        return complex(np.trace(arr))

    # ------------------------------------------------------------------
    # Single-mode operator factories, in the Fock basis by default
    # ------------------------------------------------------------------

    def _single_mode(self, data: np.ndarray) -> Operator:
        """Wrap a dense ``n × n`` Fock-basis matrix as a native operator.

        Concrete backends route through :meth:`from_canonical_operator` so
        they can choose the optimal native layout (dense, DIA, CSR).
        """
        n = data.shape[0]
        return self.from_canonical_operator(
            CanonicalOperator.from_dense(data, dims=(n,), basis="fock", subsystem_labels=("0",))
        )

    def eager_operators(self) -> Any:
        """Return a context manager for operator construction during JAX compile-time evaluation.

        The default implementation leaves backend state unchanged.
        """
        from contextlib import nullcontext

        return nullcontext()

    def destroy(self, n: int) -> Operator:
        r"""Build the annihilation operator :math:`\hat a` for an *n*-level Fock space.

        Parameters
        ----------
        n : int
            Positive Hilbert-space dimension. Number states go from 0 to n - 1.

        """
        data = np.zeros((n, n), dtype=complex)
        for k in range(1, n):
            data[k - 1, k] = np.sqrt(k)
        return self._single_mode(data)

    def create(self, n: int) -> Operator:
        r"""Build the creation operator :math:`\hat a^\dagger` for an *n*-level Fock space.

        Parameters
        ----------
        n : int
            Positive Hilbert-space dimension. Number states go from 0 to n - 1.

        """
        data = np.zeros((n, n), dtype=complex)
        for k in range(1, n):
            data[k, k - 1] = np.sqrt(k)
        return self._single_mode(data)

    def number(self, n: int) -> Operator:
        r"""Build the number operator :math:`\hat n = \hat a^\dagger \hat a`.

        Parameters
        ----------
        n : int
            Positive Hilbert-space dimension. Number states go from 0 to n - 1.

        """
        return self._single_mode(np.diag(np.arange(n, dtype=complex)))

    def identity(self, n: int) -> Operator:
        r"""Build the identity operator for an *n*-level space.

        Parameters
        ----------
        n : int
            Positive Hilbert-space dimension. Number states go from 0 to n - 1.

        """
        return self._single_mode(np.eye(n, dtype=complex))

    def from_array(self, data: Any, dims: list[list[int]] | None = None) -> Operator:
        r"""Construct a native operator from a dense matrix.

        *dims* accepts quchip's row/col layout (``[[row_dims], [col_dims]]``)
        or a flat list. ``None`` means a single subsystem of size
        ``data.shape[0]``.

        Parameters
        ----------
        data : array_like
            Dense matrix in the requested tensor-product basis.
        dims : list or None, default None
            Subsystem dimensions, flat or [[row_dims], [column_dims]]. None treats the row space as one subsystem.
        """
        arr = np.asarray(data, dtype=complex)
        dim_tuple = normalize_dims_from_list(dims, arr.shape[0])
        labels = tuple(str(i) for i in range(len(dim_tuple)))
        return self.from_canonical_operator(
            CanonicalOperator.from_dense(arr, dims=dim_tuple, basis="fock", subsystem_labels=labels)
        )

    def diag(self, values: Any, dims: list[list[int]] | None = None) -> Operator:
        r"""Construct a backend-native diagonal operator from main-diagonal *values*.

        A backend with sparse layouts (for example, dynamiqs sparse-DIA) should
        return its sparse representation so that element-wise composition with
        other diagonal operators stays sparse. The default builds a dense
        ``np.diag`` and then calls :meth:`from_array`.

        Parameters
        ----------
        values : array_like
            Main-diagonal entries, flattened in input order.
        dims : list or None, default None
            Subsystem dimensions as in from_array. None uses one subsystem.
        """
        arr = np.asarray(values).reshape(-1)
        dim_tuple = normalize_dims_from_list(dims, arr.shape[0])
        labels = tuple(str(i) for i in range(len(dim_tuple)))
        return self.from_canonical_operator(
            CanonicalOperator.from_dia(
                arr.astype(complex)[None, :],
                np.array([0], dtype=int),
                shape=(arr.shape[0], arr.shape[0]),
                dims=dim_tuple,
                basis="fock",
                subsystem_labels=labels,
            )
        )

    def compact_operator(self, rows: Any, columns: Any, values: Any, size: int) -> Operator:
        r"""Construct an operator on ``size`` compact excitation states from its entries.

        Repeated entries add. Each backend chooses the storage. The default
        stores a dense matrix, which keeps traced values traced, and raises
        :class:`MemoryError` before it allocates one that cannot fit.

        Parameters
        ----------
        rows, columns : array_like of int
            Row and column index of each entry.
        values : array_like
            Value of each entry.
        size : int
            Number of compact states.
        """
        from quchip.utils.jax_utils import concrete_array_module
        from quchip.utils.memory import dense_bytes, require_memory

        require_memory(dense_bytes(size, size, copies=2), task=f"A dense compact operator (dimension {size})",
                       remedy="Reduce the model, the initial excitation support, or an excitation cutoff's max_total.")
        xp = concrete_array_module(values)
        result = xp.zeros((size, size), dtype=complex)
        if xp is np:
            np.add.at(result, (rows, columns), values)
        else:
            result = result.at[rows, columns].add(values)
        return self.from_array(result, dims=[[size], [size]])

    def compact_operators_fit(self, size: int, count: int) -> bool:
        r"""Return whether ``count`` compact operators on ``size`` states fit in the available memory.

        The default stores each as a dense matrix, as :meth:`compact_operator` does.

        Parameters
        ----------
        size : int
            Number of compact states.
        count : int
            Number of operators that exist at the same time.
        """
        from quchip.utils.memory import dense_bytes, fits_memory

        return fits_memory(dense_bytes(size, size, copies=count))

    @abstractmethod
    def to_canonical_operator(self, op: Operator) -> "CanonicalOperator":
        r"""Serialize a native operator into the backend-agnostic canonical IR.

        Parameters
        ----------
        op : Operator
            Backend-native operator.
        """
        ...

    @abstractmethod
    def from_canonical_operator(self, canonical: "CanonicalOperator") -> Operator:
        r"""Reconstruct a native operator from the canonical IR operator.

        Parameters
        ----------
        canonical : CanonicalOperator
            Backend-neutral matrix with its tensor dimensions and basis metadata.
        """
        ...

    # ------------------------------------------------------------------
    # Operator algebra
    # ------------------------------------------------------------------

    def coerce_operator(self, op: Operator) -> Operator:
        r"""Coerce an array-like local operator into backend-native form.

        Mirrors ``Backend.coerce_state`` for operators. Device-side accessors for
        physical coupling (for example,
        :meth:`~quchip.devices.protocols.ChargeCoupled.charge_coupling_operator`)
        return dense, trace-safe arrays, not backend-native operators.
        Composition entry points (:meth:`tensor`, :meth:`dag`) send their
        operands through this hook, so both forms compose freely. A backend whose
        native operators are already arrays overrides this method with a
        trace-safe passthrough.

        Parameters
        ----------
        op : Operator
            Backend-native operator.
        """
        return self.from_array(self.to_array(op))

    def dag(self, op: Operator) -> Operator:
        r"""Return the Hermitian conjugate ``op†``.

        Parameters
        ----------
        op : Operator
            Backend-native operator.
        """
        arr = np.asarray(self.to_array(op), dtype=complex)
        return self.from_array(np.conj(arr).T)

    def matmul(self, a: Operator, b: Operator) -> Operator:
        r"""Return the matrix product ``a @ b``.

        Parameters
        ----------
        a, b : Operator
            Left and right matrix factors with compatible dimensions.
        """
        return a @ b

    def linear_combination(self, terms: Sequence[tuple[Any, Operator]]) -> Operator:
        r"""Return ``Σᵢ cᵢ·Aᵢ``, adding the terms in order.

        A backend can accumulate concrete terms in its native layout, whereas
        this default uses operator arithmetic. A coefficient of exactly ``1``
        adds its operator unscaled.

        Parameters
        ----------
        terms : sequence of (scalar, Operator)
            At least one coefficient and operator pair on a common space.
        """
        total = None
        for coefficient, op in terms:
            term = op if is_unit(coefficient) else coefficient * op
            total = term if total is None else total + term
        if total is None:
            raise ValueError("linear_combination needs at least one term.")
        return total

    def eigenenergies(self, op: Operator) -> Any:
        r"""Return the ascending eigenvalues of a Hermitian operator.

        Parameters
        ----------
        op : Operator
            Hermitian operator to diagonalize.
        """
        dense = np.asarray(self.to_array(op), dtype=complex)
        return np.linalg.eigvalsh(dense)

    def eigensystem_data(self, op: Operator) -> EigensystemData:
        r"""Return ascending eigenvalues, stacked eigenvector matrix, and lazy eigenstates.

        Parameters
        ----------
        op : Operator
            Hermitian operator to diagonalize.
        """
        dense = np.asarray(self.to_array(op), dtype=complex)
        evals, evecs = np.linalg.eigh(dense)

        def build_states() -> list[Any]:
            return [self.from_array(evecs[:, idx:idx + 1]) for idx in range(evecs.shape[1])]

        return EigensystemData(
            eigenvalues=evals,
            eigenvector_matrix=evecs,
            _states_builder=build_states,
        )

    # ------------------------------------------------------------------
    # States
    # ------------------------------------------------------------------

    def expect(self, op: Operator, state: State) -> complex:
        r"""Return the expectation value ⟨state|op|state⟩ for a ket or a density matrix.

        Parameters
        ----------
        op : Operator
            Observable with the same tensor dimensions as state.
        state : State
            Ket or density matrix, not normalized by the method.
        """
        op_arr = np.asarray(self.to_array(op), dtype=complex)
        state_arr = np.asarray(self.to_array(state), dtype=complex)
        if state_arr.ndim == 2 and state_arr.shape[1] == 1:
            return complex(np.conj(state_arr).T @ op_arr @ state_arr)
        return complex(np.einsum("ij,ji->", op_arr, state_arr))

    def ptrace(self, state: State, keep: int | list[int], dims: list[int]) -> State:
        """Reduce a composite state onto subsystem(s) *keep* with a partial trace.

        Parameters
        ----------
        state
            Composite ket or density matrix over the subsystems in *dims*.
        keep
            Subsystem index (or indices) to keep. All other subsystems are traced out.
        dims
            Subsystem dimensions of the full composite space, in order.
        """
        if isinstance(keep, int):
            keep = [keep]
        state_arr = np.asarray(self.to_array(state), dtype=complex)
        n = len(dims)

        if state_arr.ndim == 2 and state_arr.shape[1] == 1:
            state_arr = state_arr @ np.conj(state_arr).T

        rho = state_arr.reshape(list(dims) + list(dims))
        for idx in reversed(sorted(set(range(n)) - set(keep))):
            rho = np.trace(rho, axis1=idx, axis2=idx + n)
            n -= 1

        kept_dim = int(np.prod([dims[k] for k in keep]))
        return self.from_array(rho.reshape(kept_dim, kept_dim))

    def permute_state(self, state: State, dims: Sequence[int], order: Sequence[int]) -> State:
        r"""Reorder the subsystems of a composite state.

        ``dims`` are the subsystem levels in *state*'s current tensor order.
        ``order`` follows the ``numpy.transpose`` convention, where
        ``order[i]`` is the subsystem index in the *current* order that becomes
        position ``i`` after the permutation, so
        ``order == list(range(len(dims)))`` is a no-op.

        Default, correct for all backends: densify, reshape to one axis per
        subsystem, ``transpose``, and reshape back. A ket reshapes/transposes
        once. A density matrix applies the same subsystem permutation to the
        row index group and to the column index group. Concrete backends can
        override this method with a native reorder (e.g. QuTiP's
        ``Qobj.permute``), which stays sparse-friendly and keeps the dims
        metadata.

        Every array operation goes through :attr:`array_module` (never bare
        ``numpy``), so a traced state stays traced end to end under the
        dynamiqs backend.

        Parameters
        ----------
        state : State
            Ket or density matrix in the current tensor order.
        dims : sequence of int
            Current subsystem dimensions.
        order : sequence of int
            Permutation of subsystem indices, listing their positions in the new order.
        """
        # `dims`/`order` are always concrete Python ints (subsystem structure,
        # never a physics parameter), so their product is computed with
        # `math.prod`, not with `array_module.prod`. If a shape value goes
        # through the array module, it becomes a tracer under `jit`, and the
        # next `reshape` fails.
        xp = self.array_module
        arr = xp.asarray(self.to_array(state), dtype=complex)
        dims = list(dims)
        is_ket = arr.ndim == 2 and arr.shape[1] == 1
        if is_ket:
            ket_axes = arr.reshape(dims)
            permuted_ket_axes = xp.transpose(ket_axes, order)
            return self.from_array(permuted_ket_axes.reshape(-1, 1))

        n_subsystems = len(dims)
        row_then_col_axes = arr.reshape(dims + dims)
        # The row axes take `order` directly; the column axes need the same
        # permutation, shifted by `n_subsystems` since they occupy the second
        # half of the reshaped axes.
        row_and_col_order = list(order) + [n_subsystems + i for i in order]
        permuted = xp.transpose(row_then_col_axes, row_and_col_order)
        total_dim = math.prod(dims)
        return self.from_array(permuted.reshape(total_dim, total_dim))

    # ------------------------------------------------------------------
    # Embedding and state factories
    # ------------------------------------------------------------------

    def embed(self, op: Operator, device_index: int, dims: Sequence[int]) -> Operator:
        """Embed a single-device operator at *device_index* into the full tensor space.

        Validation is shared, and the identity factors and tensor product go
        through the backend's :meth:`identity` / :meth:`tensor`, so each
        backend keeps its native-optimal layout.

        Parameters
        ----------
        op
            Single-device operator whose dimension matches ``dims[device_index]``.
        device_index
            Position of *op* in the tensor product.
        dims
            Subsystem dimensions of the full space, in order.
        """
        n_devices = len(dims)
        if device_index < 0 or device_index >= n_devices:
            raise ValueError(f"device_index {device_index} out of range for {n_devices} devices")
        if op.shape[0] != dims[device_index]:
            raise ValueError(
                f"Operator dimension {op.shape[0]} does not match dims[{device_index}] = {dims[device_index]}"
            )
        factors = [op if i == device_index else self.identity(d) for i, d in enumerate(dims)]
        return self.tensor(*factors)

    @abstractmethod
    def embed_two_body(
        self,
        op_ab: Operator,
        index_a: int,
        index_b: int,
        dims: Sequence[int],
    ) -> Operator:
        r"""Embed a two-body operator on devices *index_a* ⊗ *index_b* into the full space.

        Handles the subsystem SWAP when ``index_a > index_b`` and the
        identity-padding for non-adjacent devices. Backends with sparse layouts
        do not build the dense full matrix.

        Parameters
        ----------
        op_ab : Operator
            Two-subsystem operator, in index_a then index_b tensor order.
        index_a, index_b : int
            Distinct positions of the target subsystems in dims.
        dims : sequence of int
            Full tensor-product dimensions in chip order.
        """
        ...

    def basis(self, n: int, k: int) -> State:
        r"""Build the Fock basis ket :math:`|k\rangle` in an *n*-level space.

        Parameters
        ----------
        n : int
            Hilbert-space dimension.
        k : int
            Number-state index, satisfying 0 <= k < n.
        """
        vec = np.zeros((n, 1), dtype=complex)
        vec[k, 0] = 1.0
        return self.from_array(vec)

    def tensor_states(self, *states: State) -> State:
        r"""Return the tensor product of states (defaults to :meth:`tensor`).

        Parameters
        ----------
        *states : State
            Factors in tensor-product order.
        """
        return self.tensor(*states)

    def coherent(self, n: int, alpha: complex) -> State:
        r"""Build the coherent state :math:`|\alpha\rangle` of an *n*-level mode: the displacement of the vacuum.

        The state is :math:`\exp(\alpha a^\dagger - \alpha^* a)\,|0\rangle` with the
        *n*-level lowering operator, as the array kernel, ``qutip.coherent`` and
        ``dynamiqs.coherent`` build it. Its norm is 1 at every truncation, and it
        approaches the analytic series when *n* is far above :math:`|\alpha|^2`.

        Parameters
        ----------
        n : int
            Fock-space truncation.
        alpha : complex
            Dimensionless coherent-state amplitude. Its squared magnitude sets the untruncated mean occupation.
        """
        lowering = np.diag(np.sqrt(np.arange(1.0, n)), 1)
        amplitude = complex(alpha)
        displacement = scipy.linalg.expm(amplitude * lowering.T - amplitude.conjugate() * lowering)
        return self.from_array(np.ascontiguousarray(displacement[:, :1]))

    def state_to_dm(self, state: State) -> State:
        r"""Return a density matrix, or pass *state* through if *state* is already one.

        Parameters
        ----------
        state : State
            Ket or density matrix to inspect or convert.
        """
        if not self.is_ket(state):
            return state
        arr = np.asarray(self.to_array(state), dtype=complex).reshape(-1, 1)
        return self.from_array(arr @ np.conj(arr).T)

    def is_ket(self, state: State) -> bool:
        r"""Return whether *state* is a ket (flat or column vector) rather than a density matrix.

        Parameters
        ----------
        state : State
            Ket or density matrix to inspect or convert.
        """
        arr = np.asarray(self.to_array(state), dtype=complex)
        return arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1)

    def as_density_matrix(self, state: State) -> State:
        r"""Promote a ket to its density matrix, and pass a density matrix through unchanged.

        Parameters
        ----------
        state : State
            Ket or density matrix to inspect or convert.
        """
        return self.state_to_dm(state) if self.is_ket(state) else state

    @abstractmethod
    def tensor(self, *operators: Operator) -> Operator:
        r"""Return the tensor product of operators, and keep the subsystem dims metadata.

        Parameters
        ----------
        *operators : Operator
            Factors in tensor-product order.
        """
        ...
