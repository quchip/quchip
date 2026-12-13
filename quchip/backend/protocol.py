"""Backend protocol, with the solver-result containers imported from :mod:`quchip.backend.containers`.

quchip keeps the *physics description* separate from the *solver conversion*.
The engine (``quchip.engine``) emits structured IR (``EngineResult``,
``SolveProblem`` and ``SolveBatch``). This IR carries ordinary-GHz frequencies
and backend-free operator matrices (``CanonicalOperator``), which each backend
translates into the native form best suited to its solver. The single ``2π``
conversion occurs at the engine boundary, and backends never rescale.

References
----------
* Johansson, Nation, Nori, *QuTiP 2*, Comput. Phys. Commun. 183, 1760 (2012)
* Guilmin et al., *dynamiqs: an open-source Python library for GPU-accelerated
  and differentiable simulation of quantum systems* (2024)
* Bradbury et al., *JAX: composable transformations of Python+NumPy programs*
  (2018)
* Lindblad, Commun. Math. Phys. 48, 119 (1976)
* Breuer & Petruccione, *The Theory of Open Quantum Systems* (OUP, 2002)
"""

from __future__ import annotations

import math
import operator
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Iterator, Sequence

import numpy as np

from quchip.backend._response import coherence_response, linear_response
from quchip.backend.containers import (
    _DEFAULT_SOLVE_OPTIONS,
    DeferredBatch,
    PreparedHamiltonian,
    PreparedStationary,
    LinearResponseSolverResult,
    CoherenceResponseSolverResult,
    SolverResult,
    SteadyStateSolverResult,
)

if TYPE_CHECKING:
    from quchip.algebra.canonical import CanonicalOperator
    from quchip.algebra import Operator, State
    from quchip.engine.ir import CollapseTerm, EngineResult
    from quchip.utils.values import DeferredValue
    from quchip.dynamics.problems import SolveBatch, SolveProblem


class Backend(ABC):
    r"""Abstract base class that every quchip solver backend implements.

    The array kernel resolves the model. Each backend converts the supplied
    matrices, prepares and runs solves, and reads the resulting states.

    Solver Hamiltonians use angular frequencies, while public device parameters use
    ordinary GHz. For operator and circuit-QED conventions, see Blais et al.,
    `Rev. Mod. Phys. 93, 025005 (2021) <https://doi.org/10.1103/RevModPhys.93.025005>`_.
    """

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

    @abstractmethod
    def from_array(self, data: Any, dims: list[list[int]] | None = None) -> Operator:
        """Build a solver matrix from its entries and optional tensor dimensions."""

    @abstractmethod
    def from_canonical_operator(self, canonical: "CanonicalOperator") -> Operator:
        r"""Reconstruct a native operator from the canonical IR operator.

        Parameters
        ----------
        canonical : CanonicalOperator
            Backend-neutral matrix with its tensor dimensions and basis metadata.
        """
        ...

    @abstractmethod
    def expect(self, op: Operator, state: State) -> Any:
        """Return the expectation of an observable in a ket or density matrix."""

    @abstractmethod
    def ptrace(self, state: State, keep: int | list[int], dims: list[int]) -> State:
        """Trace out all subsystems except those in ``keep``."""

    @abstractmethod
    def tensor_states(self, *states: State) -> State:
        """Combine states of independent subsystems in tensor order."""

    @abstractmethod
    def state_to_dm(self, state: State) -> State:
        """Return a density matrix, promoting a ket if necessary."""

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
    # Batched-over-time extraction
    # ------------------------------------------------------------------
    #
    # A trajectory is ``T`` saved states. The user-facing extractors
    # (``population``, ``populations``, ``overlap``,
    # ``amplitude_array``) need one scalar/vector per save point. Doing that
    # with a Python loop over ``T`` single-state ``expect``/``ptrace`` calls
    # makes per-point dispatch the dominant cost on long ``tlist``s and
    # clean-``O(N)`` sweeps, rather than the matrix work itself. The methods
    # below collapse that loop into a single batched op over the leading
    # time axis.
    #
    # The native stacked form is the backend's own (a stacked ``QArray`` for
    # dynamiqs, a ``np.stack`` for QuTiP) so neither layout is forced on the
    # other. dynamiqs implementations stay ``jnp`` — storing/operating on one
    # stacked array is strictly more traceable than a Python list of
    # per-time tracers.

    def stack_states(self, states: Any) -> Any:
        r"""Stack the saved states of a trajectory into a single ``(T, …)`` array.

        The default densifies each state and applies ``np.stack`` along a new
        leading time axis. A backend whose solver already returns a stacked
        native state (dynamiqs) overrides this method with a no-op
        pass-through. The states share their shapes and tensor dimensions.
        """
        return np.stack([np.asarray(self.to_array(s), dtype=complex) for s in states])

    @staticmethod
    def _is_ket_stack(stacked: Any) -> bool:
        """Return whether a stacked trajectory is kets ``(T, n, 1)`` vs DMs ``(T, n, n)``."""
        return stacked.ndim == 3 and stacked.shape[2] == 1

    def expect_over_time(self, op: Operator, stacked_states: Any) -> Any:
        r"""Return ⟨op⟩(t) for every save point, as one ``(T,)`` array in :attr:`array_module`.

        Accepts a ket stack ``(T, n, 1)`` (returns ⟨ψ|op|ψ⟩) or a density-matrix
        stack ``(T, n, n)`` (returns ``Tr(op·ρ)``) from :meth:`stack_states`. One
        matrix product replaces the per-point ``expect`` loop. Every intermediate
        stays in :attr:`array_module`, so the JAX backend keeps the trace
        differentiable.
        """
        xp = self.array_module
        op_arr = xp.asarray(self.to_array(op), dtype=complex)
        rho = xp.asarray(self.to_array(stacked_states), dtype=complex)
        if self._is_ket_stack(rho):
            psi = rho[..., 0]
            return xp.einsum("ti,ti->t", xp.conj(psi), psi @ op_arr.T)
        return xp.einsum("tij,ji->t", rho, op_arr)

    def overlap_over_time(self, target: State, stacked_states: Any) -> Any:
        r"""Return ⟨target|ψ(t)⟩ for every save point, as one ``(T,)`` array.

        For a ket stack, the result is the phase-sensitive complex
        amplitude ⟨target|ψ(t)⟩ (never ``|·|²``), so phase-dependent
        gradients flow through it. A density-matrix stack has no single phase,
        so the method returns the target-state population ⟨target|ρ(t)|target⟩.
        The calculation stays in :attr:`array_module` for JAX traceability.
        """
        xp = self.array_module
        tgt = xp.asarray(self.to_array(target), dtype=complex).reshape(-1)
        arr = xp.asarray(self.to_array(stacked_states), dtype=complex)
        if self._is_ket_stack(arr):
            return xp.einsum("i,ti->t", xp.conj(tgt), arr[..., 0])
        return xp.einsum("i,tij,j->t", xp.conj(tgt), arr, tgt)

    def populations_over_time(self, stacked_states: Any) -> Any:
        r"""Return full-chip diagonal populations ``(T, ∏dims)`` (real) for every save point.

        For a ket stack, the result is ``|ψ(t)|²`` along the level axis (the
        density matrix is never built). For a DM stack, it is the real
        diagonal. The calculation stays in :attr:`array_module` for JAX
        traceability.
        """
        from quchip.utils.jax_utils import squared_magnitude

        xp = self.array_module
        arr = xp.asarray(self.to_array(stacked_states), dtype=complex)
        if self._is_ket_stack(arr):
            return squared_magnitude(arr[..., 0])
        return xp.real(xp.diagonal(arr, axis1=1, axis2=2))

    # ------------------------------------------------------------------
    # State factories
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Solver dispatch
    # ------------------------------------------------------------------

    @abstractmethod
    def sesolve(
        self,
        H: Any,
        psi0: State,
        tlist: Any,
        e_ops: list[Operator] | None = None,
        options: dict[str, Any] | None = None,
    ) -> SolverResult:
        """Solve the Schrödinger equation :math:`i\\hbar \\partial_t |\\psi\\rangle = H |\\psi\\rangle`.

        ``H`` is native (``Qobj``/``QobjEvo`` or dynamiqs ``TimeQArray``), and the
        save times are in ns. Each backend's ``resolve_solver_options`` lists the
        keys of ``options``.
        """
        ...

    @abstractmethod
    def mesolve(
        self,
        H: Any,
        rho0: State,
        tlist: Any,
        c_ops: list[Operator] | None = None,
        e_ops: list[Operator] | None = None,
        options: dict[str, Any] | None = None,
    ) -> SolverResult:
        r"""Solve the Lindblad master equation (Lindblad 1976; Breuer & Petruccione 2002).

        Integrates
        :math:`\dot\rho = -i[H,\rho] + \sum_k \mathcal D[L_k]\rho`
        with
        :math:`\mathcal D[L]\rho = L\rho L^\dagger - \tfrac12\{L^\dagger L, \rho\}`.

        ``H`` is native and already in rad/ns, so it is not multiplied by 2π again.
        The save times are in ns and strictly increasing, and the collapse
        operators include their square-root rates in 1/sqrt(ns). ``rho0`` can be a
        ket when the concrete solver accepts one. Each backend's
        ``resolve_solver_options`` lists the keys of ``options``.
        """
        ...

    # ------------------------------------------------------------------
    # IR lowering
    # ------------------------------------------------------------------

    def prepare_hamiltonian(
        self,
        description: "EngineResult",
        tlist: Any,
    ) -> "PreparedHamiltonian":
        r"""Convert a :class:`EngineResult` into a native solver RHS.

        The engine supplies frequencies already converted by ``2π`` (angular
        rad/ns), so backends must not rescale. Concrete backends override this
        method to select their native time-dependence representation. ``tlist``
        holds the save times in ns.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement prepare_hamiltonian()")

    @abstractmethod
    def resolve_solver_options(
        self,
        options: dict[str, Any],
        *,
        metadata: dict[str, Any],
        tlist: Any,
    ) -> dict[str, Any]:
        """Return a copy of the solve options, with the step budgets that the backend derives from ``metadata``.

        The bounds of ``metadata`` are in ordinary GHz and ``tlist`` is in ns.
        """

    def _resolve_automatic_solver_options(
        self,
        options: dict[str, Any],
        *,
        user_options: dict[str, Any],
        engine_result: "EngineResult",
        solver_name: str,
        tlist: Any,
    ) -> dict[str, Any]:
        """Select a backend-native fast path when the assembled problem is eligible.

        The protocol default preserves the resolved options. Concrete backends
        can use the engine result's static structure and fixed Hilbert-space
        dimensions to select a native constant-generator method. Physics values
        must not be concretized here.
        """
        _ = user_options, engine_result, solver_name, tlist
        return dict(options)

    @abstractmethod
    def coerce_state(self, state: State, dims: tuple[int, ...] | None = None) -> State:
        """Convert a state of another backend or of the array kernel into this backend's native form.

        ``dims`` are the chip's subsystem levels, and ``None`` lets the backend
        infer them.
        """

    def _prepare_problem_hamiltonian(self, problem: "SolveProblem") -> "PreparedHamiltonian":
        """Build one problem's native Hamiltonian. A backend whose build reads solver options overrides this."""
        return self.prepare_hamiltonian(problem.engine_result, problem.tlist)

    def solve_problem(self, problem: "SolveProblem") -> SolverResult:
        r"""Build the native operators of a :class:`SolveProblem` and solve it (the single-element entry point).

        Delegates to :meth:`SolveProblem.solver_name`. It uses ``sesolve`` only
        for a ket with no collapse operators and ``mesolve`` otherwise, unless
        ``problem.solver`` forces a choice.
        """
        if problem.stochastic:
            raise NotImplementedError(f"{type(self).__name__} does not implement native solver {problem.solver!r}.")
        prepared = self._prepare_problem_hamiltonian(problem)
        tlist_arr, c_ops, solver, opts, e_ops_arg = self._resolve_solve_config(
            problem, prepared
        )
        psi0 = self.coerce_state(problem.initial_state, dims=problem.engine_result.dims)

        if solver == "sesolve":
            return self.sesolve(prepared.rhs, psi0, tlist_arr,
                                e_ops=e_ops_arg, options=opts)
        return self.mesolve(prepared.rhs, psi0, tlist_arr,
                            c_ops=c_ops, e_ops=e_ops_arg, options=opts)

    def solve_propagator(self, problem: "SolveProblem", columns: Any = None) -> Any:
        r"""Return a problem's propagator from its first to its last time.

        A problem without collapse channels gives the unitary on the solver
        coordinates, or its action on ``columns``. A problem with collapse
        channels gives the :math:`d^2 \times d^2` superoperator that acts on
        column-stacked density matrices, or its action on ``columns``. Both
        use the problem's integration frame. The problem's initial state is not
        used. ``columns`` holds ``(d, k)`` input states in solver coordinates, or
        ``(d², k)`` column-stacked density matrices, and the result is a dense
        ``(d, d)``, ``(d, k)``, ``(d², d²)`` or ``(d², k)`` array of the backend's
        array module.
        """
        raise NotImplementedError(f"{type(self).__name__} does not compute propagators.")

    def trajectory_view(
        self, native: Any, problem: "SolveProblem", *, index: int | None, states: bool, deterministic: bool,
    ) -> tuple[Any, Any, Any]:
        """Read a kept trajectory, the ensemble average or the no-click run of a native stochastic result.

        ``index=None`` reads the native ensemble average, and ``deterministic``
        reads the no-click run instead. The expectation values, the state history
        and the final state are each ``None`` when the native result does not keep
        them.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement native solver {problem.solver!r}.")

    def trajectory_records(self, native: Any, problem: "SolveProblem") -> tuple[Any, str]:
        """Read the diffusive measurement currents of a native stochastic result.

        The currents have shape ``(runs, channels, intervals)``, or
        ``(runs, channels, 2, intervals)`` for heterodyne detection. They come with
        the sampling of the signal in each interval: ``"start"``, ``"middle"``,
        ``"end"`` or ``"mean"``.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement native solver {problem.solver!r}.")

    def trajectory_clicks(self, native: Any, problem: "SolveProblem") -> tuple[list[Any], Any, Any, Any]:
        """Read the jump events of a native stochastic result.

        Returns, for each run, its click times and the native jump-operator index
        of each click; the sampling weight of each run; the weight of the no-click
        run that the native sampling solves apart; and whether each run filled its
        native click buffer.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement native solver {problem.solver!r}.")

    def trajectory_run_expect(self, native: Any, problem: "SolveProblem") -> list[Any]:
        """Read the expectation values of every kept run of a native stochastic result.

        Returns one array of shape ``(runs, times)`` for each native expectation
        operator.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement native solver {problem.solver!r}.")

    def _stationary_liouvillian(self, engine_result: "EngineResult") -> Any:
        """Convert a static engine description to the backend's native generator."""
        raise NotImplementedError(f"{type(self).__name__} must build the stationary Liouvillian")

    def prepare_stationary(
        self, engine_result: "EngineResult", *, prepared: PreparedStationary | None = None,
    ) -> PreparedStationary:
        r"""Prepare once, or reuse the same backend and captured operating point."""
        if prepared is None:
            return PreparedStationary(self, engine_result, self._stationary_liouvillian(engine_result))
        if prepared.backend is not self or prepared.engine_result is not engine_result:
            raise ValueError("Stationary preparation belongs to a different backend or operating point.")
        return prepared

    @abstractmethod
    def stationary_bytes(self, engine_result: "EngineResult") -> int:
        """Return the estimated peak bytes of a stationary solve of a static model."""

    def steadystate(
        self, problem: Any, *, prepared: PreparedStationary | None = None, guess: State | None = None,
    ) -> SteadyStateSolverResult:
        r"""Solve one static Lindblad problem in the backend's native representation.

        ``problem`` is a ``SteadyStateProblem``: the captured static model, its
        observables and the stationary solver options.
        A matching ``prepared`` generator is reused, and ``None`` builds it.
        ``guess`` is a native stationary state of a related generator, such
        as the same model in a neighbouring frame. If this state is stationary here
        to round-off, a backend can return it instead of solving. The diagnostics
        are then evaluated on this problem's generator.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement steadystate()")

    @staticmethod
    def _stationary_options(problem: Any) -> tuple[dict[str, Any], Any, int]:
        """Return the native options of a stationary request, its rank tolerance and its diagnostic dimension."""
        options = dict(problem.options)
        rank_tolerance = options.pop("rank_tolerance", None)
        diagnostic_max_dimension = int(options.pop("diagnostic_max_dimension", 16))
        if diagnostic_max_dimension < 0:
            raise ValueError("diagnostic_max_dimension must be non-negative.")
        return options, rank_tolerance, diagnostic_max_dimension

    @staticmethod
    def _stationary_nullity(liouvillian: Any, rank_tolerance: Any, xp: Any) -> Any:
        """Count the singular values of a dense Liouvillian at or below the rank tolerance.

        The default tolerance is the largest dimension times the precision
        times the largest singular value.
        """
        singular_values = xp.linalg.svd(liouvillian, compute_uv=False)
        if rank_tolerance is None:
            rank_tolerance = max(liouvillian.shape) * xp.finfo(xp.float64).eps * singular_values[0]
        return xp.sum(singular_values <= rank_tolerance)

    def _stationary_result(
        self, problem: Any, state: State, *, residual: Any, nullity: Any, diagnostic_max_dimension: int,
        stats: dict[str, Any], condition_number: DeferredValue | None,
    ) -> SteadyStateSolverResult:
        """Wrap a stationary state with its expectation values and diagnostics."""
        expectations = None
        if isinstance(problem.e_ops, list):
            expectations = [self.expect(operator, state) for operator in problem.e_ops]
        return SteadyStateSolverResult(
            state=state,
            expect=expectations,
            stats={**stats, "uniqueness_checked": nullity is not None,
                   "diagnostic_max_dimension": diagnostic_max_dimension},
            residual=residual,
            nullity=nullity,
            _condition_number=condition_number,
        )

    def linear_response(self, problem: Any) -> LinearResponseSolverResult:
        r"""Solve one passive-linear input-output problem in the backend's native arrays.

        ``problem`` is a ``LinearResponseProblem``: the captured passive-linear
        model, the selected ports, the probe frequencies and the incident amplitudes.
        """
        return linear_response(problem, xp=self.array_module)

    def coherence_response(self, problem: Any) -> CoherenceResponseSolverResult:
        """Solve a frequency response on adjacent excitation-sector coherences.

        ``problem`` is a ``CoherenceResponseProblem``: the sector Hamiltonians,
        the channels and the frozen-reference probe sources.
        """
        return coherence_response(problem, xp=self.array_module)

    def stationary_resolvent(
        self,
        engine_result: "EngineResult",
        sources: tuple[tuple[str, "CanonicalOperator"], ...],
        observables: tuple[tuple[str, "CanonicalOperator"], ...],
        frequencies: Any,
        *,
        prepared: PreparedStationary | None = None,
    ) -> dict[tuple[str, str], Any]:
        r"""Evaluate trace-zero stationary resolvents in native backend arrays.

        For each ordinary-GHz offset ``f``, form and factor the trace-constrained
        shifted Liouvillian once, then solve ``(L + i 2π f) X = source`` with
        ``Tr(X) = 0`` for every named source column. Return ``Tr(observable X)``
        keyed by ``(source, observable)`` and indexed by frequency. The engine
        supplies canonical operators. The backend owns Liouvillian construction,
        factorization, and solves.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement stationary_resolvent()")

    def stationary_propagate(
        self,
        engine_result: "EngineResult",
        initial: "CanonicalOperator",
        observables: tuple[tuple[str, "CanonicalOperator"], ...],
        times: Any,
        *,
        prepared: PreparedStationary | None = None,
    ) -> dict[str, Any]:
        r"""Propagate an operator under a static Liouvillian and evaluate observables.

        ``initial`` needs neither normalization nor positivity. This supports
        quantum-regression calculations, and the backend keeps ownership of the
        propagation algorithm and the numerical Liouvillian. The delays are in ns,
        and each observable name maps to an array indexed by delay.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement stationary_propagate()")

    @staticmethod
    def _stationary_traces(
        points: Any, solve: Any, sources: Sequence[Any], observables: Sequence[tuple[str, Any]], trace: Any, stack: Any,
    ) -> dict[tuple[Any, str], Any]:
        """Trace each observable with the response of each source that ``solve`` returns at every point."""
        values: dict[tuple[Any, str], list[Any]] = {
            (source, label): [] for source in sources for label, _ in observables
        }
        for point in points:
            for source, response in zip(sources, solve(point)):
                for label, observable in observables:
                    values[(source, label)].append(trace(observable, response))
        return {key: stack(items) for key, items in values.items()}

    def parallel_solve_problems(
        self,
        problems: list["SolveProblem"],
        *,
        progress: bool = True,
        max_workers: int | None = None,
    ) -> list[SolverResult] | None:
        """Dispatch structurally heterogeneous problems in parallel.

        ``max_workers=None`` lets the backend choose, and ``1`` solves in this
        process. The results are in input order, and ``None`` keeps the engine's
        structural-group dispatch.
        """
        _ = problems, progress, max_workers
        return None

    @abstractmethod
    def prepare_batch(self, batch: "SolveBatch") -> DeferredBatch:
        """Convert a :class:`SolveBatch` into the backend's deferred batch."""

    @abstractmethod
    def solve_batch(
        self, batch: "SolveBatch", *, progress: bool = True, max_workers: int | None = None,
    ) -> list[SolverResult]:
        """Build the native operators of a :class:`SolveBatch` and solve it.

        ``max_workers=None`` lets the backend choose, and ``1`` solves in this
        process. Results are in batch order.
        """

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def check_model(self, engine_result: "EngineResult") -> None:
        """Raise when this solver cannot hold the operators of a model that the array kernel built."""

    # A compact operator of an excitation space is a dense matrix on this solver, or else CSR.
    dense_compact_operators: bool = True

    def native_operator(self, operator: Any) -> Operator:
        """Convert an operator of the array kernel to the type and the sparse layout of this solver."""
        from quchip.algebra.array import ArrayOperator, array_kernel

        if not isinstance(operator, ArrayOperator):
            return operator
        return self.from_canonical_operator(array_kernel().to_canonical_operator(operator))

    def _make_op_cache(self) -> Callable[[Any], Operator]:
        """Return an id-keyed memoizing wrapper over :meth:`from_canonical_operator`.

        A fresh cache per call: it is shared across the static and dynamic
        conversions of one batch preparation, never across calls (so JAX
        tracers cannot leak between traces).
        """
        op_cache: dict[int, Operator] = {}

        def cached(canonical: Any) -> Operator:
            key = id(canonical)
            op = op_cache.get(key)
            if op is None:
                op = self.from_canonical_operator(canonical)
                op_cache[key] = op
            return op

        return cached

    @staticmethod
    def _sum_terms(terms: Any, to_native: Callable[[Any], Operator],
                   add: Callable[[Operator, Operator], Operator] = operator.add) -> Operator | None:
        """Sum coefficient-scaled terms into one native operator (``None`` if empty)."""
        rhs: Operator | None = None
        for term in terms:
            scaled = term.coefficient * to_native(term.operator)
            rhs = scaled if rhs is None else add(rhs, scaled)
        return rhs

    @staticmethod
    def _scalar_dynamic_terms(description: "EngineResult") -> Iterator[tuple[Any, Any]]:
        """Yield ``(operator, signal)`` for each ``ScalarModulation`` dynamic term.

        Centralizes the time-dependence filter both backends apply when they
        convert dynamic terms to native operators. ``DynamicTerm.time_dependence`` is typed as
        ``ScalarModulation``. The ``isinstance`` guard prevents a non-scalar
        modulation from contributing a malformed RHS.
        """
        from quchip.declarative.signals import ScalarModulation

        for term in description.dynamic_terms:
            td = term.time_dependence
            if isinstance(td, ScalarModulation):
                yield term.operator, td.signal

    def _merge_options(
        self,
        user_options: dict[str, Any],
        *,
        metadata: dict[str, Any],
        tlist: Any,
    ) -> dict[str, Any]:
        """Apply :data:`_DEFAULT_SOLVE_OPTIONS` then backend heuristics.

        The single option-merge boundary: defaults are applied here exactly
        once, and the backend's :meth:`resolve_solver_options` finalizes the
        dict (metadata-derived step budgets, portability key-stripping).
        """
        merged = dict(_DEFAULT_SOLVE_OPTIONS)
        merged.update(user_options)
        return self.resolve_solver_options(merged, metadata=metadata, tlist=tlist)

    def _resolve_problem_options(
        self,
        problem: Any,
        *,
        metadata: dict[str, Any],
        tlist: Any,
        solver_name: str,
    ) -> dict[str, Any]:
        """Merge options and apply one backend-owned automatic-method decision."""
        options = {
            **problem.options,
            "store_states": problem.states == "all",
            "store_final_state": problem.states == "final",
        }
        resolved = self._merge_options(options, metadata=metadata, tlist=tlist)
        return self._resolve_automatic_solver_options(
            resolved,
            user_options=problem.options,
            engine_result=problem.engine_result,
            solver_name=solver_name,
            tlist=tlist,
        )

    def _resolve_solve_config(
        self,
        problem: Any,
        prepared: Any,
    ) -> tuple[Any, list[Any], str, dict[str, Any], list[Any] | None]:
        """Resolve one problem's backend-independent solve configuration.

        Coerces the save grid (via :attr:`array_module`), assembles collapse
        operators, selects the solver (``mesolve`` for a density matrix or when
        collapse operators are present, unless ``problem.solver`` forces a
        choice), and merges options
        through the single boundary. Returns
        ``(tlist_arr, c_ops, solver_name, opts, e_ops_arg)``. Each backend
        contributes only its RHS-sourcing + native-solve dispatch tail.

        ``prepared`` supplies advisory metadata. Physics and user options come
        from the frozen problem.
        """
        engine_result = problem.engine_result
        tlist_arr = self.array_module.asarray(problem.tlist, dtype=float)
        c_ops = self._collapse_operators(engine_result)
        solver_name = problem.solver_name(self)
        opts = self._resolve_problem_options(
            problem,
            metadata=prepared.metadata,
            tlist=tlist_arr,
            solver_name=solver_name,
        )
        e_ops_arg = problem.e_ops if isinstance(problem.e_ops, list) else None
        return tlist_arr, c_ops, solver_name, opts, e_ops_arg

    def _collapse_operators(self, engine_result: "EngineResult") -> list[Operator]:
        """Build this backend's collapse operators from the canonical collapse terms."""
        return self._convert_collapse_terms(engine_result.collapse_terms)

    def _convert_collapse_terms(self, terms: Sequence["CollapseTerm"]) -> list[Operator]:
        """Scale each native jump by the square root of its rate."""
        return [self.array_module.sqrt(term.rate) * self.from_canonical_operator(term.operator) for term in terms]
