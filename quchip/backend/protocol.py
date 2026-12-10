"""Backend protocol, with the solver-result containers imported from :mod:`quchip.backend.containers`.

quchip keeps the *physics description* separate from the *solver conversion*.
The engine (``quchip.engine``) emits structured IR (``EngineResult``,
``SolveProblem`` and ``SolveBatch``). This IR carries ordinary-GHz frequencies
and backend-free operator matrices (``CanonicalOperator``), which each backend
translates into the native form best suited to its solver. This module sets
only the rules that every backend follows (see :class:`Backend`), not the storage.

Unit convention
---------------
All frequencies that cross the backend boundary are ordinary (not angular)
GHz, with time in ns. The single ``2π`` conversion occurs at the engine
boundary (``assembly.py``), and backends never rescale.

Aliases
-------
``Operator`` and ``State`` are both ``typing.Any``. Concrete backends bind
them to their native type: ``qutip.Qobj`` for :class:`QuTiPBackend`,
``dynamiqs.QArray`` for :class:`DynamiqsBackend`.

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

from abc import abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Iterator, Sequence

import numpy as np

from quchip.algebra.protocol import Operator as Operator
from quchip.algebra.protocol import OperatorAlgebra
from quchip.algebra.protocol import State as State
from quchip.backend.containers import (
    _DEFAULT_SOLVE_OPTIONS,
    DeferredBatch,
    EagerBatch,
    PreparedBatch,
    PreparedHamiltonian,
    PreparedStationary,
    LinearResponseSolverResult,
    CoherenceResponseSolverResult,
    SolverResult,
    SteadyStateSolverResult,
    VmappedBatch,
)
from quchip.utils.deprecation import warn_renamed

if TYPE_CHECKING:
    from quchip.algebra.canonical import CanonicalOperator
    from quchip.engine.ir import EngineResult
    from quchip.dynamics.problems import SolveBatch, SolveProblem


class Backend(OperatorAlgebra):
    r"""Abstract base class that every quchip solver backend implements.

    A backend wraps a quantum-dynamics library (QuTiP, dynamiqs, ...) and
    exposes three orthogonal surfaces:

    * **Operator algebra** and **state algebra**: the methods of
      :class:`~quchip.algebra.protocol.OperatorAlgebra`, which this class
      extends. Concrete operators support native Python arithmetic
      (``+ - * @``), so quchip never adds ``scale``/``add`` wrappers.
    * **Saved states of a solve**: ``stack_states`` and the ``*_over_time``
      extractors.
    * **IR conversion & solve dispatch**: ``prepare_hamiltonian`` /
      ``prepare_batch`` convert engine IR into native RHS form, and ``sesolve``
      / ``mesolve`` run the solver. ``solve_problem`` /
      ``parallel_solve_problems`` / ``solve_batch`` drive the full pipeline
      from engine to result.

    The NumPy-based defaults are correct for all backends. Subclasses override
    them only where they can do better (e.g. QuTiP reuses ``Qobj.eigenstates``
    and dynamiqs reuses ``dq.expect``).

    Solver Hamiltonians use angular frequencies, while public device parameters use
    ordinary GHz. For operator and circuit-QED conventions, see Blais et al.,
    `Rev. Mod. Phys. 93, 025005 (2021) <https://doi.org/10.1103/RevModPhys.93.025005>`_.
    """

    # ------------------------------------------------------------------
    # Eigensystem
    # ------------------------------------------------------------------

    def eigenstates(self, op: Operator) -> tuple[Any, Any]:
        r"""Return ``(eigenvalues, eigenstates)`` of a Hermitian operator, ascending.

        Deprecated: quchip 0.7.0 removes this method. Call
        :meth:`eigensystem_data`, whose result holds both.

        Parameters
        ----------
        op : Operator
            Hermitian operator to diagonalize.
        """
        warn_renamed("Backend.eigenstates()", "Backend.eigensystem_data()", removal="0.7.0")
        data = self.eigensystem_data(op)
        return data.eigenvalues, data.eigenstates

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
        pass-through.

        Parameters
        ----------
        states : sequence of State
            Saved states in time order, with matching shapes and tensor dimensions.
        """
        return np.stack([np.asarray(self.to_array(s), dtype=complex) for s in states])

    @staticmethod
    def _is_ket_stack(stacked: Any) -> bool:
        """Return whether a stacked trajectory is kets ``(T, n, 1)`` vs DMs ``(T, n, n)``."""
        return stacked.ndim == 3 and stacked.shape[2] == 1

    def expect_over_time(self, op: Operator, stacked_states: Any) -> Any:
        r"""Return ⟨op⟩(t) for every save point, as one ``(T,)`` array in :attr:`array_module`.

        Accepts a ket stack ``(T, n, 1)`` (returns ⟨ψ|op|ψ⟩) or a density-matrix
        stack ``(T, n, n)`` (returns ``Tr(op·ρ)``). One matrix product replaces
        the per-point ``expect`` loop. Every intermediate stays in
        :attr:`array_module`, so the JAX backend keeps the trace differentiable.

        Parameters
        ----------
        op : Operator
            Observable in the tensor-product basis of the states.
        stacked_states : array_like
            Backend-stacked kets or density matrices from stack_states.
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

        Parameters
        ----------
        target : State
            Reference ket in the same Hilbert space.
        stacked_states : array_like
            Backend-stacked saved states from stack_states.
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

        Parameters
        ----------
        stacked_states : array_like
            Backend-stacked saved states. The trailing dimensions encode ket or matrix entries.
        """
        from quchip.utils.jax_utils import squared_magnitude

        xp = self.array_module
        arr = xp.asarray(self.to_array(stacked_states), dtype=complex)
        if self._is_ket_stack(arr):
            return squared_magnitude(arr[..., 0])
        return xp.real(xp.diagonal(arr, axis1=1, axis2=2))

    def ptrace_over_time(self, stacked_states: Any, keep: int | list[int], dims: list[int]) -> Any:
        r"""Reduce onto subsystem(s) *keep* at every save point, and return a ``(T, k, k)`` DM stack.

        Accepts a ket or DM trajectory and uses no per-point Python loop.

        Deprecated: quchip 0.7.0 removes this method. Call :meth:`ptrace` on
        each saved state.

        Parameters
        ----------
        stacked_states : array_like
            Backend-stacked saved states from stack_states.
        keep : int or list of int
            Subsystem positions to keep.
        dims : list of int
            Full tensor-product dimensions before tracing.
        """
        warn_renamed("Backend.ptrace_over_time()", "Backend.ptrace() on each saved state", removal="0.7.0")
        if isinstance(keep, int):
            keep = [keep]
        rho = np.asarray(stacked_states, dtype=complex)
        n = len(dims)
        if self._is_ket_stack(rho):
            psi = rho[..., 0]
            rho = np.einsum("ti,tj->tij", psi, np.conj(psi))
        t_count = rho.shape[0]
        rho = rho.reshape([t_count] + list(dims) + list(dims))
        offset = 1  # leading time axis
        live = n
        for idx in reversed(sorted(set(range(n)) - set(keep))):
            rho = np.trace(rho, axis1=offset + idx, axis2=offset + idx + live)
            live -= 1
        kept_dim = int(np.prod([dims[k] for k in keep]))
        return self.array_module.asarray(rho.reshape(t_count, kept_dim, kept_dim))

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

        Parameters
        ----------
        H
            Native Hamiltonian (``Qobj``/``QobjEvo`` or dynamiqs
            ``TimeQArray``).
        psi0
            Initial ket.
        tlist
            Save times in ns.
        e_ops
            Optional observables. The solver accumulates ⟨ψ|Oᵢ|ψ⟩ along the trajectory.
        options
            Backend-specific options dict. For the supported keys, see each
            backend's ``resolve_solver_options``.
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

        Parameters
        ----------
        H : object
            Native Hamiltonian, already scaled to angular frequency in rad/ns. Do not multiply by 2*pi again.
        rho0 : State
            Initial density matrix, or a ket that the concrete solver accepts.
        tlist : array_like, shape (nt,)
            Save times in ns, strictly increasing.
        c_ops : list of Operator or None, default None
            Collapse operators including square-root rates in 1/sqrt(ns). None gives no dissipators.
        e_ops : list of Operator or None, default None
            Observables in output order. None requests no expectation traces.
        options : dict or None, default None
            Native integration options. See the concrete backend's resolve_solver_options method.

        Returns
        -------
        SolverResult
            Saved states, expectation traces and solver diagnostics.
        """
        ...

    def batched_sesolve(
        self,
        problems: list[dict[str, Any]],
        *,
        n_jobs: int = -1,
        progress: bool = True,
    ) -> list[SolverResult]:
        r"""Solve multiple sesolve problems, sequentially by default.

        Backends that can vectorize (dynamiqs ``vmap``) or parallelize (QuTiP
        with loky) override this method. Each problem dict carries the same
        kwargs as :meth:`sesolve`.

        Parameters
        ----------
        problems : list of dict
            One keyword-argument mapping per sesolve call.
        n_jobs : int, default -1
            Worker count, where -1 requests all CPUs. The base sequential implementation ignores it.
        progress : bool, default True
            Request a progress display if the backend supports it.

        Returns
        -------
        list of SolverResult
            Results in input order.
        """
        return [self.sesolve(**p) for p in problems]

    def batched_mesolve(
        self,
        problems: list[dict[str, Any]],
        *,
        n_jobs: int = -1,
        progress: bool = True,
    ) -> list[SolverResult]:
        r"""Solve multiple mesolve problems, sequentially by default.

        Parameters
        ----------
        problems : list of dict
            One keyword-argument mapping per mesolve call.
        n_jobs : int, default -1
            Worker count, where -1 requests all CPUs. The base sequential implementation ignores it.
        progress : bool, default True
            Request a progress display if the backend supports it.

        Returns
        -------
        list of SolverResult
            Results in input order.
        """
        return [self.mesolve(**p) for p in problems]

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
        method to select their native time-dependence representation.

        Parameters
        ----------
        description : EngineResult
            Captured engine Hamiltonian and channels in solver units.
        tlist : array_like
            Requested save times in ns, used by native time-dependent lowering.

        Returns
        -------
        PreparedHamiltonian
            Native right-hand side and numerical integration hints.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement prepare_hamiltonian()")

    def resolve_solver_options(
        self,
        options: dict[str, Any],
        *,
        metadata: dict[str, Any],
        tlist: Any,
    ) -> dict[str, Any]:
        r"""Merge user options with backend-side defaults and metadata heuristics.

        The default is a shallow copy. Concrete backends use *metadata* (for
        example, ``spectral_bound_ghz``) to fill in integrator step budgets the
        user did not specify.

        Parameters
        ----------
        options : dict
            User integration settings, copied before missing defaults are filled.
        metadata : dict
            Hints for building the native operators, including ordinary-GHz spectral and carrier bounds when available.
        tlist : array_like
            Save-time grid in ns, used to estimate integration budgets.

        Returns
        -------
        dict
            Resolved options. The input mapping is unchanged.
        """
        return dict(options)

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

    def coerce_state(self, state: State, dims: tuple[int, ...] | None = None) -> State:
        r"""Convert a foreign-native *state* into this backend's native form.

        The solve boundary calls this method so that a per-call ``backend=``
        override (see :meth:`QuantumSequence.simulate`) accepts initial states
        built under another backend, for example a QuTiP ``Qobj`` from
        ``chip.state(...)`` given to a dynamiqs gradient solve. Default: pass
        through unchanged. ``dims`` are the chip's subsystem levels, for
        backends whose state type carries tensor structure.

        Parameters
        ----------
        state : State or array_like
            Ket or density matrix to convert to this backend.
        dims : tuple of int or None, default None
            Target tensor dimensions. None lets the backend infer the dimensions.
        """
        _ = dims
        return state

    def _prepare_problem_hamiltonian(self, problem: "SolveProblem") -> "PreparedHamiltonian":
        """Build one problem's native Hamiltonian. A backend whose build reads solver options overrides this."""
        return self.prepare_hamiltonian(problem.engine_result, problem.tlist)

    def solve_problem(self, problem: "SolveProblem") -> SolverResult:
        r"""Build the native operators of a :class:`SolveProblem` and solve it (the single-element entry point).

        Delegates to :meth:`SolveProblem.solver_name`. It uses ``sesolve`` only
        for a ket with no collapse operators and ``mesolve`` otherwise, unless
        ``problem.solver`` forces a choice.

        Parameters
        ----------
        problem : SolveProblem
            Complete captured Hamiltonian, initial state, time grid, observables and solver settings.

        Returns
        -------
        SolverResult
            Native solver result for the requested calculation.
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
        used.

        Parameters
        ----------
        problem : SolveProblem
            Deterministic problem whose Hamiltonian, channels, grid ends and options apply.
        columns : array_like or None, default None
            ``(d, k)`` input states in solver coordinates, or ``(d², k)``
            column-stacked density matrices on a problem with collapse channels.

        Returns
        -------
        array
            Dense ``(d, d)``, ``(d, k)``, ``(d², d²)`` or ``(d², k)`` array of the backend's array module.
        """
        raise NotImplementedError(f"{type(self).__name__} does not compute propagators.")

    def trajectory_view(
        self, native: Any, problem: "SolveProblem", *, index: int | None, states: bool, deterministic: bool,
    ) -> tuple[Any, Any, Any]:
        """Read a kept trajectory, the ensemble average or the no-click run of a native stochastic result.

        Parameters
        ----------
        native : object
            Native stochastic result that :meth:`solve_problem` returned.
        problem : SolveProblem
            Captured request, with its solver, state storage and native options.
        index : int or None
            Kept trajectory, or ``None`` for the native ensemble average.
        states : bool
            Whether to read the saved states.
        deterministic : bool
            Whether to read the deterministic no-click run instead.

        Returns
        -------
        tuple
            Expectation values, state history and final state. Each entry is
            ``None`` when the native result does not keep it.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement native solver {problem.solver!r}.")

    def trajectory_records(self, native: Any, problem: "SolveProblem") -> tuple[Any, str]:
        """Read the diffusive measurement currents of a native stochastic result.

        Parameters
        ----------
        native : object
            Native stochastic result that :meth:`solve_problem` returned.
        problem : SolveProblem
            Captured request, with its solver and native options.

        Returns
        -------
        tuple
            Currents of shape ``(runs, channels, intervals)``, or
            ``(runs, channels, 2, intervals)`` for heterodyne detection, and
            the sampling of the signal in each interval: ``"start"``,
            ``"middle"``, ``"end"`` or ``"mean"``.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement native solver {problem.solver!r}.")

    def trajectory_clicks(self, native: Any, problem: "SolveProblem") -> tuple[list[Any], Any, Any, Any]:
        """Read the jump events of a native stochastic result.

        Parameters
        ----------
        native : object
            Native stochastic result that :meth:`solve_problem` returned.
        problem : SolveProblem
            Captured request, with its solver and native options.

        Returns
        -------
        tuple
            For each run, its click times and the native jump-operator index of
            each click; the sampling weight of each run; the weight of the
            no-click run that the native sampling solves apart; and whether
            each run filled its native click buffer.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement native solver {problem.solver!r}.")

    def trajectory_run_expect(self, native: Any, problem: "SolveProblem") -> list[Any]:
        """Read the expectation values of every kept run of a native stochastic result.

        Parameters
        ----------
        native : object
            Native stochastic result that :meth:`solve_problem` returned.
        problem : SolveProblem
            Captured request, with its native expectation operators.

        Returns
        -------
        list
            One array of shape ``(runs, times)`` for each native expectation operator.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement native solver {problem.solver!r}.")

    def _stationary_liouvillian(self, engine_result: "EngineResult") -> Any:
        """Convert a static engine description to the backend's native generator."""
        raise NotImplementedError(f"{type(self).__name__} must build the stationary Liouvillian")

    def prepare_stationary(
        self, engine_result: "EngineResult", *, prepared: PreparedStationary | None = None,
    ) -> PreparedStationary:
        r"""Prepare once, or reuse the same backend and captured operating point.

        Parameters
        ----------
        engine_result : EngineResult
            Captured static Hamiltonian and collapse channels.
        prepared : PreparedStationary or None, default None
            Matching prepared generator. ``None`` builds it.

        Returns
        -------
        PreparedStationary
            Native stationary generator tied to this operating point.
        """
        if prepared is None:
            return PreparedStationary(self, engine_result, self._stationary_liouvillian(engine_result))
        if prepared.backend is not self or prepared.engine_result is not engine_result:
            raise ValueError("Stationary preparation belongs to a different backend or operating point.")
        return prepared

    def stationary_bytes(self, engine_result: "EngineResult") -> int | None:
        """Return the estimated peak bytes of a stationary solve of a static model, or ``None``.

        Parameters
        ----------
        engine_result : EngineResult
            Captured static Hamiltonian and collapse channels.
        """
        return None

    def steadystate(
        self, problem: Any, *, prepared: PreparedStationary | None = None, guess: State | None = None,
    ) -> SteadyStateSolverResult:
        r"""Solve one static Lindblad problem in the backend's native representation.

        Parameters
        ----------
        problem : SteadyStateProblem
            Captured static model, observables, and stationary solver options.
        prepared : PreparedStationary or None, default None
            Matching prepared generator. ``None`` builds it.
        guess : State or None, default None
            Native stationary state of a related generator, such as the same
            model in a neighbouring frame. If this state is stationary here to
            round-off, a backend can return it instead of solving. The
            diagnostics are then evaluated on this problem's generator.

        Returns
        -------
        SteadyStateSolverResult
            Stationary density matrix and convergence diagnostics.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement steadystate()")

    def linear_response(self, problem: Any) -> LinearResponseSolverResult:
        r"""Solve one passive-linear input-output problem in the backend's native arrays.

        Parameters
        ----------
        problem : LinearResponseProblem
            Captured passive-linear model, selected ports, probe frequencies, and incident amplitudes.

        Returns
        -------
        LinearResponseSolverResult
            Scattering response, internal amplitudes and numerical diagnostics.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement linear_response()")

    def coherence_response(self, problem: Any) -> CoherenceResponseSolverResult:
        """Solve a frequency response on adjacent excitation-sector coherences.

        Parameters
        ----------
        problem : CoherenceResponseProblem
            Sector Hamiltonians, channels and frozen-reference probe sources.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement coherence_response()")

    def sector_generator(self, sizes: Sequence[int], hamiltonian: Any, lowering: Sequence[Any],
                         conserving: Sequence[Any]) -> Any:
        r"""Return the truncated Lindblad generator of a conserving model on the totals ``N <= K``.

        The generator solves stationary states, resolvents and regression
        propagations matrix-free on excitation sectors. This default solves on
        host NumPy and SciPy arrays for every backend, so it needs concrete
        values.

        Parameters
        ----------
        sizes : sequence of int
            Dimension of each sector ``N = 0..K``.
        hamiltonian : scipy.sparse matrix
            Static Hamiltonian in rad/ns, in the lab frame and relative to the
            vacuum energy, with states ordered by ``N``.
        lowering, conserving : sequence of scipy.sparse matrix
            Channel couplings in ``1/sqrt(ns)`` that lower ``N`` by one or
            conserve it.

        Returns
        -------
        SectorGenerator
            Generator with ``stationary()``, ``resolvent()`` and ``propagate()``.
        """
        from quchip.backend._sector_stationary import SectorGenerator

        return SectorGenerator(sizes, hamiltonian, lowering, conserving)

    def sector_solve_bytes(self, sizes: Sequence[int], *, smallest: bool = False) -> int:
        """Return the estimated peak bytes of a stationary solve on excitation sectors.

        Parameters
        ----------
        sizes : sequence of int
            Dimension of each sector ``N = 0..K``.
        smallest : bool, default=False
            Estimate at the shortest Krylov restart, which is the least memory
            that a solve can run with, instead of the default restart.
        """
        from quchip.backend._sector_stationary import _MINIMUM_RESTART, _RESTART, sector_solve_bytes

        return sector_solve_bytes(sizes, _MINIMUM_RESTART if smallest else _RESTART)

    def sector_unique(self, sizes: Sequence[int], lowering: Sequence[Any]) -> bool:
        """Return whether the lowering channels prove one stationary state on the sectors ``N <= K``.

        The proof holds whatever the Hamiltonian, a probe and the conserving
        channels. Without a probe, that state is the vacuum.

        Parameters
        ----------
        sizes : sequence of int
            Dimension of each sector ``N = 0..K``.
        lowering : sequence of scipy.sparse matrix
            Channel couplings in ``1/sqrt(ns)`` that lower ``N`` by one.
        """
        from quchip.backend._sector_stationary import has_dark_state

        return not has_dark_state(sizes, lowering)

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
        keyed by ``(source, observable)``. The engine supplies canonical operators.
        The backend owns Liouvillian construction, factorization, and solves.

        Parameters
        ----------
        engine_result : EngineResult
            Captured static operating point.
        sources : tuple of (str, CanonicalOperator)
            Named source columns for the constrained linear systems.
        observables : tuple of (str, CanonicalOperator)
            Named operators evaluated against each solution.
        frequencies : array_like
            Offset frequencies in ordinary GHz.
        prepared : PreparedStationary or None, default None
            Matching prepared generator. ``None`` builds it.

        Returns
        -------
        dict
            Arrays keyed by (source_name, observable_name), indexed by frequency.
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

        ``initial`` does not have to be a normalized density matrix. This
        supports quantum-regression calculations, and the backend keeps ownership of
        the propagation algorithm and the numerical Liouvillian.

        Parameters
        ----------
        engine_result : EngineResult
            Captured static operating point.
        initial : CanonicalOperator
            Initial operator. Regression calculations need neither normalization nor positivity.
        observables : tuple of (str, CanonicalOperator)
            Named operators evaluated after propagation.
        times : array_like
            Propagation delays in ns.
        prepared : PreparedStationary or None, default None
            Matching prepared generator. ``None`` builds it.

        Returns
        -------
        dict
            Observable names mapped to arrays indexed by delay.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement stationary_propagate()")

    def parallel_solve_problems(
        self,
        problems: list["SolveProblem"],
        *,
        progress: bool = True,
        max_workers: int | None = None,
    ) -> list[SolverResult] | None:
        """Dispatch structurally heterogeneous problems in parallel.

        Parameters
        ----------
        problems
            Problems that cannot be merged into one structural batch.
        progress
            Display solver progress if the backend supports it.
        max_workers
            Worker processes, for backends that solve in parallel. ``None``
            lets the backend choose, and ``1`` solves in this process.

        Returns
        -------
        list[SolverResult] | None
            Backend results in input order, or ``None`` to keep the engine's
            structural-group dispatch.
        """
        _ = problems, progress, max_workers
        return None

    def prepare_batch(self, batch: "SolveBatch") -> "PreparedBatch":
        r"""Convert each explicit batch problem into a prepared batch.

        The return type sets the batching strategy:
        :class:`~quchip.backend.containers.EagerBatch` (one RHS per element),
        :class:`~quchip.backend.containers.VmappedBatch` (one prebuilt native
        RHS), or :class:`~quchip.backend.containers.DeferredBatch`
        (backend-private data for an overridden :meth:`solve_batch`).
        Default: converts each element independently with
        :meth:`prepare_hamiltonian` into an :class:`EagerBatch`.

        Parameters
        ----------
        batch : SolveBatch
            Batch of captured problems with compatible save grids.

        Returns
        -------
        PreparedBatch
            Eager, native-vectorized, or deferred representation selected by this backend.
        """
        rhs_list: list[Any] = []
        shared_metadata: dict[str, Any] = {}
        for idx in range(batch.batch_size):
            prepared = self.prepare_hamiltonian(batch.element(idx).engine_result, batch.tlist)
            rhs_list.append(prepared.rhs)
            if not shared_metadata:
                shared_metadata = dict(prepared.metadata)

        return EagerBatch(
            rhs_list=rhs_list,
            batch_size=batch.batch_size,
            metadata=shared_metadata,
            tlist=batch.tlist,
        )

    def solve_batch(
        self, batch: "SolveBatch", *, progress: bool = True, max_workers: int | None = None,
    ) -> list[SolverResult]:
        r"""Build the native operators of a :class:`SolveBatch` and solve it.

        Default: prepares the batch, then dispatches each element's RHS through
        :meth:`batched_sesolve` / :meth:`batched_mesolve`. Native backends
        override this method to avoid the per-element unpack.

        Parameters
        ----------
        batch : SolveBatch
            Captured problems and batch parameter values.
        progress : bool, default True
            Request a batch progress display.
        max_workers : int or None, default None
            Worker processes, for backends that solve in parallel. ``None``
            lets the backend choose, and ``1`` solves in this process.

        Returns
        -------
        list of SolverResult
            Results in batch order.
        """
        if batch.batch_size == 0:
            return []

        prepared = self.prepare_batch(batch)
        if isinstance(prepared, DeferredBatch):
            raise RuntimeError(
                f"{type(self).__name__}.prepare_batch produced a DeferredBatch; "
                "the default solve_batch cannot dispatch it. A backend that "
                "defers RHS construction must override solve_batch to consume "
                "its own deferred payload."
            )

        dict_problems: list[dict[str, Any]] = []
        solver_names: list[str] = []
        for idx in range(batch.batch_size):
            problem = batch.element(idx)
            rhs = prepared.rhs if isinstance(prepared, VmappedBatch) else prepared.rhs_list[idx]
            tlist_arr = self.array_module.asarray(problem.tlist, dtype=float)
            c_ops = self._collapse_operators(problem.engine_result)
            solver_name = problem.solver_name(self)
            solver_names.append(solver_name)
            opts = self._resolve_problem_options(
                problem,
                metadata=problem.engine_result.metadata,
                tlist=tlist_arr,
                solver_name=solver_name,
            )
            dict_problems.append(
                self._element_solver_kwargs(
                    solver_name,
                    rhs,
                    self.coerce_state(problem.initial_state, dims=problem.engine_result.dims),
                    tlist_arr,
                    e_ops=problem.e_ops if isinstance(problem.e_ops, list) else None,
                    c_ops=c_ops,
                    options=dict(opts),
                )
            )

        if len(set(solver_names)) != 1:
            raise ValueError("Every SolveBatch point must resolve to the same solver.")
        solver_name = solver_names[0]
        runner = self.batched_mesolve if solver_name == "mesolve" else self.batched_sesolve
        return runner(dict_problems, n_jobs=-1 if max_workers is None else max_workers, progress=progress)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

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
    def _sum_terms(terms: Any, to_native: Callable[[Any], Operator]) -> Operator | None:
        """Sum coefficient-scaled terms into one native operator (``None`` if empty)."""
        rhs: Operator | None = None
        for term in terms:
            scaled = term.coefficient * to_native(term.operator)
            rhs = scaled if rhs is None else rhs + scaled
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
        return [
            self.array_module.sqrt(term.rate) * self.from_canonical_operator(term.operator)
            for term in engine_result.collapse_terms
        ]

    @staticmethod
    def _element_solver_kwargs(
        solver_name: str,
        rhs: Any,
        state: State,
        tlist: Any,
        *,
        e_ops: list[Operator] | None,
        c_ops: list[Operator],
        options: dict[str, Any],
    ) -> dict[str, Any]:
        """Assemble one batch element's solver kwargs (pure dict construction).

        Selects the state key (``rho0`` for ``mesolve``, ``psi0`` for
        ``sesolve``) and attaches ``c_ops`` only on the open-system path. No
        backend native type is introduced here: *rhs* / *state* / *options*
        are passed through unchanged.
        """
        kwargs: dict[str, Any] = {
            "H": rhs,
            "tlist": tlist,
            "e_ops": e_ops,
            "options": options,
        }
        if solver_name == "mesolve":
            kwargs["rho0"] = state
            if c_ops:
                kwargs["c_ops"] = list(c_ops)
        else:
            kwargs["psi0"] = state
        return kwargs
