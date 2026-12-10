"""Solve calls: build a solve problem, dispatch it to its backend and wrap the result."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from quchip.algebra.context import on_solver
from quchip.dynamics.problems import SolveBatch, SolveProblem, SteadyStateProblem, StateStorage

if TYPE_CHECKING:
    from quchip.results.results import SimulationBatchResult, SimulationResult


def build_steadystate_problem(chip: Any, **kwargs: Any) -> SteadyStateProblem:
    """Build a frozen static Lindblad steady-state request.

    Parameters
    ----------
    chip : Chip
        Chip to resolve.
    **kwargs
        Forwarded steady-state options, including ``e_ops``, ``options``,
        ``frame``, and ``approximation``.
    """
    from quchip.dynamics.steady_state import build_steadystate_problem as _build

    return _build(chip, **kwargs)


def steadystate(chip: Any, **kwargs: Any) -> Any:
    """Solve a chip's unique static Lindblad steady state.

    Parameters
    ----------
    chip : Chip
        Chip with a static resolved Hamiltonian.
    **kwargs
        Forwarded to :func:`build_steadystate_problem`.
    """
    from quchip.dynamics.steady_state import steadystate as _solve

    return _solve(chip, **kwargs)


def steadystate_batch(chip: Any, *axes: Any, **kwargs: Any) -> Any:
    """Solve static Lindblad steady states over parameter axes.

    Parameters
    ----------
    chip : Chip
        Chip to rebind at each point.
    *axes : Sweep
        Cartesian or zipped parameter axes.
    **kwargs
        Forwarded steady-state options.
    """
    from quchip.dynamics.steady_state import steadystate_batch as _solve_batch

    return _solve_batch(chip, *axes, **kwargs)


def build_problem(
    chip: Any,
    drive_ops: list,
    tlist: Any,
    *,
    solver: str | None = None,
    options: dict | None = None,
    e_ops: dict | None = None,
    initial_state: Any | None = None,
    approximation: Any | None = None,
    states: StateStorage | None = None,
    dissipation: bool = True,
    run_args: dict | None = None,
) -> SolveProblem:
    """Resolve, assemble, and package a frozen :class:`SolveProblem`.

    Returns an immutable request that can be passed to :func:`solve_problem`,
    batched with :func:`solve_many`, or serialized. It calls no solver.

    Parameters
    ----------
    chip : Chip
        The chip whose Hamiltonian, frame, and backend are assembled.
    drive_ops : list of ControlOp
        Scheduled classical-drive or coherent-field operations, usually produced by a
        :class:`~quchip.control.sequence.QuantumSequence`.
    tlist : array_like
        Solver time grid in ns.
    solver : str, optional
        Solver selection. ``None`` selects ``sesolve`` only for a ket with no
        collapse terms, and ``mesolve`` otherwise.
    options : dict, optional
        Backend solver options. Must not contain a ``"backend"`` key
        (backend selection is chip-owned).
    run_args : dict or None, default None
        Native trajectory call keywords: QuTiP seeds, ntraj, heterodyne,
        target_tol, timeout. Dynamiqs keys, method, gradient, etas. Assembled
        physics and native options cannot be overridden here.
    e_ops : dict, optional
        Observables keyed by device label (or a 2-tuple of labels for a
        two-body observable). An external-plane object can instead map to its
        ``plane.output`` request. Read the complete field afterward with
        ``result.output(plane)``.
    initial_state : optional
        Initial state. ``None`` uses the all-ground-labeled eigenstate of the
        undriven static lab-frame Hamiltonian that the approximation keeps. It
        has real, nonnegative overlap on the bare product and is expressed in
        the solve frame at ``tlist[0]``. See
        :meth:`~quchip.control.sequence.QuantumSequence.simulate` for accepted
        forms and approximation-specific cases.
    approximation : Approximation or None, optional
        Approximation strategy, such as :class:`~quchip.RWA`, used during
        assembly. ``None`` uses the approximation that the chip defines.
    states : {"all", "final", "none"} or None, default=None
        State history retention policy. ``"all"`` stores every state,
        ``"final"`` stores only the final state, and ``"none"`` stores no
        state history.
    dissipation : bool, default=True
        Include resolved Lindblad collapse channels. Set ``False`` for a
        unitary solve that keeps the Hamiltonian as defined.

    Returns
    -------
    SolveProblem
        The frozen request handed to a backend.

    Raises
    ------
    ValueError
        If ``tlist`` is not one-dimensional, finite, strictly increasing, and
        at least two points long. Shape checks also run under JAX tracing, and
        numerical values are checked when concrete.

    Examples
    --------
    >>> import numpy as np
    >>> from quchip import RWA, Chip, DuffingTransmon, ChargeDrive, Gaussian, QuantumSequence
    >>> from quchip.dynamics.solve import build_problem, solve_problem
    >>> q = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3)
    >>> chip = Chip([q], frame="rotating", approximation=RWA())
    >>> ctrl = ChargeDrive(target=q)
    >>> chip.wire(ctrl)
    >>> seq = QuantumSequence(chip)
    >>> _ = seq.schedule(ctrl, envelope=Gaussian(duration=20.0, sigmas=3, amplitude=0.02), freq=chip.freq(q))
    >>> problem = build_problem(chip, list(seq.scheduled_ops), np.linspace(0.0, 20.0, 41))
    >>> result = solve_problem(problem)
    """
    from quchip.dynamics.problem import build_solve_problem as _build

    return _build(
        chip, drive_ops, tlist,
        solver=solver,
        options=options, run_args=run_args,
        e_ops=e_ops,
        initial_state=initial_state,
        approximation=approximation,
        states=states,
        dissipation=dissipation,
    )


@on_solver("chip")
def simulate(
    chip: Any,
    drive_ops: list,
    tlist: Any,
    *,
    solver: str | None = None,
    options: dict | None = None,
    e_ops: dict | None = None,
    initial_state: Any | None = None,
    partition: bool = True,
    approximation: Any | None = None,
    states: StateStorage | None = None,
    dissipation: bool = True,
    run_args: dict | None = None,
    frame: Any = None,
) -> "SimulationResult":
    """Build a :class:`SolveProblem`, dispatch it, and wrap the solver output.

    Parameters mirror :func:`build_problem`. ``solver`` is ``"sesolve"`` or
    ``"mesolve"``. ``None`` selects ``sesolve`` only for a ket with no collapse
    terms, and otherwise selects ``mesolve``. ``e_ops`` is dict-form, keyed by
    device label (or a 2-tuple of labels for two-body observables). It favors
    object references through :func:`~quchip.utils.labeling.resolve_label`.

    ``approximation`` selects the captured Hamiltonian approximation,
    ``states`` is ``"all"``, ``"final"``, or ``"none"``, and ``dissipation``
    controls if resolved collapse channels are included.

    Parameters
    ----------
    chip : Chip
        The chip to simulate.
    drive_ops : list of ControlOp
        Scheduled classical-drive or coherent-field operations, usually produced by a
        :class:`~quchip.control.sequence.QuantumSequence`.
    tlist : array_like
        Solver time grid in ns.
    solver : str, optional
        Solver selection. ``None`` selects ``sesolve`` only for a ket with no
        collapse terms, and ``mesolve`` otherwise.
    options : dict, optional
        Backend solver options. Must not contain a ``"backend"`` key
        (backend selection is chip-owned).
    run_args : dict or None, default None
        Native trajectory call keywords: QuTiP seeds, ntraj, heterodyne,
        target_tol, timeout. Dynamiqs keys, method, gradient, etas. Assembled
        physics and native options cannot be overridden here.
    e_ops : dict, optional
        Observables keyed by device label (or a 2-tuple of labels for a
        two-body observable).
    initial_state : optional
        Initial state. ``None`` uses the default start described in
        :func:`build_problem`. A label of per-device energy levels, as a ``Mapping``
        or configured string shorthand, names its dressed state under the solve's
        approximation and excitation cutoff, placed in the solve frame at
        ``tlist[0]``. ``chip.bare_state(...)`` gives a bare product. QuTiP
        ``Qobj`` and dynamiqs ``QArray`` kets or density matrices use resolved
        solver coordinates. Their first dimension must match the kept dimension.
        NumPy and JAX arrays, symbolic state expressions, and callables are kets
        in the space that the devices define, with its full dimension. quchip
        projects them onto the kept local levels and gives a warning if the
        projection discards norm. Density-matrix arrays in that space are
        rejected. The devices' own coordinates and the solver coordinates
        coincide on devices with ``basis="native"``.
    approximation : Approximation or None, optional
        Approximation strategy captured during assembly. ``None`` uses the
        approximation that the chip defines.
    states : {"all", "final", "none"} or None, default=None
        Keep all states, only the final state, or no states.
    dissipation : bool, default=True
        Include resolved collapse channels in the solve.
    frame : FrameSpec or None, default=None
        Integration-frame override, as in :func:`build_problem`. ``None`` uses
        the chip's frame. An explicit frame solves the joint chip without
        partitioning.
    partition : bool, default True
        When the chip splits into independent sub-chips (see :meth:`Chip.partition`),
        dispatch one solve per component and combine the results into a
        :class:`~quchip.results.partitioned.PartitionedSimulationResult` instead of solving
        the full tensor-product space. If the partition is trivial, or ``initial_state`` is
        a raw backend state and not ``None``/a ``Mapping``, use the joint solve, which
        returns a plain :class:`~quchip.results.results.SimulationResult`. Set ``False`` to
        force the joint solve unconditionally. ``simulate_batch``/``solve_many`` always
        solve the full chip without partitioning.

    Returns
    -------
    SimulationResult or PartitionedSimulationResult
        The wrapped solver output.

    Raises
    ------
    ValueError
        If the native solver is unknown or ``tlist`` is not one-dimensional, finite, strictly
        increasing, and at least two points long. Value-dependent grid checks need concrete
        values. Shape checks also run under tracing.
    RuntimeError
        If the backend solve fails.

    Examples
    --------
    >>> import numpy as np
    >>> from quchip import RWA, Chip, DuffingTransmon, ChargeDrive, Gaussian, QuantumSequence
    >>> from quchip.dynamics.solve import simulate
    >>> q = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3)
    >>> chip = Chip([q], frame="rotating", approximation=RWA())
    >>> ctrl = ChargeDrive(target=q)
    >>> chip.wire(ctrl)
    >>> seq = QuantumSequence(chip)
    >>> _ = seq.schedule(ctrl, envelope=Gaussian(duration=20.0, sigmas=3, amplitude=0.02), freq=chip.freq(q))
    >>> tlist = np.linspace(0.0, 20.0, 41)
    >>> result = simulate(chip, list(seq.scheduled_ops), tlist, e_ops={q: q.number_operator()})
    >>> populations = result.expect(q)
    """
    from quchip.dynamics.problem import _problem_from_context, prepare_solve_problem_context

    # The partition probe and the joint solve share one prepared context.
    context = prepare_solve_problem_context(
        chip, tlist, drive_ops=drive_ops, approximation=approximation, initial_states=[initial_state],
        solver=solver, options=options, run_args=run_args, e_ops=e_ops, states=states, dissipation=dissipation,
        frame=frame,
    )
    if partition and frame is None and solver in (None, "sesolve", "mesolve"):
        from quchip.dynamics.partitioned import maybe_simulate_partitioned

        partitioned = maybe_simulate_partitioned(
            chip, drive_ops, tlist,
            solver=solver, options=options, run_args=run_args, e_ops=e_ops, initial_state=initial_state,
            approximation=approximation,
            states=states,
            dissipation=dissipation,
            context=context,
        )
        if partitioned is not None:
            return partitioned

    problem = _problem_from_context(context, drive_ops, initial_state)
    try:
        return solve_problem(problem)
    except Exception as e:
        if problem.stochastic:
            raise
        chosen_solver = problem.solver or "auto"
        collapse_terms = problem.engine_result.collapse_terms
        tlist_arr = chip.backend.array_module.asarray(problem.tlist, dtype=float)
        raise RuntimeError(
            f"Solver '{chosen_solver}' failed. "
            f"Devices: {[d.label for d in chip.devices]}, "
            f"time: {float(tlist_arr[0]):.1f}-{float(tlist_arr[-1]):.1f} ns, "
            f"collapse terms: {len(collapse_terms)}. Cause: {type(e).__name__}: {e}"
        ) from e


@on_solver("problem", lambda problem: problem.backend)
def solve_problem(
    problem: SolveProblem,
) -> "SimulationResult":
    """Dispatch a :class:`SolveProblem` through its chip backend.

    Call :func:`quchip.check_truncation` explicitly to inspect saved samples.

    Parameters
    ----------
    problem : SolveProblem
        Frozen request produced by :func:`build_problem`.
    """
    from quchip.results.results import wrap_solver_result

    backend = problem.backend
    return wrap_solver_result(backend.solve_problem(problem), problem, backend)


@on_solver("batch", lambda batch: batch.problems[0].backend if batch.problems else None)
def solve_batch(
    batch: "SolveBatch", *, progress: bool = True, max_workers: int | None = None,
) -> "SimulationBatchResult":
    """Dispatch a :class:`SolveBatch` through its chip backend.

    The backend converts each shared operator exactly once and stitches
    per-element coefficient data before running the parallel solve.

    Parameters
    ----------
    batch : SolveBatch
        Captured batch of compatible solve requests.
    progress : bool, default=True
        Show backend progress.
    max_workers : int or None, default=None
        Worker processes for a backend that solves points in parallel, such as
        QuTiP. ``None`` takes the CPU count that loky reports, which honors
        ``LOKY_MAX_CPU_COUNT``, or fewer when the available memory cannot hold
        them. ``1`` solves in this process.
    """
    from quchip.results.results import SimulationBatchResult, wrap_solver_results_from_batch

    _check_max_workers(max_workers)
    if batch.batch_size == 0:
        return SimulationBatchResult([])

    from quchip.backend import BatchSolveError
    from quchip.dynamics.problem import assign_point_noise
    from dataclasses import replace

    batch = replace(batch, problems=tuple(assign_point_noise(list(batch.problems))))
    try:
        backend = batch.problems[0].backend
        if batch.has_shared_tlist:
            solver_results = backend.solve_batch(batch, progress=progress, max_workers=max_workers)
            result = SimulationBatchResult(wrap_solver_results_from_batch(solver_results, batch, backend))
        else:
            from quchip.dynamics.problem import solve_problem_list

            result = solve_problem_list(list(batch.problems), progress=progress, max_workers=max_workers,
                parameters=tuple(batch.params_at(index) for index in range(batch.batch_size)))
    except BatchSolveError as exc:
        raise BatchSolveError(exc.index, exc.detail, batch.params_at(exc.index)) from exc
    return result.with_sweep_metadata(shape=batch.shape, axes=batch.axes) if batch.axes else result


def solve_many(
    batch_or_problems: "SolveBatch | list[SolveProblem]",
    *,
    progress: bool = True,
    max_workers: int | None = None,
) -> "SimulationBatchResult":
    """Solve a native batch or an ordered collection of captured requests.

    Lists can mix independent models, grids and backends. Compatible requests
    share native execution, and each result keeps its own captured context.
    Mixed native array backends remain accessible through individual results.

    Parameters
    ----------
    batch_or_problems : SolveBatch or list of SolveProblem
        Requests to dispatch.
    progress : bool, default=True
        Show backend progress.
    max_workers : int or None, default=None
        Worker processes for a backend that solves points in parallel, such as
        QuTiP. ``None`` takes the CPU count that loky reports, which honors
        ``LOKY_MAX_CPU_COUNT``, or fewer when the available memory cannot hold
        them. ``1`` solves in this process.
    """
    if isinstance(batch_or_problems, SolveBatch):
        return solve_batch(batch_or_problems, progress=progress, max_workers=max_workers)
    _check_max_workers(max_workers)

    problems = list(batch_or_problems)
    from quchip.results.results import SimulationBatchResult

    if not problems:
        return SimulationBatchResult([])

    for i, problem in enumerate(problems):
        if not hasattr(problem, "engine_result") or not hasattr(problem, "chip"):
            raise TypeError(f"problems[{i}]: expected SolveProblem, got {type(problem).__name__}")

    from quchip.dynamics.problem import solve_problem_list

    return solve_problem_list(problems, progress=progress, max_workers=max_workers)


def _check_max_workers(max_workers: int | None) -> None:
    if max_workers is not None and (isinstance(max_workers, bool) or not isinstance(max_workers, int)
                                    or max_workers < 1):
        raise ValueError(f"max_workers must be a positive integer or None; got {max_workers!r}.")
