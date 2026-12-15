"""Build and solve backend-neutral stationary Lindblad problems."""

from __future__ import annotations

import math
import warnings
from types import MappingProxyType
from typing import Any

import numpy as np

from quchip.approximations import Exact
from quchip.backend.containers import PreparedStationary
from quchip.declarative.basis import eigenvalue_gap_limit
from quchip.dynamics.observables import decompose_eops, require_eops_mapping
from quchip.dynamics.problems import SteadyStateProblem
from quchip.dynamics.routes import liouvillian_route, plan_sectors, sector_route
from quchip.engine.assembly import analysis_matrix_ghz
from quchip.engine.ir import EngineResult
from quchip.engine.routes import WORKFLOWS, require_workflow
from quchip.results.steady_state import (
    SteadyStateBatchResult,
    SteadyStateResult,
    build_steady_state_result,
    stationary_expectations,
)
from quchip.utils.jax_utils import contains_tracer, maybe_concrete_scalar
from quchip.utils.stack import user_stacklevel
from quchip.utils.warning_categories import AccuracyWarning

_VACUUM = ("Without a drive the vacuum is stationary, and the lowering channels empty every sector with N >= 1, "
           "so the vacuum is the only stationary state.")


def build_steadystate_problem(
    chip: Any,
    *,
    e_ops: dict | None = None,
    options: dict | None = None,
    frame: Any | None = None,
    approximation: Any | None = None,
) -> SteadyStateProblem:
    """Resolve a chip into one static Lindblad steady-state request.

    Under an excitation cutoff, the request holds the projected model on the
    retained labels.

    Parameters
    ----------
    chip : Chip
        Chip to resolve.
    e_ops : dict or None, default=None
        Static expectation operators.
    options : dict or None, default=None
        Backend solver options. A dictionary, also an empty one, selects the
        backend's stationary Liouvillian.
    frame : FrameSpec or None, default=None
        Solve frame, or ``None`` to use the chip default.
    approximation : Approximation or None, default=None
        Solve approximation, or ``None`` to use the chip default.
    """
    require_workflow(chip, "steadystate()")
    require_eops_mapping(e_ops)
    backend = chip.backend
    engine_result = chip._resolve(frame=frame, approximation=approximation,
                                  _dense_compact=backend.dense_compact_operators)
    backend.check_model(engine_result)
    if engine_result.dynamic_terms:
        raise ValueError(
            "steadystate() requires a static resolved Hamiltonian; "
            f"found {len(engine_result.dynamic_terms)} dynamic term(s). Use QuantumSequence for time evolution."
        )
    if not engine_result.collapse_terms and math.prod(engine_result.dims) > 1:
        raise ValueError(
            "steadystate() requires a unique stationary state; this closed system has no collapse channels."
        )

    solver_e_ops = None
    e_ops_meta = None
    if e_ops is not None:
        solver_e_ops, e_ops_meta = decompose_eops(e_ops, chip, backend, engine_result.bases, engine_result)
    return SteadyStateProblem(
        chip=chip,
        engine_result=engine_result,
        e_ops=solver_e_ops,
        e_ops_meta=e_ops_meta,
        resolved_frame=engine_result.resolved_frame,
        options={} if options is None else options,
    )


def steadystate(
    chip: Any,
    *,
    e_ops: dict | None = None,
    options: dict | None = None,
    frame: Any | None = None,
    approximation: Any | None = None,
    check_cold: bool = False,
) -> SteadyStateResult:
    """Solve the unique static Lindblad steady state of a chip.

    A conserving chip with an excitation cutoff, or with more than 64 product
    states, returns the vacuum on its labels with ``N <= 1`` when the lowering
    channels prove it unique. Other chips, and every call with ``options``,
    solve the backend's stationary Liouvillian.

    Parameters
    ----------
    chip : Chip
        Chip to resolve.
    e_ops : dict or None, default=None
        Static expectation operators.
    options : dict or None, default=None
        Backend solver options. A dictionary, also an empty one, selects the
        backend's stationary Liouvillian.
    frame : FrameSpec or None, default=None
        Solve frame, or ``None`` to use the chip default.
    approximation : Approximation or None, default=None
        Solve approximation, or ``None`` to use the chip default.
    check_cold : bool, default False
        Under ``Exact()``, warn if the undriven, zero-temperature reference
        has less than 99% population in the dressed ground space. This can
        require a separate stationary solve. Traced states skip the check.
    """
    from quchip.observables import is_output_field

    require_workflow(chip, "steadystate()")
    require_eops_mapping(e_ops)
    workflow = WORKFLOWS["steadystate()"]
    if approximation is not None and approximation != chip.approximation:
        reason = "An approximation other than the chip's selects the backend's stationary Liouvillian."
    elif e_ops is not None and any(is_output_field(value) for value in e_ops.values()):
        reason = "Output observables need the resolved model, so the backend's stationary Liouvillian solves it."
    else:
        # The planner runs first, because the vacuum needs neither a solve nor the resolved product model.
        model, reason = plan_sectors(chip, workflow, labels=(), options=options)
        if model is not None:
            cutoff = model.max_total if model.sectors.cutoff is None else model.sectors.cutoff
            if model.unique(cutoff):
                if check_cold and isinstance(chip.approximation, Exact):
                    _check_vacuum(model._hamiltonian_ghz(model._levels(cutoff), relative=True))
                return _vacuum_result(chip, e_ops, model, frame,
                                      sector_route(model, 1, f"{reason} {_VACUUM}", solved=False))
            reason = (f"{reason} The lowering channels do not prove one stationary state, so the backend's "
                      "stationary Liouvillian solves it.")
    problem = build_steadystate_problem(
        chip,
        e_ops=e_ops,
        options=options,
        frame=frame,
        approximation=approximation,
    )
    result = solve_steadystate_problem(problem, reason=reason)
    if check_cold and isinstance(problem.engine_result.approximation, Exact):
        _check_cold_reference(chip, problem.engine_result, result, options)
    return result


def _warn_population(population: float, *, unchecked: int | None = None) -> None:
    """Report the population and, for an unchecked rank, the dimension needed to check it."""
    message = (
        f"Under Exact(), the undriven, zero-temperature reference has population {population} "
        "in the dressed ground eigenspace, below 0.99. Compare with RWA() and see PHYSICS.md §3.3."
    )
    if unchecked is not None:
        message += (" The uniqueness of the reference state was not checked. "
                    f"To check it, use options={{'diagnostic_max_dimension': {unchecked}}}.")
    warnings.warn(message, AccuracyWarning, stacklevel=user_stacklevel())


def _check_vacuum(hamiltonian: Any) -> None:
    """Check the unique stationary vacuum against every sector at vacuum energy zero."""
    # Conservation makes the vacuum an eigenstate. It has zero ground weight exactly when a sector lies lower.
    diagonal = hamiltonian.diagonal().real
    radius = np.asarray(abs(hamiltonian).sum(axis=1)).ravel() - abs(diagonal)
    if np.all(diagonal >= radius):
        return  # Gershgorin lower bound
    size = len(diagonal)
    if size <= 3:
        lowest = np.linalg.eigvalsh(hamiltonian.toarray())[0]
    else:
        from scipy.sparse.linalg import eigsh

        lowest = eigsh(hamiltonian, k=1, which="SA", return_eigenvectors=False)[0]
    if lowest < -size * np.finfo(float).eps * (abs(diagonal) + radius).max():
        _warn_population(0.)


def _ground_weight(hamiltonian: Any, rho: np.ndarray) -> float:
    """Return Tr(P_G rho) in the retained lab coordinates."""
    # A large common offset can split an exact degeneracy in eigh. Remove it on a copy.
    h = np.array(hamiltonian)
    diagonal = h.diagonal().real.copy()
    # Conversion to angular units and back can round distinct diagonals by one spacing each.
    rounding = 2 * np.spacing(abs(diagonal).max())
    h.flat[::len(h) + 1] -= diagonal[0]
    energies, vectors = np.linalg.eigh(h)
    limit = eigenvalue_gap_limit(energies)
    gaps = energies - energies[0]
    # With a relative gap below sqrt(eps), the eigenvectors can lose half their precision.
    # This window only selects a second diagonalization. It does not define a degeneracy.
    window = max(rounding, math.sqrt(np.finfo(energies.dtype).eps) * gaps[-1])
    if np.ptp(diagonal) and gaps[1] <= window and np.any((gaps > limit) & (gaps <= window)):
        # A common diagonal has one conversion error. Check that its block is isolated
        # and contains the entire low cluster before dropping the conversion allowance.
        block = diagonal == diagonal[np.argmax(abs(vectors[:, 0]))]
        uncertainty = max(limit, rounding)
        if (np.any(h[np.ix_(block, ~block)])
                or np.linalg.eigvalsh(h[np.ix_(~block, ~block)])[0] - energies[0] <= uncertainty):
            limit = uncertainty
        else:
            # Resolve the split without round-off from the higher levels. Keep the full bandwidth limit.
            indices = np.ix_(block, block)
            low = h[indices]
            np.fill_diagonal(low, 0.)
            energies, vectors = np.linalg.eigh(low)
            gaps = energies - energies[0]
            rho = rho[indices]
    ground = vectors[:, gaps <= limit]
    return float(np.vdot(ground, rho @ ground).real)


def _check_cold_reference(chip: Any, engine: EngineResult, result: SteadyStateResult, options: dict | None) -> None:
    """Read the undriven cold population in the retained coordinates of a concrete Exact() solve."""
    backend = chip.backend
    rho = backend.to_array(result.state)
    occupations = [d.thermal_occupation for d in chip.devices] + [c.input_occupation for c in engine.slh.channels]
    if contains_tracer((rho, result.nullity, occupations)):
        return
    nullity = result.nullity
    warm = any(n is not None and n != 0 for n in occupations)
    if warm or engine.applied_hamiltonian.static_terms or engine.resolved_frame.mode != "lab":
        from scipy.sparse.linalg import MatrixRankWarning

        # Zero retains spontaneous loss, even on a device with a thermal bath but no T1.
        if warm:
            chip = chip.with_params({
                path: 0. for path, (kind, _, name, value) in chip.parameter_targets().items()
                if value is not None and (
                    (kind == "device" and name == "thermal_occupation") or
                    (kind == "network" and name.startswith("component.") and name.endswith(".thermal_occupation"))
                )
            })
        rank = {k: v for k, v in (options or {}).items() if k in ("diagnostic_max_dimension", "rank_tolerance")}
        engine = chip._resolve(frame="lab", approximation=engine.approximation,
                               _dense_compact=backend.dense_compact_operators)
        if engine.dynamic_terms or not engine.collapse_terms:
            return
        problem = SteadyStateProblem(chip, engine, resolved_frame=engine.resolved_frame, options=rank)
        # Cooling or removing a pump can restore a stationary manifold.
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                reference = backend.steadystate(problem)
            except (MatrixRankWarning, np.linalg.LinAlgError):
                return
            except ValueError as error:
                # QuTiP's direct solver can wrap the sparse rank warning.
                if isinstance(error.__context__, MatrixRankWarning):
                    return
                raise
        rho = backend.to_array(reference.state)
        nullity = reference.nullity
    if nullity is not None and nullity != 1:
        return
    if not engine.static_terms:
        return  # Every state belongs to the ground space.
    rho = np.asarray(rho)
    trace = np.trace(rho).real
    if not np.isfinite(trace) or trace <= 0:
        return  # A singular, unchecked generator need not give a normalizable state.
    # Remove trace round-off from the population, leaving the state and its diagnostics untouched.
    population = _ground_weight(analysis_matrix_ghz(engine), rho) / trace
    if population < .99:
        _warn_population(population, unchecked=len(rho) if nullity is None else None)


def solve_steadystate_problem(
    problem: SteadyStateProblem, *, prepared: PreparedStationary | None = None, guess: Any | None = None,
    reason: str = "The request names the backend's stationary Liouvillian.",
) -> SteadyStateResult:
    """Solve an already assembled stationary problem, and raise when the backend reports a nullity other than one.

    ``guess`` is a native stationary state of a related problem. The backend
    can reuse it when it is also stationary here. ``reason`` explains the
    route in the result's diagnostics.
    """
    backend = problem.backend
    options = {"prepared": prepared, "guess": guess}
    backend_result = backend.steadystate(problem, **{key: value for key, value in options.items() if value is not None})
    nullity = maybe_concrete_scalar(backend_result.nullity)
    if nullity is not None and int(nullity) != 1:
        raise ValueError(
            "steadystate() requires a unique stationary state; "
            f"the resolved Liouvillian has nullity {int(nullity)}."
        )
    route = liouvillian_route(backend, problem.engine_result, reason)
    return build_steady_state_result(backend_result, problem, backend, diagnostics={"solver": route.name,
                                                                                     "route": route})


def _vacuum_result(chip: Any, e_ops: dict | None, model: Any, frame: Any, route: Any) -> SteadyStateResult:
    """Return the vacuum on the labels with ``N <= 1``, with observables on those labels.

    The vacuum is the same in every frame, so the result resolves only the
    frame record, not the model.
    """
    from quchip.engine.assembly import prepare_engine_assembly
    from quchip.engine.pulse_space import PulseSpace

    backend, bases = chip.backend, model.sectors.bases
    from quchip.engine.frames import static_frame

    _, resolved_frame = prepare_engine_assembly(chip, static_frame(chip, frame), chip.approximation)
    # A one-label density matrix reads as a ket in some backends, so the space keeps N = 1 as well.
    space = PulseSpace.create(model.dims, tuple(device.label for device in chip.devices), (0, 1), bases,
                              dense=backend.dense_compact_operators)
    vacuum = np.zeros((space.size, space.size), dtype=complex)
    vacuum[0, 0] = 1.0
    state = backend.from_array(vacuum, dims=[[space.size], [space.size]])
    operators, meta = (None, None) if e_ops is None else decompose_eops(e_ops, chip, backend, bases, space=space)
    values = None if operators is None else [backend.expect(operator, state) for operator in operators]
    return SteadyStateResult(
        state=state,
        residual=0.0,
        nullity=1,
        _condition_number=None,
        dims=space.dims,
        device_info=tuple((device.label, device.computational) for device in chip.devices),
        stats=MappingProxyType({"uniqueness_checked": True}),
        _backend=backend,
        _expectations=stationary_expectations(values, meta, resolved_frame, backend),
        frame=resolved_frame,
        excitation_space=space,
        diagnostics=MappingProxyType({"solver": route.name, "route": route, "retained_dimension": space.size}),
    )


def steadystate_batch(
    chip: Any,
    *axes: Any,
    e_ops: dict | None = None,
    options: dict | None = None,
    frame: Any | None = None,
    approximation: Any | None = None,
    progress: bool = True,
    check_cold: bool = False,
) -> SteadyStateBatchResult:
    """Solve stationary states over Cartesian or zipped parameter axes.

    Parameters
    ----------
    chip : Chip
        Chip to resolve.
    *axes : Sweep
        Cartesian or zipped parameter axes.
    e_ops : dict or None, default=None
        Static expectation operators.
    options : dict or None, default=None
        Backend solver options. A dictionary, also an empty one, selects the
        backend's stationary Liouvillian.
    frame : FrameSpec or None, default=None
        Solve frame, or ``None`` to use the chip default.
    approximation : Approximation or None, default=None
        Solve approximation, or ``None`` to use the chip default.
    progress : bool, default=True
        Show a progress bar.
    check_cold : bool, default False
        Apply the cold reference check of :func:`steadystate` at each point.
    """
    from quchip.sweep import iter_axis_points
    from quchip.utils.batching import axis_metadata

    shape, expanded = iter_axis_points(axes)
    iterator = expanded
    if progress:
        from tqdm import tqdm

        iterator = tqdm(expanded, desc="Steady state")

    results = [
        steadystate(
            chip.with_params(params),
            e_ops=e_ops,
            options=options,
            frame=frame,
            approximation=approximation,
            check_cold=check_cold,
        )
        for _, params in iterator
    ]
    return SteadyStateBatchResult(
        results,
        shape=shape,
        axes=axis_metadata(axes),
    )
