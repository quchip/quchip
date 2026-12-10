"""Solve requests that quchip hands to a backend.

:class:`SolveProblem` and :class:`SolveBatch` are the frozen requests of a
time-domain solve, :class:`SteadyStateProblem` the request of a stationary
solve, and :class:`CoherenceResponseProblem` the frequency response on the
coherences between adjacent excitation sectors. The chip owns the backend
selection, so ``options`` must not hold a ``"backend"`` key.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import numpy as np

from quchip.engine.ir import EngineResult
from quchip.utils.jax_utils import contains_tracer
from quchip.utils.values import capture_solve_input

if TYPE_CHECKING:
    from quchip.declarative.signals import ScalarModulation


def _solver_of(chip: Any) -> Any:
    """Return the backend that solves a problem of *chip*.

    Inside one of the chip's own calls, and on an install without a solver
    library, ``chip.backend`` is the array kernel, which has no solver. The
    chip then names its solver backend, or raises the ``ImportError`` of the
    missing library.
    """
    from quchip.algebra.array import ArrayAlgebra

    backend = chip.backend
    if isinstance(backend, ArrayAlgebra):
        from quchip.chip.chip import solver_backend

        return solver_backend(chip)
    return backend


def _reject_backend_option(options: dict[str, Any], *, cls_name: str) -> dict[str, Any]:
    """Reject a chip-owned ``"backend"`` key and return a defensive copy of ``options``.

    Backend selection is chip-owned, so a ``"backend"`` key in solver options
    violates that rule. The returned dict is a fresh copy so callers cannot
    mutate the stored options after construction.
    """
    if "backend" in options:
        raise ValueError(
            f"{cls_name}.options must not contain 'backend'. "
            "Backend selection is chip-owned -- use chip.backend instead."
        )
    return dict(options)


StateStorage: TypeAlias = Literal["all", "final", "none"]


@dataclass(frozen=True)
class SolveProblem:
    """Immutable simulation request handed from the chip pipeline to a backend.

    Backend selection is captured separately from ``options``.
    ``e_ops_meta`` reconstructs flattened band expectations into public
    dict-keyed observables.

    Attributes
    ----------
    chip : Chip
        Source chip captured by the request.
    engine_result : EngineResult
        Frozen resolved physics.
    initial_state : state_like
        Initial ket or density matrix in solver coordinates.
    tlist : array_like
        Solver times in ns.
    e_ops : sequence or None
        Backend-ready expectation operators.
    e_ops_meta : object or None
        Metadata used to reconstruct public observables.
    resolved_frame : ResolvedFrame
        Captured integration and demodulation frame.
    solver : str or None
        Explicit solver selection.
    options : dict
        Backend solver options. A ``"backend"`` key is rejected.
    run_args : dict
        Native trajectory call keywords, separate from integrator options.
    monitoring : dict or None
        Captured channel-index to (efficiency, phase) selection. Prepare it with with_monitoring().
    truncation : object or None
        Captured boundary-population plan.
    states : {"all", "final", "none"} or None
        None keeps native stochastic defaults. Deterministic requests resolve it to all.
    backend : Backend
        Captured backend owner.
    device_info : tuple
        Device labels and computational flags in subsystem order.
    """

    chip: Any  # Chip (typed as Any to avoid runtime import cycles)
    engine_result: Any  # EngineResult
    initial_state: Any
    tlist: Any
    e_ops: Any = None
    e_ops_meta: Any = None
    resolved_frame: Any = None
    solver: str | None = None
    options: dict[str, Any] = field(default_factory=dict)
    truncation: Any = field(default=None, repr=False, compare=False, kw_only=True)
    states: StateStorage | None = field(default=None, kw_only=True)
    run_args: dict[str, Any] = field(default_factory=dict, kw_only=True)
    monitoring: dict[int, tuple[Any, Any]] | None = field(default=None, kw_only=True)
    backend: Any = field(default=None, repr=False, compare=False, kw_only=True)
    device_info: tuple[tuple[str, bool], ...] = field(default=(), kw_only=True)

    @property
    def stochastic(self) -> bool:
        """Return if an explicitly selected native solver produces trajectories."""
        return self.solver not in (None, "sesolve", "mesolve")

    @property
    def dissipation(self) -> bool:
        """Return if this calculation includes the resolved dissipators."""
        return self.engine_result.dissipation

    def solver_name(self, backend: Any) -> str:
        """Return the selected solver name.

        An explicit ``solver`` takes precedence, but ``sesolve`` is rejected for a density
        matrix. Otherwise, select ``sesolve`` only for a ket with no collapse terms, and
        ``mesolve`` for a density matrix or any problem with collapse terms.

        Parameters
        ----------
        backend : Backend
            Backend used to classify the initial state.
        """
        is_ket = backend.is_ket(self.initial_state)
        if self.solver is not None:
            if self.solver == "sesolve" and not is_ket:
                raise ValueError("sesolve evolves kets only; a density matrix needs mesolve.")
            if self.solver == "sesolve" and self.engine_result.collapse_terms:
                raise ValueError(
                    "sesolve cannot include dissipation; use mesolve or explicitly build with dissipation=False."
                )
            return self.solver
        return "sesolve" if is_ket and not self.engine_result.collapse_terms else "mesolve"

    def __post_init__(self) -> None:
        if self.solver not in (None, "sesolve", "mesolve", "mcsolve", "ssesolve", "smesolve",
                               "jssesolve", "dssesolve", "dsmesolve"):
            raise ValueError(f"Unknown solver {self.solver!r}.")
        if self.run_args and not self.stochastic:
            raise ValueError("run_args requires an explicitly selected native trajectory solver.")
        if self.states is None and not self.stochastic:
            object.__setattr__(self, "states", "all")
        if self.states not in (None, "all", "final", "none"):
            raise ValueError('states must be "all", "final", or "none".')
        options = _reject_backend_option(self.options, cls_name="SolveProblem")
        if "t0" in options:
            raise ValueError("The initial-state time is tlist[0]; set tlist instead of option 't0'.")
        if not self.stochastic and {"store_states", "store_final_state"} & options.keys():
            raise ValueError('Use states="all"|"final"|"none" instead of storage flags in options.')
        reserved = {"H", "state", "psi0", "rho0", "tlist", "tsave", "e_ops", "exp_ops", "options",
                    "c_ops", "sc_ops", "jump_ops"} & self.run_args.keys()
        if reserved:
            raise ValueError(f"run_args cannot override assembled inputs: {sorted(reserved)}")
        object.__setattr__(self, "options", options)
        for name in ("monitoring", "run_args", "options", "tlist", "e_ops"):
            object.__setattr__(self, name, capture_solve_input(getattr(self, name)))
        if self.backend is None and self.chip is not None:
            object.__setattr__(self, "backend", _solver_of(self.chip))
        if not self.device_info:
            object.__setattr__(self, "device_info", tuple(
                (device.label, device.computational) for device in getattr(self.chip, "devices", ())
            ))
        if self.truncation is None and self.chip is not None and isinstance(self.engine_result, EngineResult):
            from quchip.dynamics.truncation import capture_truncation

            object.__setattr__(self, "truncation", capture_truncation(self.chip, self.engine_result))
        copy_state = getattr(self.initial_state, "copy", None)
        if copy_state is not None:
            object.__setattr__(self, "initial_state", copy_state())


@dataclass(frozen=True)
class CoherenceResponseProblem:
    """Frequency response on adjacent excitation-sector coherences.

    Attributes
    ----------
    frequencies : array_like
        Probe frequencies in GHz.
    hamiltonians : tuple of array_like
        Sector Hamiltonians in rad/ns, ordered by excitation number from zero.
    lowering : tuple of array_like
        Channel blocks from N to N-1, shaped (channels, d[N-1], d[N]).
        Entry zero is unused and has zero rows.
    conserving : tuple of array_like
        Number-conserving channel blocks, shaped (conserving_channels, d[N], d[N]).
    sources : tuple of array_like
        Negative probe commutators on (N,N-1), shaped (d[N], d[N-1], inputs).
        Entry zero is unused and has zero columns.
    scattering : array_like
        Complete instantaneous SLH scattering matrix.
    plane_indices : tuple of int
        Selected external channels in input and output order.
    inbound_transfer, outbound_transfer : array_like
        Reference-plane transfer factors, shaped (frequencies, channels).
    """

    frequencies: Any
    hamiltonians: tuple[Any, ...]
    lowering: tuple[Any, ...]
    conserving: tuple[Any, ...]
    sources: tuple[Any, ...]
    scattering: Any
    plane_indices: tuple[int, ...]
    inbound_transfer: Any
    outbound_transfer: Any


@dataclass(frozen=True)
class SteadyStateProblem:
    """Immutable static Lindblad request handed from a chip to its backend.

    Attributes
    ----------
    chip : Chip
        Source chip captured by the request.
    engine_result : EngineResult
        Frozen static resolved physics.
    e_ops : sequence or None
        Backend-ready expectation operators.
    e_ops_meta : object or None
        Metadata used to reconstruct public observables.
    resolved_frame : ResolvedFrame
        Captured stationary frame.
    options : dict
        Backend solver options.
    backend : Backend
        Captured backend owner.
    device_info : tuple
        Device labels and computational flags in subsystem order.
    """

    chip: Any
    engine_result: EngineResult
    e_ops: Any = None
    e_ops_meta: Any = None
    resolved_frame: Any = None
    options: dict[str, Any] = field(default_factory=dict)
    backend: Any = field(default=None, repr=False, compare=False, kw_only=True)
    device_info: tuple[tuple[str, bool], ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "options",
            capture_solve_input(_reject_backend_option(self.options, cls_name="SteadyStateProblem")),
        )
        object.__setattr__(self, "e_ops", capture_solve_input(self.e_ops))
        if self.backend is None:
            object.__setattr__(self, "backend", _solver_of(self.chip))
        if not self.device_info:
            object.__setattr__(self, "device_info", tuple(
                (device.label, device.computational) for device in self.chip.devices
            ))


@dataclass(frozen=True)
class SolveBatch:
    """Explicit solve problems sharing one dispatch owner and sweep shape.

    Attributes
    ----------
    chip : Chip
        Source chip for the batch.
    problems : tuple of SolveProblem
        Compatible frozen requests in flat sweep order.
    params : array_like or None
        Bound parameter mappings on the sweep grid.
    shape : tuple of int
        Sweep-grid shape.
    axes : tuple
        Named sweep-axis metadata.
    """

    chip: Any
    problems: tuple[SolveProblem, ...]
    params: Any = None
    shape: tuple[int, ...] = ()
    axes: tuple[tuple[str, Any], ...] = ()
    # Original collection coordinates for errors raised during compiled execution.
    _failure_context: tuple[tuple[int, dict[str, Any]], ...] = field(default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "axes", capture_solve_input(self.axes))
        if not self.problems:
            return
        reference = self.problems[0]
        expected_dynamic = len(reference.engine_result.dynamic_terms)
        expected_dims = tuple(reference.engine_result.dims)
        for index, problem in enumerate(self.problems):
            if problem.backend is not reference.backend:
                raise ValueError("Every SolveProblem in a SolveBatch must share a captured backend.")
            actual_dynamic = len(problem.engine_result.dynamic_terms)
            if actual_dynamic != expected_dynamic:
                raise ValueError(
                    f"SolveProblem {index} has {actual_dynamic} dynamic terms; expected {expected_dynamic}."
                )
            if tuple(problem.engine_result.dims) != expected_dims:
                raise ValueError(
                    f"SolveProblem {index} has dims {tuple(problem.engine_result.dims)}; "
                    f"expected {expected_dims}. Structural settings cannot vary in a SolveBatch."
                )
            if (problem.solver != reference.solver or problem.options != reference.options
                    or problem.states != reference.states):
                raise ValueError("Every SolveProblem in a SolveBatch must share solver options.")
            if (problem.tlist is not reference.tlist
                    and not contains_tracer((problem.tlist, reference.tlist))
                    and np.array_equal(np.asarray(problem.tlist), np.asarray(reference.tlist))):
                object.__setattr__(problem, "tlist", reference.tlist)

    @property
    def has_shared_tlist(self) -> bool:
        """Return if every point has the same captured time grid."""
        return all(problem.tlist is self.problems[0].tlist for problem in self.problems)

    @property
    def batch_size(self) -> int:
        return len(self.problems)

    @property
    def initial_states(self) -> tuple[Any, ...]:
        return tuple(problem.initial_state for problem in self.problems)

    @property
    def tlist(self) -> Any:
        if not self.has_shared_tlist:
            raise ValueError("Batch points have different time grids; inspect each problem's tlist.")
        return self.problems[0].tlist

    def signals_for(self, slot: int) -> tuple[ScalarModulation, ...]:
        """Return one dynamic slot across all batch points.

        Parameters
        ----------
        slot : int
            Dynamic-term index.
        """
        return tuple(
            problem.engine_result.dynamic_terms[slot].time_dependence
            for problem in self.problems
        )

    def __len__(self) -> int:
        return self.batch_size

    def __iter__(self) -> Iterator[SolveProblem]:
        for index in range(self.batch_size):
            yield self.element(index)

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, slice):
            return [self.element(index) for index in range(*item.indices(self.batch_size))]
        return self.element(item)

    def params_at(self, point: int | tuple[int, ...]) -> dict[str, Any]:
        """Return sweep values at one grid coordinate.

        Parameters
        ----------
        point : int or tuple of int
            Flat index or multidimensional sweep coordinate.
        """
        if self.params is None:
            return {}
        if self.shape == ():
            if point not in (0, ()):
                raise IndexError(f"Scalar batch only accepts 0 or (), got {point!r}")
            return dict(self.params.item().items())
        coordinate = point if isinstance(point, tuple) else np.unravel_index(point, self.shape)
        return dict(self.params[coordinate].items())

    def element(self, index: int) -> SolveProblem:
        """Return one solve request by flat batch index.

        Parameters
        ----------
        index : int
            Flat batch index.
        """
        return self.problems[index]


def aggregate_batch_metadata(engine_results: list[EngineResult]) -> dict[str, Any]:
    """Conservatively combine advisory solver hints across batch points.

    Parameters
    ----------
    engine_results : list of EngineResult
        Resolved models of the batch points, with at least one entry.
    """
    metadata = dict(engine_results[0].metadata)
    for key in ("max_carrier_freq_ghz", "spectral_bound_ghz", "max_step_ns"):
        metadata.pop(key, None)

    for key in ("max_carrier_freq_ghz", "spectral_bound_ghz"):
        values = [result.metadata[key] for result in engine_results if key in result.metadata]
        if values:
            metadata[key] = max(values)

    step_values = [result.metadata.get("max_step_ns") for result in engine_results]
    non_none = [value for value in step_values if value is not None]
    if len(non_none) == len(step_values) and non_none:
        metadata["max_step_ns"] = min(non_none)
    return metadata
