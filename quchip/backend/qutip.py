"""QuTiP implementation of the :mod:`quchip.backend.protocol` backend interface.

QuTiP stores operators as ``qutip.Qobj`` (sparse CSR by default, dense on
request). This backend converts engine IR into ``Qobj`` / ``QobjEvo`` form and
dispatches the ``sesolve``/``mesolve`` drivers directly.

The reusable ``loky`` process pool parallelizes batched sweeps and
heterogeneous problem lists.

References
----------
* Johansson, Nation, Nori, *QuTiP 2*, Comput. Phys. Commun. 183, 1760 (2012)
* Breuer & Petruccione, *The Theory of Open Quantum Systems* (OUP, 2002)
"""
# QuTiP solvers release the GIL only partially, so processes are faster than
# threads. The workers do the final `QobjEvo` assembly, so the main process
# never pays for it.

from __future__ import annotations

import cmath
import math
import multiprocessing
import os
import warnings
from concurrent.futures import BrokenExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from functools import partial, reduce
from typing import Any, Callable, Sequence

import numpy as np
import qutip
from qutip import Qobj
from qutip.solver.integrator import IntegratorDiag
from qutip.solver.mcsolve import MCSolver
from qutip.solver.mesolve import MESolver
from qutip.solver.sesolve import SESolver
from scipy import sparse

from quchip.utils.memory import dense_bytes, fits_memory, require_memory, sparse_lu_bytes
from quchip.backend._response import stationary_condition_number
from quchip.utils.values import DeferredValue
from quchip.algebra.dims import default_solver_steps
from quchip.backend.containers import (
    BatchSolveError,
    _DEFAULT_SOLVE_OPTIONS,
    DeferredBatch,
    PreparedHamiltonian,
    PreparedStationary,
    SolverResult,
    SteadyStateSolverResult,
)
from quchip.backend.protocol import Backend
from quchip.algebra import Operator, State
from quchip.declarative.signals import decompose_carrier_bands, evaluate_signal_program, signal_window_bounds
from quchip.utils.jax_utils import contains_tracer, maybe_concrete_scalar
from quchip.utils.stack import user_stacklevel
from quchip.utils.warning_categories import AutoChoiceWarning, QuchipWarning


@dataclass(frozen=True)
class _QuTiPBatchShared:
    """Shared per-batch state travelling through :attr:`DeferredBatch.shared`.

    It is opaque to the engine, and :meth:`QuTiPBackend.solve_batch` consumes it
    to build one ``QobjEvo`` per element inside a loky worker.
    """

    static_rhs: tuple[Qobj | None, ...]
    dynamic_qobjs: tuple[tuple[Qobj, ...], ...]
    sample_tlist: Any
    dynamic_signals: tuple[tuple[Any, ...], ...]


@dataclass(frozen=True)
class _QuTiPBatchDynamics:
    """The generator inputs of batch points that differ only in their initial state and ``e_ops``."""

    static_rhs: Qobj | None
    dynamic_qobjs: tuple[Qobj, ...]
    dynamic_signals: tuple[Any, ...]
    c_ops: tuple[Qobj, ...]
    solver_name: str
    options: dict[str, Any]


def _coeff_callable(signal: Any) -> Callable[[float, Any], complex]:
    """Build a scalar coefficient callable ``c(t)`` from a signal program AST."""
    def _coeff(time: float, _args: Any = None) -> complex:
        value = np.asarray(evaluate_signal_program(signal, time, xp=np), dtype=complex)
        return complex(value.item()) if value.ndim == 0 else complex(value.reshape(-1)[0])

    return _coeff


# Resolve slow, carrier-free envelopes even with a two-point output tlist.
_MIN_ENVELOPE_SAMPLES = 1001
# Window cost scales with pulse width, not idle-span length; the floor resolves sub-ns pulses.
_WINDOW_SUBGRID_POINTS_PER_NS = 40.0
_MIN_WINDOW_INTERIOR_SAMPLES = 41
# QuTiP's own default for its adaptive integrators.
_QUTIP_DEFAULT_RTOL = 1e-6
# A window that needs more samples uses the exact callable: about 80 MB per window at this cap.
_MAX_WINDOW_SAMPLES = 2_000_000


class _OversizedWindow(NotImplementedError):
    """A window whose linear interpolant would need more than ``_MAX_WINDOW_SAMPLES`` samples."""
# Zero-valued margins expose each discontinuity; a sparse skeleton covers the remaining zero plateau.
_WINDOW_EDGE_PADDING_NS = 1.0
_CANONICAL_BASE_SKELETON_POINTS = 3


def _collect_window_bounds(signal: Any) -> list[tuple[float, float]]:
    """Concrete absolute windows used to refine QuTiP's coefficient grid."""
    bounds = []
    for start, stop in signal_window_bounds(signal):
        start, stop = maybe_concrete_scalar(start), maybe_concrete_scalar(stop)
        if start is not None and stop is not None and stop > start:
            bounds.append((start, stop))
    return bounds


def _window_interior_samples(envelope: Any, start: float, stop: float, rtol: float) -> int:
    """Return the samples that keep a window's linear interpolant within ``rtol`` of its peak.

    Linear interpolation with step h is off by at most ``h² max|f''| / 8``.
    Setting that to ``rtol max|f|`` gives ``h = sqrt(8 rtol max|f| / max|f''|)``.
    Second differences on a probe grid at the base rate estimate ``max|f''|``,
    leaving out the stencils that straddle an envelope feature, such as a step.
    The base rate of 40 points/ns, with at least 41 points, is the minimum.
    """
    width = float(stop) - float(start)
    intervals = width * _WINDOW_SUBGRID_POINTS_PER_NS
    # The curvature probe itself must fit. A long window can overflow
    # the floating-point count before it can be converted to an integer.
    if (not math.isfinite(intervals) or intervals > _MAX_WINDOW_SAMPLES - 1
            or _MIN_WINDOW_INTERIOR_SAMPLES > _MAX_WINDOW_SAMPLES):
        return _MAX_WINDOW_SAMPLES + 1
    base = max(math.ceil(intervals) + 1, _MIN_WINDOW_INTERIOR_SAMPLES)
    # The window edges are left out: the envelope can jump there.
    probe = np.linspace(start, stop, base)[1:-1]
    values = _sample_coeff_array(envelope, probe)
    peak = float(np.max(np.abs(values)))
    if peak == 0.0:
        return base
    step = probe[1] - probe[0]
    curvature = np.abs(values[2:] - 2 * values[1:-1] + values[:-2]) / step**2
    from quchip.dynamics.sampling import signal_features

    for local, offsets in signal_features(envelope):
        for time in local + offsets[-1]:
            curvature[(probe[:-2] < time) & (time < probe[2:])] = 0.0
    largest = float(np.max(curvature)) if curvature.size else 0.0
    if largest == 0.0:
        return base
    needed = width / np.sqrt(8 * rtol * peak / largest)
    return max(base, int(np.ceil(needed)) + 1) if np.isfinite(needed) else _MAX_WINDOW_SAMPLES + 1


def _window_sample_counts(envelope: Any, base_grid: Any, rtol: float) -> list[tuple[float, float, int]]:
    """Return each window of an envelope, clipped to the solve span, with its interior sample count."""
    base = np.asarray(base_grid, dtype=float)
    lo, hi = base[0], base[-1]
    counts = []
    for start, stop in _collect_window_bounds(envelope):
        clipped_start, clipped_stop = max(start, lo), min(stop, hi)
        if clipped_stop > clipped_start:
            counts.append((clipped_start, clipped_stop,
                           _window_interior_samples(envelope, clipped_start, clipped_stop, rtol)))
    return counts


def _local_window_subgrid(start: float, stop: float, interior_n: int) -> np.ndarray:
    """Resolve a window with exact edge nodes, *interior_n* interior points, and zero-valued margins."""
    width = stop - start
    interior = np.linspace(start, stop, interior_n)

    pad = min(_WINDOW_EDGE_PADDING_NS, max(width, 1e-9))
    outside_n = max(int(np.ceil(pad * _WINDOW_SUBGRID_POINTS_PER_NS)), 3)
    before = np.linspace(start - pad, start, outside_n, endpoint=False)
    after = np.linspace(stop, stop + pad, outside_n + 1)[1:]

    return np.unique(np.concatenate([before, interior, after, [start, stop]]))


def _bracketed_feature_times(local: np.ndarray, offsets: tuple[float, ...]) -> np.ndarray:
    """Return absolute feature times with a close knot on each side of each one.

    The two knots keep a discontinuity at a feature time sharp in a linear
    interpolant, after any pulse start and line delay. The gap never drops below
    two float spacings of 1 ns, so a feature at t = 0 gets no subnormal neighbor.
    """
    times = local + offsets[-1]
    # With n shifts, placing a knot and evaluating the signal there round at most 2n + 1 times.
    # Each rounding moves a time by at most one float spacing of twice the largest clock
    # magnitude. A gap of 2n + 2 such spacings keeps each knot on its side of the feature.
    clock = np.max(np.abs(times[:, None] - np.asarray(offsets)), axis=1)
    gap = 2 * len(offsets) * np.spacing(np.maximum(2 * clock, 1.0))
    return np.concatenate([times - gap, times, times + gap])


def _augmented_sample_grid(envelope: Any, base_grid: Any, rtol: float = _QUTIP_DEFAULT_RTOL) -> np.ndarray:
    """Return the base grid for an envelope without windows.

    Otherwise, combine the solve-span skeleton, the bracketed feature times and
    the local window subgrids, whose rate follows ``rtol``. Window accuracy
    must not depend on output-tlist density or idle-span length. Raises
    :class:`_OversizedWindow` when a window needs more than
    ``_MAX_WINDOW_SAMPLES`` samples.
    """
    if not _collect_window_bounds(envelope):
        return np.asarray(base_grid, dtype=float)
    base = np.asarray(base_grid, dtype=float)
    lo, hi = base[0], base[-1]
    from quchip.dynamics.sampling import signal_features

    counts = _window_sample_counts(envelope, base, rtol)
    if any(count > _MAX_WINDOW_SAMPLES for _, _, count in counts):
        raise _OversizedWindow
    pieces = [np.linspace(lo, hi, _CANONICAL_BASE_SKELETON_POINTS)]
    # Feature times include every window edge, so a pulse edge and an envelope
    # step listed in sampling_times() stay sharp, including at a grid endpoint.
    pieces.extend(_bracketed_feature_times(local, offsets) for local, offsets in signal_features(envelope))
    pieces.extend(_local_window_subgrid(start, stop, count) for start, stop, count in counts)
    grid = np.unique(np.concatenate(pieces))
    return grid[(grid >= lo) & (grid <= hi)]


def _sample_coeff_array(signal: Any, sample_tlist: Any) -> np.ndarray:
    """Sample a signal program over *sample_tlist* as a 1-D complex array.

    A time-independent envelope (e.g. a carrier band's ``Constant``) yields
    a scalar. Broadcast it to the grid length so it matches *sample_tlist*.
    """
    arr = np.asarray(evaluate_signal_program(signal, sample_tlist, xp=np), dtype=complex).ravel()
    return np.broadcast_to(arr, (len(sample_tlist),)).copy()


# Linear interpolation cannot overshoot the discontinuous zero plateau, unlike cubic interpolation
# across dense pulse knots and sparse idle knots. Non-windowed envelopes retain the cubic default.
_WINDOWED_COEFFICIENT_ORDER = 1

# QuTiP 5 assembles a Lindblad superoperator term by term and keeps one term per
# time-dependent Hamiltonian part. With dense inputs, measured assembly peaks near
# six dense D²×D² arrays plus four per time-dependent part. With CSR inputs each
# term is added into a running sum whose output is sized for both operands before
# trimming, so the previous sum, the new term and the new sum coexist: measured
# peaks stay below three copies of the final storage.
_DENSE_SUPEROPERATOR_PEAK_COPIES = 6
_DENSE_SUPEROPERATOR_COPIES_PER_PART = 4
_SPARSE_SUPEROPERATOR_PEAK_COPIES = 3


def _trace_product(observable: Qobj, response: Qobj) -> Any:
    """Return the trace of the product of two QuTiP operators."""
    return (observable * response).tr()


def _coefficient_term(part: Any) -> bool:
    """Whether a QuTiP term has a fixed matrix and a scalar coefficient."""
    return isinstance(part, list) and len(part) == 2 and isinstance(part[0], Qobj) and callable(part[1])


def _operator_parts(operator: Any) -> list[Any]:
    """Use the full shape and dense bound for a function with unknown support."""
    if isinstance(operator, (list, tuple)):
        return [part for item in operator for part in _operator_parts(item)]
    if isinstance(operator, qutip.QobjEvo):
        parts = [part[0] if _coefficient_term(part) else part for part in operator.to_list()]
        return [part if isinstance(part, Qobj) else operator for part in parts]
    return [operator]


def _dense_superoperator_bytes(hamiltonian_parts: Sequence[Any]) -> int:
    """Return the peak bytes of a Liouvillian assembly from dense inputs."""
    dimension = int(hamiltonian_parts[0].shape[0])
    copies = _DENSE_SUPEROPERATOR_PEAK_COPIES + _DENSE_SUPEROPERATOR_COPIES_PER_PART * (len(hamiltonian_parts) - 1)
    return copies * 16 * dimension**4


def _superoperator_peak_bytes(hamiltonian: Any, collapse_ops: Sequence[Any]) -> int:
    """Estimate QuTiP's peak memory while assembling a Lindblad superoperator.

    Each lift of H or c†c copies its support D times. Every pair of
    jump entries can contribute to c* ⊗ c, even if the product is tiny.
    Multiple static jumps share coordinates in the final sum.
    """
    hamiltonian_parts = _operator_parts(hamiltonian)
    collapse_parts = [_operator_parts(op) for op in collapse_ops]
    dimension = int(hamiltonian_parts[0].shape[0])
    dense = _dense_superoperator_bytes(hamiltonian_parts)
    parts = [*hamiltonian_parts, *(part for group in collapse_parts for part in group)]
    if any(not isinstance(part, Qobj) or isinstance(part.data, qutip.data.Dense) for part in parts):
        return dense

    def pattern(part: Qobj) -> sparse.csr_matrix:
        return part.data_as(copy=False).tocsr().astype(bool)

    entries = 2 * dimension * sum(pattern(part).nnz for part in hamiltonian_parts)
    if collapse_parts:
        supports = [sum((pattern(part) for part in group[1:]), start=pattern(group[0])) for group in collapse_parts]
        separate = sum(len(group) ** 2 * matrix.nnz**2 for group, matrix in zip(collapse_parts, supports))
        if any(len(group) > 1 for group in collapse_parts):
            entries += separate
        else:
            union = sum(supports[1:], start=supports[0])
            entries += min(separate, union.nnz**2)
        products = [matrix.T @ matrix for matrix in supports]
        entries += 2 * dimension * sum(products[1:], start=products[0]).nnz
    index_bytes = np.dtype(qutip.core.data.base.idxint_dtype).itemsize
    # A drive without paired terms has two lifts per part and a separate static dissipator.
    matrices = len(hamiltonian_parts)
    if isinstance(hamiltonian, qutip.QobjEvo) and collapse_ops:
        matrices = 2 * matrices + 1
    pointers = (dimension**2 + 1) * matrices
    storage = (16 + index_bytes) * entries + index_bytes * pointers
    return min(dense, _SPARSE_SUPEROPERATOR_PEAK_COPIES * storage)


def _superoperator_fits(hamiltonian: Any, collapse_ops: Sequence[Any]) -> bool:
    """Return whether QuTiP can assemble the D²×D² Liouvillian in the available memory."""
    # The dense bound is an upper bound that needs no operator scan.
    return (fits_memory(_dense_superoperator_bytes(_operator_parts(hamiltonian)))
            or fits_memory(_superoperator_peak_bytes(hamiltonian, collapse_ops)))


def _require_superoperator_memory(hamiltonian: Any, collapse_ops: Sequence[Any], *, task: str, remedy: str) -> None:
    """Raise before QuTiP assembles a Liouvillian that cannot fit in memory."""
    parts = _operator_parts(hamiltonian)
    dimension = int(parts[0].shape[0])
    # The dense bound is an upper bound that needs no operator scan.
    if fits_memory(_dense_superoperator_bytes(parts)):
        return
    require_memory(
        _superoperator_peak_bytes(hamiltonian, collapse_ops),
        task=f"{task} at Hilbert dimension D = {dimension}",
        remedy=remedy,
    )


# Dense canonical payloads with at most this fraction of nonzero entries are
# stored as CSR. Below it CSR uses less memory than dense storage, including in
# every superoperator term built from the operator.
_CSR_MAX_FILL = 0.25

# Cap diag at Hilbert D=64 for sesolve and Liouvillian D²=1024 (Hilbert D=32) for mesolve.
# The mesolve setup scales roughly as D⁶ in time and D⁴ in memory.
_MAX_STATIC_HILBERT_DIM = 64
_MAX_STATIC_LIOUVILLIAN_DIM = 1024
_ADAPTIVE_OPTIONS = {"atol", "rtol", "nsteps", "max_step"}


class _PendingMethod(Enum):
    """Keep adaptive controls until a constant open generator passes the condition check."""

    DIAG = "diag"


class _CheckedDiag(IntegratorDiag):
    """Check the basis QuTiP inverts for a constant Lindblad or no-jump generator."""

    def __init__(self, system: Any, options: Any) -> None:
        # MCSolver passes −iH and each −c†c/2 separately. Diagonalization
        # needs their matrix sum, which QobjEvo(t) can trim on sparse data.
        if system.isconstant and system.num_elements > 1:
            system = qutip.QobjEvo(reduce(_add_operators, system.to_list()), compress=False)
        super().__init__(system, options)
        # QuTiP 5.3 exposes its eigenvectors and inverse. If the integrator
        # no longer exposes them, check the basis of the same eigensolver.
        vectors, inverse = getattr(self, "U", None), getattr(self, "Uinv", None)
        if isinstance(vectors, qutip.data.Data) and isinstance(inverse, qutip.data.Data):
            norm = qutip.data.norm.one
            condition = norm(vectors) * norm(inverse)
        else:
            data = system(0).to(options.get("eigensolver_dtype", "dense")).data
            _, vectors = qutip.data.eigs(data, False)
            condition = np.linalg.cond(vectors.to_array(), p=1).real
        # Each change of coordinates can amplify roundoff by κ₁(V).
        # Require that at least half of double precision survives.
        if not np.isfinite(condition) or condition >= 1 / math.sqrt(np.finfo(float).eps):
            raise np.linalg.LinAlgError("Ill-conditioned generator eigenbasis.")


class _CheckedMESolver(MESolver):
    """Select the checked integrator locally without changing QuTiP's registry."""

    @classmethod
    def avail_integrators(cls) -> dict[str, Any]:
        return {**super().avail_integrators(), "diag": _CheckedDiag}


class _CheckedMCSolver(MCSolver):
    """Apply the same check to an explicitly diagonalized no-jump evolution."""

    @classmethod
    def avail_integrators(cls) -> dict[str, Any]:
        return {**super().avail_integrators(), "diag": _CheckedDiag}


def _constant_solver(generator: Qobj, options: dict[str, Any]) -> MESolver:
    """Fall back to adaptive integration only for an automatic diagonalization."""
    method = options.get("method")
    automatic = method is _PendingMethod.DIAG
    if not automatic and method != "diag":
        return MESolver(generator, options=options)
    # Even for a sparse generator, diag keeps dense eigenvectors and their
    # inverse in addition to the matrix and diagonalization workspace.
    peak = dense_bytes(*generator.shape, copies=6)
    if not automatic:
        require_memory(peak, task="QuTiP's diagonalized Liouvillian", remedy="Use an adaptive integrator.")
    if not automatic or fits_memory(peak):
        trial = {key: value for key, value in options.items() if not automatic or key not in _ADAPTIVE_OPTIONS}
        trial["method"] = "diag"
        try:
            return _CheckedMESolver(generator, options=trial)
        except np.linalg.LinAlgError as error:
            if not automatic:
                raise ValueError(
                    "QuTiP method='diag' requires a well-conditioned Liouvillian eigenbasis. "
                    "Use an adaptive integrator such as method='dop853'."
                ) from error
    return MESolver(generator, options={**options, "method": "vern9", "rtol": 1e-10, "atol": 1e-12})


_Interpolants = list[tuple[list[tuple[float, float]], np.ndarray, np.ndarray, Any]]


def _interpolant(grid: np.ndarray, values: np.ndarray, bounds: list[tuple[float, float]],
                 shared: _Interpolants | None) -> Any:
    """Reuse a sampled coefficient only for identical windows, knots and values.

    The windows also select the interpolation order. QuTiP's coefficient equality uses a tolerance.
    """
    if shared is not None:
        for edges, times, samples, coefficient in shared:
            if edges == bounds and np.array_equal(times, grid) and np.array_equal(samples, values):
                return coefficient
    coefficient = (qutip.coefficient(values, tlist=grid, order=_WINDOWED_COEFFICIENT_ORDER)
                   if bounds else qutip.coefficient(values, tlist=grid))
    if shared is not None:
        shared.append((bounds, grid, values, coefficient))
    return coefficient


def _envelope_coefficient(envelope: Any, sample_tlist: Any, rtol: float = _QUTIP_DEFAULT_RTOL,
                          oversized: list[bool] | None = None, shared: _Interpolants | None = None) -> Any:
    """Sample windowed envelopes locally with linear interpolation to avoid edge ringing.
    Use the base grid otherwise, or an exact callable when no concrete grid is available
    or a window needs too many samples. Such a window appends to ``oversized``."""
    if sample_tlist is None:
        return qutip.coefficient(_coeff_callable(envelope))
    bounds = _collect_window_bounds(envelope)
    try:
        grid = _augmented_sample_grid(envelope, sample_tlist, rtol)
    except NotImplementedError as error:
        if oversized is not None and isinstance(error, _OversizedWindow):
            oversized.append(True)
        return qutip.coefficient(_coeff_callable(envelope))
    return _interpolant(grid, _sample_coeff_array(envelope, grid), bounds, shared)


def _task_rtol(task: Any) -> float:
    rtol = task.options.get("rtol")
    return _QUTIP_DEFAULT_RTOL if rtol is None else float(rtol)


def _oversized_windows(signals: Sequence[Any], sample_tlist: Any, rtol: float) -> bool:
    """Return whether a pulse window needs more linear samples than the cap, so it uses the exact callable."""
    if sample_tlist is None:
        return False
    for signal in signals:
        # Assembly rejects a traced signal with its own error.
        if contains_tracer(signal):
            continue
        for band in decompose_carrier_bands(signal):
            try:
                counts = _window_sample_counts(band.envelope, sample_tlist, rtol)
            except NotImplementedError:
                continue
            if any(count > _MAX_WINDOW_SAMPLES for _, _, count in counts):
                return True
    return False


def _warn_callable_windows() -> None:
    """Warn that a pulse window uses the exact envelope callable."""
    warnings.warn(
        f"QuTiP evaluates a pulse window as a Python callable, because at this rtol its linear samples would "
        f"exceed {_MAX_WINDOW_SAMPLES:,}. The result is exact but slower; a looser rtol or the dynamiqs backend is "
        "faster.",
        AutoChoiceWarning,
        stacklevel=user_stacklevel(),
    )


def _carrier(rate: complex, t: float, *args: Any, **kwargs: Any) -> complex:
    """Evaluate a carrier at a concrete time, with a module-level callable for trajectory workers."""
    return cmath.exp(rate * t)


def _carrier_coefficient(freq: Any) -> Any:
    """Keep exp(i·freq·t) analytic, with angular freq in rad/ns."""
    return qutip.coefficient(partial(_carrier, 1j * complex(freq)))


def _summed_envelope_coefficient(envelopes: Sequence[Any], sample_tlist: Any,
                                 rtol: float, oversized: list[bool] | None, shared: _Interpolants | None) -> Any:
    """Return one coefficient equal to the sum of the envelopes' own coefficients.

    Linear interpolants of windowed envelopes add exactly on the union of
    their grids, and cubic interpolants on one shared grid add their samples,
    since interpolation is linear in the data. Envelopes without a concrete
    grid keep their exact callables.
    """
    if sample_tlist is None or len(envelopes) == 1:
        parts = [_envelope_coefficient(envelope, sample_tlist, rtol, oversized, shared) for envelope in envelopes]
    else:
        parts = []
        linear: list[tuple[np.ndarray, np.ndarray]] = []
        cubic: list[tuple[np.ndarray, np.ndarray]] = []
        bounds: list[tuple[float, float]] = []
        for envelope in envelopes:
            try:
                grid = np.asarray(_augmented_sample_grid(envelope, sample_tlist, rtol), dtype=float)
            except NotImplementedError as error:
                if oversized is not None and isinstance(error, _OversizedWindow):
                    oversized.append(True)
                parts.append(qutip.coefficient(_coeff_callable(envelope)))
                continue
            samples = _sample_coeff_array(envelope, grid)
            edges = _collect_window_bounds(envelope)
            bounds.extend(edges)
            (linear if edges else cubic).append((grid, samples))
        if cubic and all(np.array_equal(grid, cubic[0][0]) for grid, _ in cubic):
            total = np.asarray(sum(samples for _, samples in cubic))
            parts.append(_interpolant(cubic[0][0], total, [], shared))
        else:
            parts.extend(qutip.coefficient(samples, tlist=grid) for grid, samples in cubic)
        if linear:
            union = np.unique(np.concatenate([grid for grid, _ in linear]))
            total = np.zeros(union.shape, dtype=complex)
            for grid, samples in linear:
                nonzero = np.flatnonzero(samples)
                if nonzero.size == 0:
                    continue
                # The interpolant vanishes beyond the nodes bracketing its nonzero samples.
                lo = np.searchsorted(union, grid[max(nonzero[0] - 1, 0)])
                hi = np.searchsorted(union, grid[min(nonzero[-1] + 1, grid.size - 1)], side="right")
                nodes = union[lo:hi]
                total[lo:hi] += np.interp(nodes, grid, samples.real) + 1j * np.interp(nodes, grid, samples.imag)
            parts.append(_interpolant(union, total, bounds, shared))
    total = parts[0]
    for part in parts[1:]:
        total = total + part
    return total


def _sparse_snapshot(pattern: Qobj, weights: sparse.csr_matrix, coefficients: tuple, tail: tuple, t: float) -> Qobj:
    """Evaluate one sparse linear combination in fresh storage, including its own row and column indices."""
    factors = np.array([c(t) if c is not None else 1.0 for c in coefficients], dtype=complex)
    result = pattern.copy()
    result.data_as(copy=False).data[:] = weights @ factors
    # At the first dense operator the sum is dense already and QuTiP preserves both quadratures.
    for op, coefficient in tail:
        result += op if coefficient is None else coefficient(t) * op
    return result


class _CoefficientHamiltonian(qutip.QobjEvo):
    """Keep QuTiP's coefficient terms for matmul and their full phases when requesting H(t).

    QuTiP tidies real and imaginary components separately on every sparse
    addition. A rotating exchange can lose a quadrature near a phase axis
    even when both terms survived compression. At a snapshot, each stored
    coordinate gets the dot product of its operator entries and coefficients.
    """

    def copy(self) -> _CoefficientHamiltonian:
        return type(self)(self, compress=False)

    def __call__(self, t: float, _args: dict | None = None, **kwargs: Any) -> Qobj:
        if _args is not None or kwargs:
            # The positional mapping takes precedence in QobjEvo. Its default copy would compress the terms.
            kwargs.update(_args or {})
            return type(self)(self, args=kwargs, compress=False)(t)
        snapshot = self._snapshot()
        return super().__call__(t) if snapshot is None else snapshot(t)

    def _snapshot(self) -> Callable[[float], Qobj] | None:
        """Capture the current sparse terms. A solver can keep this map for its integration."""
        matrices, coefficients = [], []
        tail: list[tuple[Qobj, Any]] = []
        for part in self.to_list():
            if isinstance(part, Qobj):
                op, coefficient = part, None
            elif _coefficient_term(part):
                op, coefficient = part
            else:
                return None
            if tail or isinstance(op.data, qutip.data.Dense):
                tail.append((op, coefficient))
            elif isinstance(op.data, (qutip.data.CSR, qutip.data.Dia)):
                matrices.append(op.data_as(copy=False))
                coefficients.append(coefficient)
            else:
                return None
        if len(matrices) < 2:
            return None
        # A row in the stack identifies both an operator and its local row. Only the union of
        # their stored coordinates needs a row in the sparse map from coefficients to entries.
        height, width = self.shape
        entries = sparse.vstack(matrices, format="coo")
        term, row = np.divmod(entries.row, height)
        coordinates, index = np.unique(row.astype(np.int64) * width + entries.col, return_inverse=True)
        weights = sparse.csr_matrix((entries.data, (index, term)), shape=(len(coordinates), len(matrices)))
        pattern = sparse.csr_matrix(
            (np.zeros(len(coordinates), complex), np.divmod(coordinates, width)), shape=self.shape,
        )
        template = Qobj(pattern, dims=self.dims, dtype="CSR", copy=False)
        return partial(_sparse_snapshot, template, weights, tuple(coefficients), tuple(tail))


def _assemble_qobjevo(static_rhs: Qobj | None, op_signal_pairs: Any, sample_tlist: Any,
                      rtol: float = _QUTIP_DEFAULT_RTOL, oversized: list[bool] | None = None) -> qutip.QobjEvo:
    """Combine an optional static operator and dynamic entries into a QobjEvo.

    Carrier bands acting through equal operators at one concrete frequency
    share a coefficient, ``(Σ_k envelope_k(t))·exp(i·freq·t)``, so a solver
    step applies each operator once per carrier frequency however many
    pulses and crosstalk paths drive it. ``rtol`` sets the sample rate of
    windowed envelopes, and a window over the sample cap appends to ``oversized``.
    """
    groups: dict[tuple, tuple[Qobj, Any, list[Any]]] = {}
    for op, signal in op_signal_pairs:
        QuTiPBackend._validate_input(signal)
        key = _canonical_key(op)
        for band in decompose_carrier_bands(signal):
            freq = maybe_concrete_scalar(band.freq)
            groups.setdefault((key, id(band) if freq is None else freq), (op, band.freq, []))[2].append(band.envelope)
    # QuTiP's compression can drop a weak operator or merge two that differ by a small transition.
    # Sum the coefficients of identical operators, retaining analytic carriers.
    shared: _Interpolants = []
    parts: dict[tuple, list[Any]] = {}
    for (key, _), (op, freq, envelopes) in groups.items():
        carrier = maybe_concrete_scalar(freq) != 0.0
        coefficient = _summed_envelope_coefficient(envelopes, sample_tlist, rtol, oversized,
                                                   None if carrier else shared)
        if carrier:
            coefficient = coefficient * _carrier_coefficient(freq)
        if key in parts:
            parts[key][1] = parts[key][1] + coefficient
        else:
            parts[key] = [op, coefficient]
    # Apply a common interpolant once so the integrator sees both directions as one drive.
    # Add the underlying matrices directly because Qobj addition can tidy away a small CSR entry.
    drives: dict[tuple[int, str], list[Any]] = {}
    for op, coefficient in parts.values():
        identity = id(coefficient), repr(op.dims)
        if identity in drives:
            pair = drives[identity]
            pair[0] = _add_operators(pair[0], op)
        else:
            drives[identity] = [op, coefficient]
    terms: list[Any] = list(drives.values())
    if static_rhs is not None:
        terms.append(static_rhs)
    return _CoefficientHamiltonian(terms, compress=False)


def _operator_at_time(operator: qutip.QobjEvo, t: float) -> Qobj:
    """Evaluate a QobjEvo through a Python signature that QuTiP can inspect and pickle."""
    return operator(t)


def _for_compressing_solver(rhs: Any) -> Any:
    """Protect an operator that QuTiP compresses in a Liouvillian, matrix form or trajectory solver.

    A copy of a time-dependent operator can lose parts, even its last varying part. In that case pass the
    assembled operator as one function of time. Copies then retain its exact grouping.
    """
    if isinstance(rhs, qutip.QobjEvo):
        copied = qutip.QobjEvo(rhs)
        if copied.num_elements != rhs.num_elements or copied.isconstant != rhs.isconstant:
            if isinstance(rhs, _CoefficientHamiltonian):
                snapshot = rhs._snapshot()
                if snapshot is not None:
                    return qutip.QobjEvo(snapshot)
            return qutip.QobjEvo(partial(_operator_at_time, rhs))
    return rhs


def _add_operators(left: Qobj, right: Qobj) -> Qobj:
    """Keep both quadratures of a sparse sum, including entries below QuTiP's tidy-up tolerance."""
    if (isinstance(left.data, qutip.data.Dense) or isinstance(right.data, qutip.data.Dense)
            or left.dims != right.dims):
        return left + right
    data = left.data_as(copy=False) + right.data_as(copy=False)
    return Qobj(data.tocsr(), dims=left.dims, superrep=left.superrep, copy=False)


def _jump_product(left: Qobj, right: Qobj) -> Qobj:
    """Compute c†c without an absolute cutoff on a rate or one of its quadratures."""
    if isinstance(right.data, qutip.data.Dense):
        return left @ right
    product = left.data_as(copy=False) @ right.data_as(copy=False)
    return Qobj(product.tocsr(), dims=[left.dims[0], right.dims[1]], copy=False)


class _SparseJump(Qobj):
    """A QuTiP trajectory jump whose squared norm retains weak transitions.

    The Monte Carlo solver copies each jump and forms c† @ c to select
    the channel at a click. An ordinary sparse product can set its rate
    to zero even when c acts correctly on the state.
    """

    def copy(self) -> Qobj:
        return _SparseJump(self.data, dims=self.dims)

    def __rmatmul__(self, left: Any) -> Any:
        if isinstance(left, Qobj) and left.dims == self.dims and not isinstance(left.data, qutip.data.Dense):
            return _jump_product(left, self)
        return NotImplemented


def _trajectory_jump(operator: Any) -> Any:
    """Keep the jump product exact for trajectory weights and off-diagonal matrix inputs."""
    if isinstance(operator, Qobj) and not isinstance(operator.data, qutip.data.Dense):
        return _SparseJump(operator.data, dims=operator.dims)
    return operator


def _constant_operator(operator: Qobj, t: float) -> Qobj:
    """Expose an operator as a separate factor in QuTiP's matrix form."""
    return operator


def _matrix_operator(operator: Any) -> Any:
    """Apply constant factors directly to the density matrix.

    Compressing H − i Σ c†c/2 into a single sparse matrix would apply
    QuTiP's tidy-up to the products and sums. A callable keeps the factors
    separate and preserves the D×D storage of the matrix formulation.
    """
    if isinstance(operator, qutip.QobjEvo) and operator.isconstant:
        operator = reduce(_add_operators, operator.to_list())
    if isinstance(operator, Qobj):
        return qutip.QobjEvo(partial(_constant_operator, operator))
    return _for_compressing_solver(operator)


def _diffusive_factors(hamiltonian: Any, jumps: list[Qobj]) -> tuple[Any, list[Any]]:
    """Keep the constant sparse products of the stochastic solver above QuTiP's absolute cutoff.

    A binary64 component with exponent e is a multiple of 2**(e−53).
    If every jump component lies on a grid of step 2**b, their products
    and sums lie on the grid of step 2**(2b). Move a common power of two
    into the jumps and its square into H, with the inverse factors as
    constant coefficients. QuTiP now forms the lifts just once. The
    measurement operators and drift include the inverse factors.
    """
    settings = qutip.settings.core
    tol = max(settings["atol"], settings["auto_tidyup_atol"] if settings["auto_tidyup"] else 0.)
    if not tol:
        return hamiltonian, jumps
    cutoff = math.frexp(tol)[1]
    shift, highest = 0, 0
    for index, operator in enumerate([*jumps, hamiltonian]):
        if not isinstance(operator, Qobj):
            continue
        data = operator.data_as(copy=False)
        entries = data.data if sparse.issparse(data) else data
        parts = np.abs(np.ravel(entries, order="K").view(float))
        peak = parts.max(initial=0.)
        if not peak:
            continue
        high = math.frexp(peak)[1]
        low = math.frexp(parts.min(initial=np.inf, where=parts > 0))[1] - 53
        if index == len(jumps):
            highest = max(highest, high)
            shift = max(shift, (cutoff - low + 1) // 2)
        else:
            # Reserve a bit for heterodyne splitting by √2 and one for the half rate.
            highest = max(highest, 2 * high)
            shift = max(shift, (cutoff + 2) // 2 + 1 - low)
    # Bound the real and imaginary sums over all jump products and both lifts.
    margin = (8 * len(jumps) * hamiltonian.shape[0] + 2).bit_length()
    if highest + 2 * shift + margin >= np.finfo(float).maxexp:
        raise ValueError("The range of rates in the diffusive generator would overflow QuTiP's sparse lift.")
    scale = math.ldexp(1., shift)
    if isinstance(hamiltonian, Qobj):
        hamiltonian = qutip.QobjEvo([hamiltonian * (scale * scale), qutip.coefficient(1 / (scale * scale))])
    coefficient = qutip.coefficient(1 / scale)
    return hamiltonian, [qutip.QobjEvo([op * scale, coefficient]) for op in jumps]


def _static_liouvillian(hamiltonian: Qobj | None, collapse_ops: Sequence[Qobj]) -> Qobj:
    """Lift Kρ + ρK† + Σ cρc† with K = −iH − Σ c†c/2, retaining small sparse entries."""
    drift = None if hamiltonian is None else -1j * hamiltonian
    for op in collapse_ops:
        decay = -.5 * _jump_product(op.dag(), op)
        drift = decay if drift is None else _add_operators(drift, decay)
    assert drift is not None
    result = _add_operators(qutip.spre(drift), qutip.spost(drift.dag()))
    for op in collapse_ops:
        result = _add_operators(result, qutip.sprepost(op, op.dag()))
    return result


def _canonical_key(op: Qobj) -> tuple:
    """Content key of an operator, equal for equal matrices however stored and whatever the sign of a zero."""
    matrix = (op.data_as("csr_matrix") if isinstance(op.data, qutip.data.CSR) else sparse.csr_matrix(op.full())).copy()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return (repr(op.dims), matrix.indptr.astype(np.int64).tobytes(), matrix.indices.astype(np.int64).tobytes(),
            (matrix.data + 0.0).tobytes())


# Times at which a Hamiltonian's paired coefficients must be conjugate before
# its terms are lifted as Hermitian.
_HERMITIAN_CHECK_TIMES = 129


def _is_hermitian_sum(terms: Sequence[list], tlist: Any) -> bool:
    """Whether ``Σ_k c_k(t)·A_k`` is Hermitian: each operator's adjoint carries the conjugate coefficient."""
    classes: dict[tuple, tuple[Qobj, list[Any]]] = {}
    for op, coefficient in terms:
        classes.setdefault(_canonical_key(op), (op, []))[1].append(coefficient)
    span = np.asarray(tlist, dtype=float)
    times = np.linspace(span[0], span[-1], _HERMITIAN_CHECK_TIMES)
    sums = {key: np.array([sum(c(t) for c in coefficients) for t in times])
            for key, (_, coefficients) in classes.items()}
    for key, (op, _) in classes.items():
        partner = sums.get(_canonical_key(op.dag()))
        values = sums[key]
        if partner is None or not np.allclose(partner, values.conj(), rtol=1e-12,
                                              atol=1e-12 * np.abs(values).max(initial=0.0)):
            return False
    return True


def _lindblad_generator(hamiltonian: Any, collapse_ops: Sequence[Any], tlist: Any) -> tuple[Any, Qobj] | None:
    """Lift a Hamiltonian with static jumps, returning its varying and constant parts.

    For a Hermitian H(t), each drive c(t)·A contributes a single part
    −ic(t) (spre(A) − spost(A)). Check the pairing before using this
    identity. Otherwise keep both actions and lift the jumps separately.
    Return None for native inputs outside these forms.
    """
    if hamiltonian.issuper or not all(isinstance(op, Qobj) and op.isoper for op in collapse_ops):
        return None
    if isinstance(hamiltonian, Qobj):
        return None, _static_liouvillian(hamiltonian, collapse_ops)
    static, dynamic = [], []
    callable_operator = False
    for part in hamiltonian.to_list():
        if isinstance(part, Qobj):
            static.append(part)
        elif _coefficient_term(part):
            dynamic.append(part)
        else:
            callable_operator = True
            break
    if not (static or collapse_ops):
        return None
    if callable_operator or (dynamic and not _is_hermitian_sum(dynamic, tlist)):
        if not collapse_ops:
            return None
        # Keep −i(Hρ − ρH†) as two actions. QuTiP compresses the sum in
        # liouvillian(), which can remove the entire static dissipator.
        generator = -1j * (qutip.spre(hamiltonian) - qutip.spost(hamiltonian.dag()))
        return generator, _static_liouvillian(None, collapse_ops)
    h0 = None
    for op in static:
        h0 = op if h0 is None else _add_operators(h0, op)
    constant = _static_liouvillian(h0, collapse_ops)
    if not dynamic:
        return None, constant
    generator = qutip.QobjEvo(
        [[-1j * _add_operators(qutip.spre(op), -qutip.spost(op)), coefficient] for op, coefficient in dynamic],
        compress=False,
    )
    return generator, constant


# Integrators that only apply the right-hand side to their state, so they can integrate a packed one.
_PACKED_STATE_METHODS = frozenset({"adams", "bdf", "lsoda", "dop853", "vern7", "vern9", "tsit5"})
# The packed right-hand side runs in Python; below this Hilbert dimension its call
# overhead outweighs the halved sparse and vector work (break-even near 40).
_PACKED_STATE_MIN_DIMENSION = 48
# SciPy releases the GIL in sparse products, so a packed product with at least
# this many stored entries splits its rows over threads; a smaller one finishes
# before the hand-off pays.
_THREADED_PRODUCT_MIN_NNZ = 200_000
# Sparse products are bound by memory bandwidth and stop gaining near four threads.
_MAX_PRODUCT_THREADS = 4
# Scaling the inputs by the coefficients joins the threads when it writes at least
# this many entries; a shorter pass finishes before a second hand-off pays.
_THREADED_SCALING_MIN_ENTRIES = 500_000
# Thread pools by (process id, size): a forked child starts its own pool.
_product_pools: dict[tuple[int, int], ThreadPoolExecutor] = {}


def _thread_setting(name: str) -> int | None:
    value = os.environ.get(name, "").strip()
    return int(value) if value.isdigit() and int(value) > 0 else None


def _product_threads() -> int:
    """Threads for a packed master-equation product.

    ``QUCHIP_NUM_THREADS`` sets the count. Otherwise a child process, such as
    a sweep worker, uses one thread because its siblings share the machine.
    ``OMP_NUM_THREADS`` applies next, and the default is up to four of the
    CPUs available to the process.
    """
    explicit = _thread_setting("QUCHIP_NUM_THREADS")
    if explicit is not None:
        return explicit
    if multiprocessing.parent_process() is not None:
        return 1
    available = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    return _thread_setting("OMP_NUM_THREADS") or max(1, min(_MAX_PRODUCT_THREADS, available))


def _row_blocks(matrix: sparse.csr_matrix, count: int) -> list[tuple[int, int, sparse.csr_matrix]]:
    """Contiguous row blocks of a CSR matrix holding about equal numbers of stored entries."""
    if count <= 1:
        return [(0, matrix.shape[0], matrix)]
    bounds = np.searchsorted(matrix.indptr, np.linspace(0, matrix.nnz, count + 1)).clip(0, matrix.shape[0])
    bounds[0], bounds[-1] = 0, matrix.shape[0]
    return [(int(lo), int(hi), matrix[lo:hi]) for lo, hi in zip(bounds[:-1], bounds[1:]) if hi > lo]


def _share(pool: ThreadPoolExecutor, task: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
    """Run ``task`` over ``items``, the first on this thread and the rest on ``pool``, and return the results."""
    pending = [pool.submit(task, item) for item in items[1:]]
    first = task(items[0])
    return [first, *(future.result() for future in pending)]


def _product_pool(threads: int) -> ThreadPoolExecutor:
    key = (os.getpid(), threads)
    pool = _product_pools.get(key)
    if pool is None:
        pool = _product_pools[key] = ThreadPoolExecutor(threads, thread_name_prefix="quchip-product")
    return pool


class _HermitianPacking:
    """Index maps between a column-stacked density matrix and its packed upper triangle."""

    def __init__(self, dimension: int) -> None:
        rows, cols = np.triu_indices(dimension)
        order = np.lexsort((rows, cols))
        rows, cols = rows[order], cols[order]
        self.dimension, self.size = dimension, rows.size
        self.upper = rows + cols * dimension
        self.index = np.full((dimension, dimension), -1, dtype=np.int64)
        self.index[rows, cols] = np.arange(rows.size)
        lower_rows, lower_cols = np.tril_indices(dimension, -1)
        self.lower = lower_rows + lower_cols * dimension
        self.mirror = self.index[lower_cols, lower_rows]

    def split(self, superoperator: Qobj) -> list[sparse.csr_matrix]:
        """Rows (i ≤ j) of a superoperator as its parts acting on the packed ``x`` and on ``conj(x)``."""
        data = superoperator.data
        matrix = data.as_scipy() if hasattr(data, "as_scipy") else sparse.csr_matrix(data.to_array())
        rows = sparse.csr_matrix(matrix)[self.upper].tocoo()
        i, j = rows.col % self.dimension, rows.col // self.dimension
        upper = i <= j
        shape = (self.size, self.size)
        return [
            sparse.csr_matrix((rows.data[upper], (rows.row[upper], self.index[i[upper], j[upper]])), shape=shape),
            sparse.csr_matrix((rows.data[~upper], (rows.row[~upper], self.index[j[~upper], i[~upper]])), shape=shape),
        ]

    def pack(self, vector: np.ndarray) -> np.ndarray:
        return vector[self.upper]

    def unpack(self, packed: np.ndarray) -> np.ndarray:
        vector = np.empty(self.dimension**2, dtype=complex)
        vector[self.upper] = packed
        vector[self.lower] = np.conj(packed[self.mirror])
        return vector


class _PackedLindbladian(qutip.QobjEvo):
    """Lindblad generator acting on the packed upper triangle of a Hermitian density matrix.

    The rows (i ≤ j) of ``L·vec(ρ)`` read the lower triangle of ``ρ`` as the
    conjugate of the upper one, so each part acts as ``A·x + B·conj(x)`` on the
    packed state ``x``, and one stacked sparse product applies every part. A
    large product splits into row blocks on threads (see ``_product_threads``).
    Each row sums in the same order, so the result does not depend on the split.
    """

    def __init__(self, constant: Qobj, dynamic: Sequence[list], packing: _HermitianPacking) -> None:
        super().__init__(qutip.qeye(packing.size))
        superoperators = (constant, *(op for op, _ in dynamic))
        stacked = sparse.hstack([block for op in superoperators for block in packing.split(op)], format="csr")
        threads = _product_threads() if stacked.nnz >= _THREADED_PRODUCT_MIN_NNZ else 1
        self._blocks = _row_blocks(stacked, threads)
        # The calling thread takes the first share of each step while the pool runs the rest.
        self._pool = _product_pool(len(self._blocks) - 1) if len(self._blocks) > 1 else None
        span = 2 * packing.size
        bounds = np.linspace(0, span, len(self._blocks) + 1).astype(int)
        threaded_scaling = span * len(dynamic) >= _THREADED_SCALING_MIN_ENTRIES
        self._chunks = list(zip(bounds[:-1], bounds[1:])) if threaded_scaling else [(0, span)]
        self._coefficients = [coefficient for _, coefficient in dynamic]
        # The stacked input [x, conj(x), c_1·x, c_1·conj(x), ...]; row k of ``_scaled`` is c_k·[x, conj(x)].
        self._inputs = np.empty(len(superoperators) * span, dtype=complex)
        self._state, self._conjugate = self._inputs[:packing.size], self._inputs[packing.size:span]
        self._scaled = self._inputs[span:].reshape(len(dynamic), span)
        self._factors = np.empty((len(dynamic), 1), dtype=complex)

    def _scale_inputs(self, chunk: tuple[int, int]) -> None:
        low, high = chunk
        np.multiply(self._inputs[low:high], self._factors, out=self._scaled[:, low:high])

    def _apply(self, added: np.ndarray | None, scale: complex, block: tuple[int, int, sparse.csr_matrix]) -> np.ndarray:
        low, high, rows = block
        product = rows @ self._inputs
        if scale != 1:
            product *= scale
        if added is not None:
            product += added[low:high]
        return product

    def matmul_data(self, t: Any, state: Any, out: Any = None, scale: complex = 1) -> Any:
        x = state.as_ndarray() if isinstance(state, qutip.data.Dense) else state.to_array()
        self._state[:] = x.reshape(-1)
        np.conjugate(self._state, out=self._conjugate)
        self._factors[:, 0] = [coefficient(t) for coefficient in self._coefficients]
        added = None
        if out is not None:
            added = (out.as_ndarray() if isinstance(out, qutip.data.Dense) else out.to_array()).reshape(-1)
        if self._pool is None:
            self._scale_inputs(self._chunks[0])
            result = self._apply(added, scale, self._blocks[0])
        else:
            _share(self._pool, self._scale_inputs, self._chunks)
            result = np.concatenate(_share(self._pool, partial(self._apply, added, scale), self._blocks))
        return qutip.data.Dense(result.reshape(-1, 1), copy=False)


class _HermitianMESolver(MESolver):
    """``MESolver`` integrating the packed upper triangle of a Hermitian density matrix.

    A Hermiticity-preserving generator keeps ``ρ`` Hermitian, so the strictly
    lower triangle carries no information: the integrator advances half the
    entries and applies half the sparse rows. Saved states are unpacked, so
    results, expectation values and options behave as for ``MESolver``.
    """

    def __init__(self, generator: Any, constant: Qobj, *, options: dict[str, Any]) -> None:
        dynamic = generator.to_list()
        self._packed = None
        super().__init__(generator, [constant], options=options)
        self._packing = _HermitianPacking(math.isqrt(constant.shape[0]))
        self._packed = _PackedLindbladian(constant, dynamic, self._packing)
        self._integrator = self._get_integrator()

    def _get_integrator(self) -> Any:
        if self._packed is None:
            return super()._get_integrator()
        return self.avail_integrators()[self._options["method"]](self._packed, self.options)

    def _prepare_state(self, state: Qobj) -> Any:
        vector = super()._prepare_state(state).to_array().reshape(-1)
        return qutip.data.Dense(self._packing.pack(vector).reshape(-1, 1), copy=False)

    def _restore_state(self, data: Any, *, copy: bool = True) -> Qobj:
        vector = self._packing.unpack(data.to_array().reshape(-1))
        return super()._restore_state(qutip.data.Dense(vector.reshape(-1, 1), copy=False), copy=False)


def _packs_hermitian_state(state: Any, options: dict[str, Any]) -> bool:
    """Whether a lifted master equation from ``state`` can integrate a packed Hermitian state."""
    method = options.get("method", MESolver.solver_options["method"])
    if not isinstance(method, str) or method not in _PACKED_STATE_METHODS:
        return False
    return state.shape[0] >= _PACKED_STATE_MIN_DIMENSION and (state.isket or (state.isoper and state.isherm))


# A reused stationary state may leave a residual of at most this many machine
# epsilons of the generator's scale, as a direct solve does.
_STATIONARY_REUSE_EPS = 16


def _annihilates(liouvillian: sparse.csr_matrix, state: Any) -> bool:
    """Whether a superoperator maps ``state`` to zero to round-off."""
    size = math.isqrt(liouvillian.shape[0])
    if not isinstance(state, Qobj) or not state.isoper or state.shape != (size, size):
        return False
    vector = state.full().reshape(-1, order="F")
    scale = float(abs(liouvillian).sum(axis=0).max()) * float(np.linalg.norm(vector))
    return bool(np.linalg.norm(liouvillian @ vector) <= _STATIONARY_REUSE_EPS * np.finfo(float).eps * scale)


def _require_lu_memory(matrix: Any) -> None:
    """Raise before SuperLU factorizes a stationary generator whose factors cannot fit in memory."""
    size = matrix.shape[0]
    # The estimate never exceeds a dense matrix, so the pattern needs no analysis when one fits.
    if fits_memory(dense_bytes(size, size)):
        return
    require_memory(
        sparse_lu_bytes(matrix),
        task=f"Factorizing the {size} × {size} stationary generator",
        remedy="Reduce the device cutoffs. This estimate is low; the factors usually need more memory.",
    )


def _direct_steady_state(liouvillian: sparse.csr_matrix, dims: Sequence[int]) -> Qobj | None:
    """Solve as ``qutip.steadystate``'s default direct method does, without its option scope.

    QuTiP adds ``w·vec(1)ᵀ`` to the generator's first row, with ``w`` the mean
    magnitude of its non-negligible entries, solves for ``w·e₀`` and keeps the
    Hermitian part. Its solve runs inside an option scope whose entry and exit
    rebuild every data-layer dispatcher, which takes longer than the solve for
    small systems. Returns ``None`` for a generator without entries.
    """
    atol = qutip.settings.core["atol"]
    data = liouvillian.data
    significant = (np.abs(data.real) > atol) | (np.abs(data.imag) > atol)
    if not significant.any():
        return None
    weight = float(np.abs(data[significant]).mean())
    size = liouvillian.shape[0]
    n = math.isqrt(size)
    trace = sparse.csr_matrix(
        (np.full(n, weight, dtype=complex), (np.zeros(n, dtype=int), np.arange(0, size, n + 1))), shape=(size, size),
    )
    constrained = (liouvillian + trace).tocsr()
    # Only the trace row's component (for a conserving chip, the elements of zero excitation difference) has a
    # nonzero right-hand side. Others solve to zero, and a transposed one holds the conjugate matrix: solving one
    # of each pair finds a singular one, and spsolve reports it, filling the whole state with NaN.
    count, labels = sparse.csgraph.connected_components(abs(constrained), directed=False)  # abs keeps imaginary edges
    transposed = labels[np.arange(size) % n * n + np.arange(size) // n]
    partner = np.empty(count, dtype=labels.dtype)
    partner[labels] = transposed
    kept = labels <= partner[labels] if np.array_equal(partner[labels], transposed) else np.full(size, True)
    _require_lu_memory(block := constrained[kept][:, kept])
    vector = np.zeros(size, dtype=complex)
    vector[kept] = sparse.linalg.spsolve(block, np.where(np.arange(size) == 0, weight, 0j)[kept])
    rho = vector.reshape(n, n, order="F")
    return Qobj(0.5 * (rho + rho.conj().T), dims=[list(dims), list(dims)], isherm=True)


# A loky reusable executor respawns its worker pool after a short idle window
# (10 s by default), and that respawn costs ~3 s on the next sweep. Sweeps in an
# interactive session arrive minutes apart, so the pool is kept warm for an hour.
_POOL_IDLE_TIMEOUT_S = 3600
# Each loky worker imports quchip, QuTiP and JAX, which takes about 190 MB
# before its first problem.
_WORKER_BYTES = 190 * 10**6


def _warmup_noop(_idx: Any = None) -> None:
    """Force loky fork/import out of timed regions (top-level no-op).

    Must be a module-level function (loky pickles tasks by reference, and lambdas
    and closures are not picklable).
    """
    return None


class QuTiPBackend(Backend):
    """Concrete backend that uses QuTiP. ``Operator`` = ``State`` = ``qutip.Qobj``.

    Notes
    -----
    Methods without their own docstring inherit the docstrings of
    :class:`~quchip.backend.protocol.Backend`. On QuTiP they differ as follows:

    - :meth:`stationary_bytes` estimates the sparse LU factors of the stationary
      generator, which it builds again. The estimate is low, as
      :func:`~quchip.utils.memory.sparse_lu_bytes` says.
    - :meth:`prepare_batch` returns a deferred batch, and :meth:`solve_batch` and
      :meth:`parallel_solve_problems` build the ``QobjEvo`` of each element and
      solve it in loky workers. Each element samples only its slow, carrier-free
      envelope, as :meth:`prepare_hamiltonian` does. ``max_workers=None`` takes
      the CPU count that loky reports, which honors ``LOKY_MAX_CPU_COUNT``, or
      fewer when the available memory cannot hold them. ``1`` solves in this
      process.

    Example
    -------
    >>> from quchip.backend.qutip import QuTiPBackend
    >>> backend = QuTiPBackend()
    >>> from quchip.algebra import ArrayAlgebra
    >>> a = backend.native_operator(ArrayAlgebra().destroy(3))
    >>> float((a.dag() * a).diag()[2].real)  # doctest: +SKIP
    2.0
    """

    # Batches smaller than this run sequentially in-process: the loky pool's
    # fork/import/IPC overhead dominates a handful of fast QuTiP solves.
    _PARALLEL_MIN_BATCH = 8
    # Worker count of the reusable loky pool that this process started, or zero.
    _pool_workers = 0

    # ------------------------------------------------------------------
    # Array / scalar surface — QuTiP natively returns Qobj-flavoured answers
    # ------------------------------------------------------------------

    @property
    def array_module(self) -> Any:
        return np

    @staticmethod
    def _validate_input(value: Any) -> None:
        """Reject traced values when converting to QuTiP's concrete representation."""
        if contains_tracer(value):
            raise ValueError("JAX tracing requires backend='dynamiqs'. This calculation uses 'qutip'.")

    def to_array(self, op: Operator) -> Any:
        if isinstance(op, Qobj):
            return np.asarray(op.full(), dtype=complex)
        if hasattr(op, "to_jax"):
            return np.asarray(op.to_jax(), dtype=complex)
        return np.asarray(op, dtype=complex)

    def from_array(self, data: Any, dims: list[list[int]] | None = None) -> Operator:
        self._validate_input(data)
        if isinstance(data, Qobj):
            return data if dims is None or data.dims == dims else Qobj(data.data, dims=dims)
        if hasattr(data, "to_jax"):
            data = np.asarray(data.to_jax(), dtype=complex)
        return Qobj(data, dims=dims)

    dense_compact_operators = False

    def check_model(self, engine_result: Any) -> None:
        terms = (*engine_result.static_terms, *engine_result.dynamic_terms, *engine_result.collapse_terms)
        self._validate_input([term.operator.values for term in terms])
        self._validate_input([term.coefficient for term in engine_result.static_terms])

    def _collapse_operators(self, engine_result: Any) -> list[Operator]:
        self._validate_input([term.rate for term in engine_result.collapse_terms])
        return super()._collapse_operators(engine_result)

    def from_canonical_operator(self, canonical: Any) -> Operator:
        return self._canonical_to_qobj(canonical)

    def expect(self, op: Operator, state: State) -> complex:
        return qutip.expect(op, state)

    def expect_over_time(self, op: Operator, stacked_states: Any) -> Any:
        if not (isinstance(op, Qobj) and isinstance(op.data, qutip.data.CSR)):
            return super().expect_over_time(op, stacked_states)
        # A CSR operator acts on the stacked states without a dense copy.
        matrix = op.data_as("csr_matrix")
        states = np.asarray(self.to_array(stacked_states), dtype=complex)
        if self._is_ket_stack(states):
            psi = states[..., 0]
            return np.einsum("ti,ti->t", psi.conj(), (matrix @ psi.T).T)
        entries = matrix.tocoo()
        return np.einsum("k,tk->t", entries.data, states[:, entries.col, entries.row])

    def ptrace(self, state: State, keep: int | list[int], dims: list[int]) -> State:
        # QuTiP's Qobj.ptrace needs the correct composite dims. Rebuild when the
        # incoming state carries flat dims (as when assembled outside tensor).
        if isinstance(state, Qobj):
            if state.dims[0] != dims and len(dims) > 1:
                new_dims = [dims, [1] * len(dims)] if state.isket else [dims, dims]
                state = Qobj(state.data, dims=new_dims)
        return state.ptrace(keep)

    def permute_state(self, state: State, dims: Sequence[int], order: Sequence[int]) -> State:
        if not isinstance(state, Qobj):
            return super().permute_state(state, dims, order)
        dims = list(dims)
        if state.dims[0] != dims and len(dims) > 1:
            new_dims = [dims, [1] * len(dims)] if state.isket else [dims, dims]
            state = Qobj(state.data, dims=new_dims)
        return state.permute(list(order))

    def tensor_states(self, *states: State) -> State:
        return qutip.tensor(list(states))

    def state_to_dm(self, state: State) -> State:
        state = self.coerce_state(state)
        return state if not state.isket else qutip.ket2dm(state)

    def is_ket(self, state: State) -> bool:
        return state.isket if isinstance(state, Qobj) else super().is_ket(state)

    # ------------------------------------------------------------------
    # Solver options / heuristics
    # ------------------------------------------------------------------

    def resolve_solver_options(
        self,
        options: dict[str, Any],
        *,
        metadata: dict[str, Any],
        tlist: Any,
    ) -> dict[str, Any]:
        r"""Resolve QuTiP integration options without changing the input mapping.

        ``options`` holds native QuTiP settings, such as ``method``, ``atol``,
        ``rtol``, ``nsteps`` (step ceiling) and ``max_step`` (ns). Unspecified step
        controls use engine hints, and explicit settings take priority. For
        method-specific keys, see
        `QuTiP solver options <https://qutip.readthedocs.io/en/stable/apidoc/solver.html>`_.
        The simulation's ``states`` argument selects the saved-state storage. The
        bounds of ``metadata`` are in ordinary GHz and ``tlist`` is in ns.
        """
        resolved = dict(options)
        if "nsteps" not in resolved:
            default = self._default_nsteps(metadata, tlist)
            if default is not None:
                resolved["nsteps"] = default
        if "max_step" not in resolved:
            max_step_ns = maybe_concrete_scalar(metadata.get("max_step_ns"))
            if max_step_ns is not None and max_step_ns > 0 and np.isfinite(max_step_ns):
                resolved["max_step"] = max_step_ns
        max_step = maybe_concrete_scalar(resolved.get("max_step"))
        span = maybe_concrete_scalar(tlist[-1] - tlist[0])
        if ("nsteps" not in options and max_step is not None and max_step > 0
                and span is not None and np.isfinite(span / max_step)):
            resolved["nsteps"] = max(resolved.get("nsteps", 200_000), 2 * math.ceil(span / max_step))
        return resolved

    def _resolve_automatic_solver_options(
        self,
        options: dict[str, Any],
        *,
        user_options: dict[str, Any],
        engine_result: Any,
        solver_name: str,
        tlist: Any,
    ) -> dict[str, Any]:
        """Select QuTiP's diagonal propagator for small constant generators."""
        _ = tlist
        resolved = dict(options)

        explicit_method = user_options.get("method")
        if explicit_method == "diag":
            incompatible = _ADAPTIVE_OPTIONS & user_options.keys()
            if incompatible:
                raise ValueError(f"QuTiP method='diag' does not support options {sorted(incompatible)}.")
            for key in _ADAPTIVE_OPTIONS:
                resolved.pop(key, None)
            return resolved

        # Cascade-generated terms can leave a degenerate Liouvillian non-diagonalizable,
        # so this reads slh.H (the resolved model), not the drive-augmented static terms.
        if (
            explicit_method is not None
            or bool(_ADAPTIVE_OPTIONS & user_options.keys())
            or options.get("matrix_form")
            or engine_result.dynamic_terms
            or engine_result.slh.has_network_hamiltonian
        ):
            return resolved

        dimension = math.prod(engine_result.dims)
        generator_dim = dimension if solver_name == "sesolve" else dimension**2
        limit = _MAX_STATIC_HILBERT_DIM if solver_name == "sesolve" else _MAX_STATIC_LIOUVILLIAN_DIM
        if generator_dim > limit:
            return resolved

        if solver_name == "mesolve" and engine_result.collapse_terms:
            resolved["method"] = _PendingMethod.DIAG
            return resolved

        for key in _ADAPTIVE_OPTIONS:
            resolved.pop(key, None)

        resolved["method"] = "diag"
        return resolved

    _default_nsteps = staticmethod(default_solver_steps)

    def coerce_state(self, state: State, dims: tuple[int, ...] | None = None) -> State:
        if isinstance(state, Qobj):
            return state
        arr = np.asarray(state)
        if arr.ndim == 1:
            arr = arr[:, None]
        subsystem = [int(d) for d in dims] if dims else [arr.shape[0]]
        qdims = [subsystem, subsystem] if arr.shape[1] == arr.shape[0] else [subsystem, [1] * len(subsystem)]
        return Qobj(arr, dims=qdims)

    # ------------------------------------------------------------------
    # Single-problem solver dispatch
    # ------------------------------------------------------------------

    def solve_problem(self, problem: Any) -> SolverResult:
        if not problem.stochastic:
            return super().solve_problem(problem)
        if problem.solver not in ("mcsolve", "ssesolve", "smesolve"):
            raise ValueError(f"QuTiP does not provide {problem.solver!r}.")
        options = dict(problem.options)
        if problem.states is not None:
            if {"store_states", "store_final_state"} & options.keys():
                raise ValueError("Conflicting states and native storage options.")
            options.update(store_states=problem.states == "all", store_final_state=problem.states == "final")
        rhs = self._prepare_problem_hamiltonian(problem).rhs
        from copy import deepcopy

        kwargs = dict(e_ops=problem.e_ops, options=options, **problem.run_args)
        if "seeds" in kwargs:
            kwargs["seeds"] = deepcopy(kwargs["seeds"])
        if problem.solver == "mcsolve":
            operators = self._collapse_operators(problem.engine_result)
            if not operators:
                raise ValueError(
                    "mcsolve requires a defined jump channel; use a deterministic solver for closed evolution."
                )
            kwargs["c_ops"] = [_trajectory_jump(op) for op in operators]
        else:
            from quchip.dynamics.monitoring import monitored_operators

            loss, monitored, etas = monitored_operators(problem)
            kwargs["sc_ops"] = [np.sqrt(eta) * op for eta, op in zip(etas, monitored)]
            if problem.solver == "smesolve":
                kwargs["c_ops"] = loss + [np.sqrt(1 - eta) * op for eta, op in zip(etas, monitored)]
                _require_superoperator_memory(
                    rhs, [*kwargs["c_ops"], *kwargs["sc_ops"]], task="QuTiP smesolve's D²×D² Liouvillian",
                    remedy="Reduce the device cutoffs.",
                )
            measured = len(kwargs["sc_ops"])
            rhs, factors = _diffusive_factors(rhs, kwargs["sc_ops"] + kwargs.get("c_ops", []))
            kwargs["sc_ops"] = factors[:measured]
            if "c_ops" in kwargs:
                kwargs["c_ops"] = factors[measured:]
        state = self.coerce_state(problem.initial_state, dims=problem.engine_result.dims)
        if problem.solver == "mcsolve" and options.get("method") == "diag":
            try:
                runner = _CheckedMCSolver(rhs, kwargs.pop("c_ops"), options=kwargs.pop("options"))
            except np.linalg.LinAlgError as error:
                raise ValueError("QuTiP method='diag' requires a well-conditioned no-jump eigenbasis.") from error
            kwargs.setdefault("ntraj", 500)
            native = runner.run(state, problem.tlist, **kwargs)
        else:
            native = getattr(qutip, problem.solver)(_for_compressing_solver(rhs), state, problem.tlist, **kwargs)
        return SolverResult(times=problem.tlist, solver=problem.solver, native=native)

    def solve_propagator(self, problem: Any, columns: Any = None) -> Any:
        if problem.stochastic:
            raise ValueError("Propagators use the deterministic solvers, not trajectory solvers.")
        prepared = self._prepare_problem_hamiltonian(problem)
        tlist, collapse_ops, _solver, options, _e_ops = self._resolve_solve_config(problem, prepared)
        rhs = self._coerce_solver_rhs(prepared.rhs)
        options = {**self._runner_options(options), "store_states": False, "store_final_state": True}
        if collapse_ops:
            _require_superoperator_memory(
                rhs, collapse_ops, task="QuTiP's D²×D² propagator generator",
                remedy="Reduce the device cutoffs, or set an excitation cutoff.",
            )
            size = rhs.shape[0]**2
            require_memory(
                dense_bytes(size, size if columns is None else np.shape(columns)[1]),
                task="The open-system propagator output", remedy="Select fewer input columns.",
            )
            lifted = _lindblad_generator(rhs, collapse_ops, tlist)
            if lifted is None:
                generator = qutip.liouvillian(_for_compressing_solver(rhs), collapse_ops)
                solver = MESolver(generator, options=options)
            else:
                dynamic, generator = lifted
                solver = (_constant_solver(generator, options) if dynamic is None else
                          MESolver(dynamic, [generator], options=options))
            if columns is None:
                return solver.run(qutip.qeye_like(generator), tlist).final_state.full()
            # Each column-stacked density matrix evolves on its own, so the solve holds d² numbers for each column
            # instead of the d² × d² superoperator.
            space = rhs.dims[0]
            size = int(np.prod(space))
            block = np.asarray(columns, dtype=complex)
            finals = [solver.run(Qobj(column.reshape(size, size, order="F"), dims=[space, space]), tlist).final_state
                      for column in block.T]
            return np.stack([final.full().reshape(-1, order="F") for final in finals], axis=1)
        space = rhs.dims[0]
        if columns is None:
            start = qutip.qeye(space)
        else:
            block = np.asarray(columns, dtype=complex)
            start = Qobj(block, dims=[space, [block.shape[1]]])
        return SESolver(rhs, options=options).run(start, tlist).final_state.full()

    def trajectory_view(
        self, native: Any, problem: Any, *, index: int | None, states: bool, deterministic: bool,
    ) -> tuple[Any, Any, Any]:
        if index is None:
            values = native.average_expect
            history = native.average_states if states else None
            final = native.average_final_state if states else None
        else:
            runs = native.deterministic_trajectories if deterministic else native.trajectories
            if not runs:
                raise RuntimeError("Individual runs require native keep_runs_results=True.")
            run = runs[index]
            values, history, final = run.expect, run.states if states else None, run.final_state if states else None
        return values, history or None, final

    def trajectory_records(self, native: Any, problem: Any) -> tuple[Any, str]:
        sampling = problem.options.get("store_measurement", "")
        if problem.solver not in ("ssesolve", "smesolve") or not sampling:
            raise ValueError("Records need ssesolve or smesolve with the native option store_measurement "
                             "'start', 'middle' or 'end'.")
        return np.asarray(native.measurement, dtype=float), "end" if sampling is True else sampling

    def trajectory_clicks(self, native: Any, problem: Any) -> tuple[list[Any], Any, Any, Any]:
        if problem.solver != "mcsolve":
            raise ValueError("Clicks need a jump solver: mcsolve.")
        events = [(np.asarray(times, dtype=float), np.asarray(which, dtype=int))
                  for times, which in zip(native.col_times, native.col_which)]
        weights = np.asarray(native.runs_weights, dtype=float)
        return events, weights, float(sum(native.deterministic_weights)), np.zeros(len(events), dtype=bool)

    def trajectory_run_expect(self, native: Any, problem: Any) -> list[Any]:
        if problem.e_ops and not native.runs_expect:
            raise RuntimeError("Per-run values require native keep_runs_results=True.")
        return list(native.runs_expect)

    def sesolve(
        self,
        H: Any,
        psi0: State,
        tlist: Any,
        e_ops: list[Operator] | None = None,
        options: dict[str, Any] | None = None,
    ) -> SolverResult:
        return self._initial_value_solver("sesolve", H, tlist, None, options)(psi0, e_ops)

    def mesolve(
        self,
        H: Any,
        rho0: State,
        tlist: Any,
        c_ops: list[Operator] | None = None,
        e_ops: list[Operator] | None = None,
        options: dict[str, Any] | None = None,
    ) -> SolverResult:
        return self._initial_value_solver("mesolve", H, tlist, c_ops, options)(rho0, e_ops)

    def _initial_value_solver(
        self, solver: str, H: Any, tlist: Any, c_ops: list[Operator] | None, options: dict[str, Any] | None,
    ) -> Callable[[State, list[Operator] | None], SolverResult]:
        """Build a generator once, and return a function that solves it from an initial state with ``e_ops``."""
        rhs = self._coerce_solver_rhs(H)
        options = self._runner_options(options)
        if solver == "mesolve" and not options.get("matrix_form") and not _superoperator_fits(rhs, c_ops or []):
            dimension = int(_operator_parts(rhs)[0].shape[0])
            warnings.warn(
                f"QuTiP mesolve's D²×D² Liouvillian at Hilbert dimension D = {dimension} does not fit in memory, "
                "so mesolve uses QuTiP's matrix_form, which evaluates the master equation on the D×D density matrix. "
                "Pass options={'matrix_form': True} to choose it without this warning.",
                AutoChoiceWarning,
                stacklevel=user_stacklevel(),
            )
            options["matrix_form"] = True
            if options.get("method") is _PendingMethod.DIAG:
                options.pop("method")
        lifted = (None if solver == "sesolve" or options.get("matrix_form")
                  else _lindblad_generator(rhs, c_ops or [], tlist))
        if solver == "mesolve" and lifted is None:
            if options.get("matrix_form") and c_ops:
                rhs = _matrix_operator(rhs)
                c_ops = [_matrix_operator(_trajectory_jump(op)) for op in c_ops]
            else:
                rhs = _for_compressing_solver(rhs)

        def solve(state: State, e_ops: list[Operator] | None) -> SolverResult:
            if solver == "sesolve":
                runner = SESolver(rhs, options=options)
            elif lifted is None:
                runner = MESolver(rhs, c_ops, options=options)
            elif lifted[0] is None:
                runner = (_constant_solver(lifted[1], options) if c_ops else MESolver(lifted[1], options=options))
            else:
                # A superoperator collapse term joins the generator as its constant part. MESolver
                # adds it to a superoperator generator in place, so each runner takes a copy.
                generator, constant = lifted[0].copy(), lifted[1]
                packed = _packs_hermitian_state(state, options) and all(
                    _coefficient_term(part) for part in generator.to_list()
                )
                runner = (_HermitianMESolver(generator, constant, options=options) if packed
                          else MESolver(generator, [constant], options=options))
            result = runner.run(state, tlist, e_ops=e_ops)
            stats = self._solver_stats(runner)
            if lifted is not None:
                stats["num_collapse"] = len(c_ops or [])
            return self._wrap_result(result, solver=solver, extra_stats=stats)

        return solve

    def _stationary_liouvillian(self, engine_result: Any) -> Qobj:
        """Convert one static engine description to QuTiP's native stationary system."""
        if engine_result.dynamic_terms:
            raise ValueError("Stationary analysis requires a static resolved Hamiltonian.")
        hamiltonian = self.prepare_hamiltonian(engine_result).rhs
        collapse_ops = self._collapse_operators(engine_result)
        _require_superoperator_memory(
            hamiltonian, collapse_ops, task="The D²×D² stationary Liouvillian",
            remedy="Reduce the device cutoffs.",
        )
        return _static_liouvillian(hamiltonian, collapse_ops)

    @staticmethod
    def _scipy_liouvillian(liouvillian: Qobj) -> Any:
        """Expose a QuTiP Liouvillian as SciPy CSR without densifying it."""
        if hasattr(liouvillian.data, "as_scipy"):
            return liouvillian.data.as_scipy().tocsr()
        return sparse.csr_matrix(liouvillian.data.to_array())

    def steadystate(
        self, problem: Any, *, prepared: PreparedStationary | None = None, guess: State | None = None,
    ) -> SteadyStateSolverResult:
        r"""Solve a static Lindblad generator with :func:`qutip.steadystate`.

        A matching ``prepared`` generator is reused, and ``None`` builds it.
        If this generator annihilates ``guess`` to round-off, the method
        returns it without solving and the stats record ``guess_reused``.

        Notes
        -----
        ``problem.options`` accepts native QuTiP stationary-solver keywords, e.g.
        ``method`` (default ``"direct"``) and ``solver`` (default None). quchip
        consumes ``rank_tolerance`` (singular-value cutoff, default automatic) and
        ``diagnostic_max_dimension`` (default 16). Above that Hilbert dimension, the
        nullity is not computed, and ``None`` means unchecked, not a unique state.
        """
        liouvillian = self.prepare_stationary(problem.engine_result, prepared=prepared).liouvillian
        options, rank_tolerance, diagnostic_max_dimension = self._stationary_options(problem)
        method = options.pop("method", "direct")
        solver = options.pop("solver", None)
        sparse_liouvillian = self._scipy_liouvillian(liouvillian)
        reused = guess is not None and _annihilates(sparse_liouvillian, guess)
        if guess is not None and reused:
            state = guess
        else:
            direct = method == "direct" and solver is None and not options
            state = _direct_steady_state(sparse_liouvillian, problem.engine_result.dims) if direct else None
            if state is None:
                state = qutip.steadystate(liouvillian, method=method, solver=solver, **options)

        state_vector = state.full().reshape(-1, order="F")
        residual = float(np.linalg.norm(sparse_liouvillian @ state_vector))
        dimension = state.shape[0]
        nullity = None
        if dimension <= diagnostic_max_dimension:
            dense_liouvillian = np.asarray(sparse_liouvillian.toarray(), dtype=complex)
            nullity = int(self._stationary_nullity(dense_liouvillian, rank_tolerance, np))
        return self._stationary_result(
            problem, state, residual=residual, nullity=nullity, diagnostic_max_dimension=diagnostic_max_dimension,
            stats={"method": method, "solver": solver, "guess_reused": reused},
            condition_number=(
                DeferredValue(partial(self._stationary_condition_number, problem.engine_result))
                if dimension <= diagnostic_max_dimension else None
            ),
        )

    def stationary_bytes(self, engine_result: Any) -> int:
        return sparse_lu_bytes(self._scipy_liouvillian(self._stationary_liouvillian(engine_result)))

    def _stationary_condition_number(self, engine_result: Any) -> float:
        liouvillian = self._scipy_liouvillian(self._stationary_liouvillian(engine_result)).toarray()
        return float(stationary_condition_number(liouvillian, math.prod(engine_result.dims), xp=np))

    def stationary_resolvent(
        self,
        engine_result: Any,
        sources: tuple[tuple[str, Any], ...],
        observables: tuple[tuple[str, Any], ...],
        frequencies: Any,
        *,
        prepared: PreparedStationary | None = None,
    ) -> dict[tuple[str, str], Any]:
        liouvillian = self.prepare_stationary(engine_result, prepared=prepared).liouvillian
        matrix = self._scipy_liouvillian(liouvillian)
        native_sources = [(label, self.from_canonical_operator(operator)) for label, operator in sources]
        dims = native_sources[0][1].dims
        dimension = math.prod(engine_result.dims)
        targets = np.stack([operator.full().reshape(-1, order="F") for _, operator in native_sources], axis=1)
        targets[-1, :] = 0.0
        size = matrix.shape[0]
        keep = sparse.diags([1.0] * (size - 1) + [0.0], format="csr", dtype=complex)
        trace_row = sparse.csr_matrix(
            (np.ones(dimension, dtype=complex), (np.full(dimension, size - 1), np.arange(0, size, dimension + 1))),
            shape=(size, size),
        )
        base = keep @ matrix + trace_row
        # The frequency shift adds only diagonal entries, which every envelope holds.
        _require_lu_memory(base)

        def solve(frequency: Any) -> Any:
            constrained = (base + 1j * (2.0 * np.pi) * frequency * keep).tocsc()
            solutions = sparse.linalg.splu(constrained).solve(targets)
            return (Qobj(solutions[:, column].reshape((dimension, dimension), order="F"), dims=dims)
                    for column in range(len(native_sources)))

        return self._stationary_traces(
            np.atleast_1d(np.asarray(frequencies, dtype=float)), solve, [label for label, _ in sources],
            self._native_observables(observables), _trace_product, np.asarray,
        )

    def stationary_propagate(
        self,
        engine_result: Any,
        initial: Any,
        observables: tuple[tuple[str, Any], ...],
        times: Any,
        *,
        prepared: PreparedStationary | None = None,
    ) -> dict[str, Any]:
        liouvillian = self.prepare_stationary(engine_result, prepared=prepared).liouvillian
        matrix = self._scipy_liouvillian(liouvillian)
        initial_operator = self.from_canonical_operator(initial)
        initial_vector = initial_operator.full().reshape(-1, order="F")
        dimension = initial_operator.shape[0]

        def evolve(time: Any) -> Any:
            evolved = sparse.linalg.expm_multiply(matrix * time, initial_vector)
            return (Qobj(evolved.reshape((dimension, dimension), order="F"), dims=initial_operator.dims),)

        traces = self._stationary_traces(np.atleast_1d(np.asarray(times, dtype=float)), evolve, (None,),
                                         self._native_observables(observables), _trace_product, np.asarray)
        return {label: value for (_, label), value in traces.items()}

    def _native_observables(self, observables: tuple[tuple[str, Any], ...]) -> tuple[tuple[str, Qobj], ...]:
        return tuple((label, self.from_canonical_operator(operator)) for label, operator in observables)

    @staticmethod
    def _runner_options(options: dict[str, Any] | None) -> dict[str, Any]:
        """Trust the already-merged options, and fill defaults only when ``None``.

        The single option-merge boundary (:meth:`resolve_solver_options`,
        reached via :meth:`_merge_options`) has already applied
        ``_DEFAULT_SOLVE_OPTIONS``, so a supplied dict is forwarded as a defensive copy.
        Re-merging here would duplicate that work. A bare ``None`` (a direct
        solver call without the merge boundary) still gets the store-state
        defaults.
        """
        if options is None:
            return dict(_DEFAULT_SOLVE_OPTIONS)
        return dict(options)

    # ------------------------------------------------------------------
    # Batched solver dispatch (parallel via loky)
    # ------------------------------------------------------------------

    def parallel_solve_problems(
        self,
        problems: list[Any],
        *,
        progress: bool = True,
        max_workers: int | None = None,
    ) -> list[SolverResult] | None:
        if len(problems) < self._PARALLEL_MIN_BATCH:
            return None
        return self._parallel_map(
            task=self.solve_problem,
            items=problems,
            max_workers=max_workers,
            point_bytes=max(self._point_bytes(problem) for problem in problems),
            progress=progress,
            desc="Sweep (independent)",
        )

    # ------------------------------------------------------------------
    # Typed batched-IR surface
    # ------------------------------------------------------------------

    def _prepare_problem_hamiltonian(self, problem: Any) -> PreparedHamiltonian:
        """Convert one problem to native operators, sampling windowed envelopes at the rate its ``rtol`` needs."""
        return self.prepare_hamiltonian(problem.engine_result, problem.tlist, rtol=problem.options.get("rtol"))

    def prepare_hamiltonian(
        self,
        description: Any,
        tlist: Any | None = None,
        *,
        rtol: float | None = None,
    ) -> PreparedHamiltonian:
        r"""Convert a :class:`EngineResult` into a ``Qobj`` or ``QobjEvo``.

        Each dynamic coefficient is band-normalized. Every carrier stays
        analytic, and only its slow, carrier-free envelope is sampled on
        *tlist*, locally densified around each window edge. This avoids the
        cubic-spline error of a pre-sampled full ``envelope·carrier`` product,
        even for resonant carriers in the lab frame. ``tlist`` is in ns. ``rtol``
        is the solver relative tolerance that sets the sample rate of windowed
        envelopes, and ``None`` takes QuTiP's default, ``1e-6``.
        """
        # The envelope sampling and edge densification are implemented in
        # `_assemble_qobjevo` / `_augmented_sample_grid`.
        static_rhs = self._sum_terms(description.static_terms, self._canonical_to_qobj, _add_operators)
        metadata = dict(description.metadata)

        if not description.dynamic_terms:
            if static_rhs is None:
                raise ValueError("EngineResult must contain at least one static or dynamic term.")
            return PreparedHamiltonian(rhs=static_rhs, metadata=metadata)

        sample_tlist = self._resolve_envelope_sample_tlist(tlist)
        rtol = _QUTIP_DEFAULT_RTOL if rtol is None else float(rtol)
        pairs = [(self._canonical_to_qobj(operator), signal)
                 for operator, signal in self._scalar_dynamic_terms(description)]
        oversized: list[bool] = []
        rhs = _assemble_qobjevo(static_rhs, pairs, sample_tlist, rtol, oversized)
        if oversized:
            _warn_callable_windows()
        return PreparedHamiltonian(rhs=rhs, metadata=metadata)

    def prepare_batch(self, batch: Any) -> DeferredBatch:
        # Each unique `CanonicalOperator` is converted once and shared across
        # elements. The envelope sampling is implemented in `_assemble_qobjevo`.
        # The final `QobjEvo` assembly occurs in `solve_batch`, so loky workers
        # can build and solve each point of larger concrete sweeps.
        cached_qobj = self._make_op_cache()
        engine_results = tuple(problem.engine_result for problem in batch.problems)
        static_cache: dict[tuple[int, ...], Qobj | None] = {}
        static_rhs: list[Qobj | None] = []
        for result in engine_results:
            key = result._static_term_ids
            if key not in static_cache:
                static_cache[key] = self._sum_terms(result.static_terms, cached_qobj, _add_operators)
            static_rhs.append(static_cache[key])
        dynamic_qobjs = tuple(
            tuple(cached_qobj(term.operator) for term in result.dynamic_terms)
            for result in engine_results
        )
        sample_tlist: Any = None
        if any(dynamic_qobjs):
            sample_tlist = self._resolve_envelope_sample_tlist(batch.tlist)

        shared = _QuTiPBatchShared(
            static_rhs=tuple(static_rhs),
            dynamic_qobjs=dynamic_qobjs,
            sample_tlist=sample_tlist,
            dynamic_signals=tuple(
                tuple(term.time_dependence for term in result.dynamic_terms)
                for result in engine_results
            ),
        )
        return DeferredBatch(
            shared=shared,
            batch_size=batch.batch_size,
            metadata=dict(engine_results[0].metadata),
            tlist=batch.tlist,
        )

    def solve_batch(
        self, batch: Any, *, progress: bool = True, max_workers: int | None = None,
    ) -> list[SolverResult]:
        if any(problem.stochastic for problem in batch.problems):
            return self._parallel_map(task=self.solve_problem, items=list(batch.problems),
                                      max_workers=1, progress=progress, desc="quchip trajectories")
        if batch.batch_size == 0:
            return []

        prepared = self.prepare_batch(batch)
        tlist_arr = self.array_module.asarray(batch.tlist, dtype=float)

        shared = prepared.shared
        assert isinstance(shared, _QuTiPBatchShared)
        sample_tlist = shared.sample_tlist

        # Points that share operators, signals, collapse terms and options share one generator.
        groups: dict[tuple, _QuTiPBatchDynamics] = {}
        # One point: its generator inputs, initial state and e_ops.
        tasks: list[tuple[_QuTiPBatchDynamics, Any, list[Qobj] | None]] = []
        for index, problem in enumerate(batch.problems):
            engine_result = problem.engine_result
            solver_name = problem.solver_name(self)
            opts = dict(self._resolve_problem_options(problem, metadata=engine_result.metadata, tlist=tlist_arr,
                                                      solver_name=solver_name))
            key = (id(shared.static_rhs[index]), tuple(map(id, shared.dynamic_qobjs[index])),
                   tuple(map(id, shared.dynamic_signals[index])), tuple(map(id, engine_result.collapse_terms)),
                   solver_name, repr(opts))
            if key not in groups:
                groups[key] = _QuTiPBatchDynamics(
                    shared.static_rhs[index], shared.dynamic_qobjs[index], shared.dynamic_signals[index],
                    tuple(self._collapse_operators(engine_result)), solver_name, opts)
            initial_state = self.coerce_state(problem.initial_state, dims=engine_result.dims)
            tasks.append((groups[key], initial_state, list(problem.e_ops) if isinstance(problem.e_ops, list) else None))

        # Workers do not report warnings, so the main process names the windows that use callables.
        # The points of one batch share their options.
        if _oversized_windows([signal.signal for group in groups.values() for signal in group.dynamic_signals],
                              sample_tlist, _task_rtol(tasks[0][0])):
            _warn_callable_windows()

        # A sequential batch builds each group's generator once, and a worker builds it for each of its points.
        built: list[Any] = [None, None]

        def build_and_solve(task: tuple[_QuTiPBatchDynamics, Any, list[Qobj] | None]) -> SolverResult:
            group, initial_state, e_ops = task
            if built[0] is not group:
                signals = (signal.signal for signal in group.dynamic_signals)
                rhs = _assemble_qobjevo(group.static_rhs, zip(group.dynamic_qobjs, signals), sample_tlist,
                                        _task_rtol(group))
                built[:] = group, self._initial_value_solver(group.solver_name, rhs, tlist_arr,
                                                             list(group.c_ops) or None, group.options)
            return built[1](initial_state, None if e_ops is None else list(e_ops))

        reference = tasks[0][0]
        operators = ([op for op in (reference.static_rhs, *reference.dynamic_qobjs) if op is not None],
                     reference.c_ops)
        return self._parallel_map(
            task=build_and_solve,
            items=tasks,
            max_workers=max_workers,
            point_bytes=self._point_bytes(batch.problems[0], operators),
            progress=progress,
            desc=f"Sweep ({reference.solver_name})",
        )

    # ------------------------------------------------------------------
    # Internal: per-element RHS construction
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_envelope_sample_tlist(tlist: Any) -> Any:
        """Return the base sample grid for interpolating carrier-free slow envelopes, or ``None`` otherwise.

        Carriers are kept analytic (see :func:`_assemble_qobjevo`), so no
        dense per-carrier oversampling is needed: only the slow envelope
        is interpolated. This grid's *density* governs fidelity for a
        non-windowed envelope only: a too-coarse output tlist is
        replaced by a uniform grid of ``_MIN_ENVELOPE_SAMPLES`` points
        over the same span, and a user grid at least that dense is used
        as-is. For a windowed envelope this method's output feeds only
        :func:`_augmented_sample_grid`'s canonical skeleton, which reads
        just this grid's *endpoints*. Window fidelity there comes
        entirely from the window's own local subgrid, independent of
        whatever density this method happened to return, so the output
        tlist never determines a windowed pulse's interpolation fidelity.
        Returns ``None`` (callable coefficients) when the grid is too
        short, degenerate, or its endpoints are JAX tracers, mirroring the
        dynamiqs path.
        """
        if tlist is None or len(tlist) < 2:
            return None
        t0 = maybe_concrete_scalar(tlist[0])
        t1 = maybe_concrete_scalar(tlist[-1])
        if t0 is None or t1 is None or t1 <= t0:
            return None
        if len(tlist) >= _MIN_ENVELOPE_SAMPLES:
            return tlist
        return np.linspace(float(t0), float(t1), _MIN_ENVELOPE_SAMPLES)

    # ------------------------------------------------------------------
    # Internal: loky parallel-map helper
    # ------------------------------------------------------------------

    def warmup(self, n_jobs: int = -1) -> None:
        """Start the reusable solver pool.

        ``n_jobs=-1`` takes the CPU count that loky reports.
        """
        try:
            workers = self._worker_count(None if n_jobs in (-1, None) else n_jobs, 0)
            executor = self._get_executor(workers)
        except ImportError as exc:
            warnings.warn(f"warmup() did nothing: loky is unavailable ({exc}).", QuchipWarning,
                          stacklevel=user_stacklevel())
            return
        list(executor.map(_warmup_noop, range(workers)))

    def _point_bytes(self, problem: Any, operators: tuple[Any, Sequence[Any]] | None = None) -> int:
        """Estimate the memory that one batch point needs in a worker, besides the worker's imports.

        The estimate counts the saved states and, for a master equation whose
        native Hamiltonian parts and collapse operators are given, the peak of
        its Liouvillian assembly.
        """
        dimension = math.prod(problem.engine_result.dims)
        solver = problem.solver_name(self)
        state = dense_bytes(dimension) if solver == "sesolve" else dense_bytes(dimension, dimension)
        saved = {"final": 1, "none": 0}.get(problem.states, len(problem.tlist))
        if solver == "mesolve" and operators is not None:
            return saved * state + _superoperator_peak_bytes(*operators)
        return saved * state

    @staticmethod
    def _worker_count(max_workers: int | None, point_bytes: int) -> int:
        """Return the pool size for a batch whose points each need ``point_bytes`` in a worker.

        An explicit count that cannot fit in the available memory raises
        :class:`MemoryError`. The default, the CPU count that loky reports,
        drops to the largest count that fits. Each result records the count
        in ``stats["workers"]``.
        """
        from loky import cpu_count

        def required(count: int) -> int:
            # Workers of the running pool have their imports already.
            started = max(0, count - QuTiPBackend._pool_workers)
            return count * point_bytes + started * _WORKER_BYTES

        if max_workers is not None:
            if max_workers > 1:
                require_memory(required(max_workers), task=f"A batch on {max_workers} worker processes",
                               remedy="Pass a smaller max_workers.")
            return max_workers
        workers = cpu_count()
        if fits_memory(required(workers)):
            return workers
        return next((count for count in range(workers - 1, 0, -1) if fits_memory(required(count))), 1)

    @staticmethod
    def _get_executor(workers: int) -> Any:
        """Return the process-wide reusable loky executor with ``workers`` processes.

        ``reuse=True`` hands back the same live pool across sweeps, resized when
        the count changes. The long idle timeout avoids loky's ~10 s-default
        respawn, which otherwise stalls the following sweep by ~3 s.
        """
        from loky import get_reusable_executor

        executor = get_reusable_executor(max_workers=workers, reuse=True, timeout=_POOL_IDLE_TIMEOUT_S)
        QuTiPBackend._pool_workers = workers
        return executor

    @staticmethod
    def _shutdown_executor() -> None:
        """Shut down the pool (best-effort) so a poisoned reused pool self-heals next sweep."""
        QuTiPBackend._pool_workers = 0
        try:
            from loky import get_reusable_executor

            get_reusable_executor(reuse=True).shutdown(wait=False)
        except Exception:
            pass

    def _parallel_map(
        self,
        *,
        task: Callable[[Any], SolverResult],
        items: list[Any],
        max_workers: int | None,
        point_bytes: int = 0,
        progress: bool,
        desc: str,
    ) -> list[SolverResult]:
        """Run *task* over *items*, picking the cheapest dispatch path.

        Small batches (``< _PARALLEL_MIN_BATCH``) and ``max_workers=1`` run
        sequentially in-process: the loky pool's fork/import/IPC overhead
        dominates a handful of fast QuTiP solves. Larger batches dispatch
        through the process-wide reusable loky executor, sized by
        :meth:`_worker_count`. A pool that loses a worker process falls back
        to sequential execution. Failures raised by an individual solve retain
        their point index and propagate without retrying the numerical work.
        Each result records its worker count in ``stats["workers"]``.
        """
        from tqdm import tqdm

        def indexed_task(entry: tuple[int, Any]) -> SolverResult:
            index, item = entry
            try:
                return task(item)
            except Exception as exc:
                raise BatchSolveError(index, f"{type(exc).__name__}: {exc}") from exc

        def sequential() -> list[SolverResult]:
            iterator = tqdm(enumerate(items), total=len(items), desc=desc) if progress else enumerate(items)
            return recorded([indexed_task(entry) for entry in iterator], 1)

        def recorded(results: list[SolverResult], workers: int) -> list[SolverResult]:
            for result in results:
                result.stats["workers"] = workers
            return results

        if max_workers == 1 or len(items) < self._PARALLEL_MIN_BATCH:
            return sequential()

        try:
            workers = self._worker_count(max_workers, point_bytes)
            if workers == 1:
                return sequential()
            executor = self._get_executor(workers)
        except ImportError as exc:
            warnings.warn(f"Batch runs in one process: loky is unavailable ({exc}). Install loky to run it in "
                          "parallel.", AutoChoiceWarning, stacklevel=user_stacklevel())
            return sequential()

        try:
            mapped = executor.map(indexed_task, enumerate(items))
            return recorded(list(tqdm(mapped, total=len(items), desc=desc) if progress else mapped), workers)
        except BrokenExecutor as exc:
            self._shutdown_executor()
            warnings.warn(f"Batch reran in one process after a worker process stopped ({exc}). Pass "
                          "max_workers=1 to skip the pool.", AutoChoiceWarning, stacklevel=user_stacklevel())
            return sequential()

    # ------------------------------------------------------------------
    # Internal: Qobj <-> CanonicalOperator conversion
    # ------------------------------------------------------------------

    @staticmethod
    def _coerce_solver_rhs(H: Any) -> Any:
        """Ensure *H* is a ``Qobj`` or ``QobjEvo`` accepted by QuTiP solvers."""
        if isinstance(H, (Qobj, qutip.QobjEvo)):
            return H
        return qutip.QobjEvo(H, compress=False)

    @staticmethod
    def _canonical_to_qobj(canonical: Any) -> Qobj:
        """Reconstruct a ``Qobj`` from a ``CanonicalOperator`` (dense or sparse).

        A dense matrix that is mostly exact zeros, such as a band of a captured
        reduced-model matrix, is stored as CSR so the superoperators QuTiP builds
        from it stay sparse.
        """
        dims = [list(canonical.dims), list(canonical.dims)]
        if canonical.layout == "dense":
            values = np.asarray(canonical.values, dtype=complex)
            if np.count_nonzero(values) > _CSR_MAX_FILL * values.size:
                return Qobj(values, dims=dims, dtype="Dense")
            return Qobj(sparse.csr_matrix(values), dims=dims, dtype="CSR")
        return Qobj(QuTiPBackend._canonical_to_csr_matrix(canonical), dims=dims, dtype="CSR")

    @staticmethod
    def _canonical_to_csr_matrix(canonical: Any) -> sparse.csr_matrix:
        """Convert any canonical layout (``csr``/``dia``/dense fallback) to SciPy CSR."""
        if canonical.layout == "csr":
            matrix = sparse.csr_matrix(
                (
                    np.asarray(canonical.values, dtype=complex),
                    np.asarray(canonical.indices, dtype=int),
                    np.asarray(canonical.indptr, dtype=int),
                ),
                shape=canonical.shape,
            )
            if not matrix.has_canonical_format:
                # QuTiP expects one value per position. The original term owns its buffers.
                matrix = matrix.copy()
                matrix.sum_duplicates()
            return matrix
        if canonical.layout == "dia":
            dia = sparse.dia_matrix(
                (
                    np.asarray(canonical._entry_values(), dtype=complex),
                    np.asarray(canonical.offsets, dtype=int),
                ),
                shape=canonical.shape,
            )
            return dia.tocsr()
        return sparse.csr_matrix(np.asarray(canonical.values, dtype=complex))

    # ------------------------------------------------------------------
    # Internal: SolverResult packaging
    # ------------------------------------------------------------------

    @staticmethod
    def _wrap_result(
        qutip_result: Any,
        solver: str,
        *,
        extra_stats: dict[str, Any] | None = None,
    ) -> SolverResult:
        """Convert a ``qutip.Result`` to the backend-agnostic :class:`SolverResult`."""
        states = list(qutip_result.states) if qutip_result.states else None
        expect = [list(e) for e in qutip_result.expect] if qutip_result.expect else None
        stats = dict(qutip_result.stats) if getattr(qutip_result, "stats", None) else {}
        if extra_stats:
            stats.update({key: value for key, value in extra_stats.items() if value is not None})

        final_state = states[-1] if states else getattr(qutip_result, "final_state", None)

        return SolverResult(
            times=qutip_result.times,
            states=states,
            expect=expect,
            final_state=final_state,
            stats=stats,
            solver=solver,
        )

    @staticmethod
    def _solver_stats(solver_runner: Any) -> dict[str, Any]:
        """Capture effective solver options and the step count when exposed."""
        stats: dict[str, Any] = {"options": dict(solver_runner.options)}
        nsteps = QuTiPBackend._extract_nsteps(solver_runner)
        if nsteps is not None:
            stats["nsteps"] = nsteps
        return stats

    @staticmethod
    def _extract_nsteps(solver_runner: Any) -> int | None:
        """Return the ODEPACK/LSODA step count via QuTiP/scipy internals, or ``None`` if unavailable.

        Reaches into undocumented QuTiP/scipy internals and can break on
        upgrades. It is purely diagnostic, and no physics depends on it.
        """
        integrator = getattr(solver_runner, "_integrator", None)
        ode_solver = getattr(integrator, "_ode_solver", None)
        inner = getattr(ode_solver, "_integrator", None)
        if inner is None:
            return None

        iwork = getattr(inner, "iwork", None)
        if iwork is not None and len(iwork) > 10:
            # ODEPACK stores NST (successful internal steps) in IWORK(11).
            nsteps = int(iwork[10])
            if nsteps > 0:
                return nsteps

        nst = getattr(inner, "nst", None)
        if nst is not None:
            nsteps = int(nst)
            if nsteps > 0:
                return nsteps

        return None
