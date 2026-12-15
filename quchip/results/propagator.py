"""Propagators of scheduled sequences.

A :class:`Propagator` holds ``U(t1, t0)`` on a problem's solver coordinates,
the product of each device's local solver basis or the retained labels of an
:class:`~quchip.cutoff.ExcitationCutoff`. The matrix is always stored in the
lab frame,

.. math::

    U_\\mathrm{lab}(t_1, t_0) = R(t_1)\\, U_\\mathrm{solver}(t_1, t_0)\\, R(t_0)^\\dagger,
    \\qquad R(t) = e^{-2\\pi i t \\sum_i f_i n_i},

where ``f_i`` are the integration-frame frequencies and ``n_i`` counts
energy levels. In native coordinates the rotation acts in each device's
energy basis. The integration frame therefore changes only cost and accuracy.
A :class:`SubspacePropagator` holds the propagator on the dressed states of a
product of levels, from a batch with one ket per input.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

from quchip.algebra.array import array_kernel
from quchip.results.fidelity import unitary_target
from quchip.utils.constants import TWO_PI
from quchip.utils.jax_utils import contains_tracer, squared_magnitude

if TYPE_CHECKING:
    from quchip.engine.frames import FrameMap

FRAMES = ("dressed", "lab", "integration")


@dataclass(frozen=True)
class SubspacePropagator:
    """Propagator of a sequence on the dressed states of a product of levels.

    ``matrix[i, j]`` is ``⟨d_i|U(T, t₀)|d_j⟩`` in the record's frame. Here
    ``|d_k⟩`` is the dressed state of label k under the solve's approximation
    and excitation cutoff, and U is the propagator from the first saved time
    t₀ to the last saved time T. A frame gives each label the energy
    ``E_k = ground_energy + Σᵢ fᵢ kᵢ``, with the frequencies fᵢ of
    :attr:`frequencies`, and its matrix is
    ``exp(i 2π T E_i) ⟨d_i|U|d_j⟩_lab exp(−i 2π t₀ E_j)``. The dressed frame
    turns each selected device at its dressed frequency and removes the
    dressed ground energy. An idle label with at most one excitation then
    keeps amplitude 1, and other labels turn at their residual shifts, such
    as the static ZZ of two qubits. The integration frame gives the label
    amplitudes of
    :meth:`~quchip.results.results.SimulationResult.amplitude_array`, and the
    lab frame keeps every energy.

    Attributes
    ----------
    matrix : array_like, shape (d, d)
        Final label in rows and initial label in columns.
    labels : tuple of tuple of int
        Level of each selected device, for each row and column.
    devices : tuple of str
        Selected devices. Every other device starts and is projected in level 0.
    leakage : array_like, shape (d,)
        Probability ``1 − Σᵢ|matrix[i, j]|²`` that input j leaves the labels. It
        does not depend on the frame.
    frame : {"dressed", "lab", "integration"}
        Frame of :attr:`matrix`.
    frequencies : dict of str to scalar
        Frame frequency of each selected device, in GHz.
    ground_energy : scalar
        Frame energy of the all-ground label, in GHz.
    times : tuple of scalar
        Start time t₀ and end time T, in ns.
    omitted_channels : tuple of str
        Collapse channels that the solve left out. The matrix is the
        propagator of the Hamiltonian alone.
    batch : SimulationBatchResult
        The solve of each input, in the order of :attr:`labels`.
    """

    matrix: Any
    labels: tuple[tuple[int, ...], ...]
    devices: tuple[str, ...]
    leakage: Any
    frame: str
    frequencies: dict[str, Any]
    ground_energy: Any
    times: tuple[Any, Any]
    omitted_channels: tuple[str, ...]
    batch: Any

    def fidelity(self, target: Any) -> Any:
        """Return the average gate fidelity of the propagator against a unitary target.

        For a target V of dimension d, the average over pure inputs is
        ``(Tr(M†M) + |Tr(V†M)|²) / (d(d + 1))``. A target on all labels takes M
        as the :attr:`matrix`. A target on the computational labels only,
        those whose levels are all 0 or 1, takes M as the block of
        :attr:`matrix` on them, and then equals the score of
        :class:`~quchip.results.channel.SubspaceChannel` without dissipation.
        Leakage lowers ``Tr(M†M)``, so it lowers the fidelity.

        Parameters
        ----------
        target : array_like, shape (d, d) or (d_C, d_C)
            Unitary target in the frame and label order of this record.
        """
        target = array_kernel().to_array(target)
        return average_fidelity(self._block(target), target)

    def infidelity(self, target: Any) -> Any:
        """Return ``1 − F_avg`` against a unitary target, with F_avg from :meth:`fidelity`.

        Parameters
        ----------
        target : array_like, shape (d, d) or (d_C, d_C)
            Unitary target in the frame and label order of this record.
        """
        return 1.0 - self.fidelity(target)

    def _block(self, target: Any) -> Any:
        """Return the matrix, or its block on the computational labels for a target of that size."""
        dimension = np.shape(self.matrix)[0]
        computational = [index for index, levels in enumerate(self.labels) if all(level in (0, 1) for level in levels)]
        if len(computational) == dimension or not computational or target.shape != (len(computational),) * 2:
            return self.matrix
        return values_namespace(self.matrix).asarray(self.matrix)[np.ix_(computational, computational)]


def values_namespace(*values: Any) -> Any:
    """Return ``jax.numpy`` when a value is traced or a JAX array, else ``numpy``."""
    if contains_tracer(values) or any(type(value).__module__.startswith("jax") for value in values):
        import jax.numpy as jnp

        return jnp
    return np


def _label_frame(batch: Any, devices: tuple[str, ...], labels: tuple[tuple[int, ...], ...], frame: str) -> Any:
    """Return the solves, the label targets at T, and the record frame of a batch that starts in ``labels``.

    The targets are integration-frame vectors at the last saved time T. Label
    k gets the shift ``E_k − F_k`` from the integration-frame energy F_k to
    the record frame's energy E_k.
    """
    if frame not in FRAMES:
        raise ValueError(f"frame must be one of {FRAMES}; got {frame!r}.")
    results = tuple(batch)
    if len(results) < len(labels):
        raise ValueError(f"Expected at least {len(labels)} solves, got {len(results)}.")
    first = results[0]
    targets = first._label_targets
    if targets is None or first.device_info is None:
        raise RuntimeError("These results have no captured chip for label targets; they were not created by a solve.")
    backend = first._backend
    order = tuple(label for label, _ in first.device_info)
    end = first.times[-1:]
    vectors = []
    for levels in labels:
        fixed, moving = first._resolve_target(dict(zip(devices, levels)), "integration", end)
        vectors.append(backend.to_array(fixed).reshape(-1) if moving is None else moving[0])

    frame_map = first._frame_map()
    positions = [order.index(device) for device in devices]
    integration = {device: frame_map.frequencies[position] for device, position in zip(devices, positions)}
    if frame == "integration":
        frequencies, ground = integration, 0.0
    elif frame == "lab":
        frequencies, ground = {device: 0.0 for device in devices}, 0.0
    else:
        vacuum = (0,) * len(order)
        ground = targets.energy(vacuum)
        frequencies = {}
        for device, position in zip(devices, positions):
            excited = list(vacuum)
            excited[position] = 1
            frequencies[device] = targets.energy(tuple(excited)) - ground
    # The integration frame gives label k the energy Σᵢ fᵢ kᵢ; the record's frame replaces it with its own.
    shifts = [ground + sum(frequencies[device] * level - integration[device] * level
                           for device, level in zip(devices, levels)) for levels in labels]
    return results, vectors, frequencies, ground, shifts, (first.times[0], first.times[-1])


def average_fidelity(matrix: Any, target: Any) -> Any:
    """Return the average gate fidelity of a propagator block against a unitary target.

    For a target V of dimension d, the average over pure inputs in the
    block's states is ``(Tr(M†M) + |Tr(V†M)|²) / (d(d + 1))``, with M the
    block (Pedersen, Møller and Mølmer, Phys. Lett. A 367, 47 (2007)).
    Leakage lowers ``Tr(M†M)``, so it lowers the fidelity. The global phase
    of M does not change it. Both arrays have shape ``(d, d)``, with final
    states in rows and initial states in columns, and the target is in the
    frame and state order of the block.
    """
    target = array_kernel().to_array(target)
    xp = values_namespace(matrix, target)
    matrix = xp.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Average fidelity needs a square propagator block. Got shape {matrix.shape}.")
    dimension = matrix.shape[0]
    target = unitary_target(target, dimension)
    kept = xp.real(xp.sum(xp.conj(matrix) * matrix))
    overlap = squared_magnitude(xp.sum(xp.conj(target) * matrix))
    return (kept + overlap) / (dimension * (dimension + 1))


def subspace_propagator(batch: Any, devices: tuple[str, ...], labels: tuple[tuple[int, ...], ...], frame: str,
                        omitted_channels: tuple[str, ...]) -> SubspacePropagator:
    """Return the propagator of a batch whose points start in the dressed states of ``labels``.

    Point j of ``batch`` starts in the dressed state of ``labels[j]``. Row i
    of the integration-frame matrix projects every final state on the label
    target of ``labels[i]``.

    Parameters
    ----------
    batch : SimulationBatchResult
        Ket solves that share one chip, approximation, frame and time grid.
    devices : tuple of str
        Selected devices, in the order of the levels of each label.
    labels : tuple of tuple of int
        Level of each selected device, for each input.
    frame : {"dressed", "lab", "integration"}
        Frame of the returned matrix.
    omitted_channels : tuple of str
        Collapse channels that the solves left out.
    """
    results, vectors, frequencies, ground, shifts, (start, stop) = _label_frame(batch, devices, labels, frame)
    if len(results) != len(labels):
        raise ValueError(f"Expected {len(labels)} solves, got {len(results)}.")
    backend = results[0]._backend
    finals = []
    for result in results:
        if not backend.is_ket(result._raw_final_state()):
            raise TypeError("A propagator needs ket solves.")
        finals.append(backend.to_array(result._raw_final_state()).reshape(-1))
    xp = values_namespace(vectors, finals)
    amplitudes = xp.conj(xp.stack(vectors)) @ xp.stack(finals).T
    leakage = 1.0 - xp.sum(squared_magnitude(amplitudes), axis=0)
    shift = xp.stack([xp.asarray(value, dtype=float) for value in shifts])
    matrix = (xp.exp(1j * TWO_PI * stop * shift)[:, None] * amplitudes
              * xp.exp(-1j * TWO_PI * start * shift)[None, :])
    return SubspacePropagator(
        matrix=matrix,
        labels=tuple(labels),
        devices=tuple(devices),
        leakage=leakage,
        frame=frame,
        frequencies=frequencies,
        ground_energy=ground,
        times=(start, stop),
        omitted_channels=tuple(omitted_channels),
        batch=batch,
    )


def solver_levels(engine_result: Any) -> np.ndarray:
    """Return the level index of every device for each solver coordinate, shape ``(d, devices)``."""
    space = engine_result.excitation_space
    if space is not None:
        return np.asarray(space.levels, dtype=int)
    return np.array(list(itertools.product(*(range(int(d)) for d in engine_result.dims))), dtype=int).reshape(
        -1, len(engine_result.dims)
    )


def propagator_frame(problem: Any, labels: tuple[str, ...]) -> FrameMap:
    """Return the integration frame in the solver coordinates of a prepared problem."""
    from quchip.engine.frames import FrameMap

    result = problem.engine_result
    return FrameMap.create(problem.resolved_frame, labels, result.bases, problem.backend.array_module,
                           space=result.excitation_space)


def _map_columns(frame: FrameMap, matrix: Any, time: Any, open_system: bool, *, to_lab: bool) -> Any:
    """Rotate a batch of kets or column-stacked density matrices without forming a superoperator."""
    if not open_system:
        return frame.kets(matrix.T, time, to_lab=to_lab).T
    d = frame.energies.size
    densities = matrix.T.reshape(matrix.shape[1], d, d).swapaxes(-1, -2)
    mapped = frame.operators(densities, time, to_lab=to_lab)
    return mapped.swapaxes(-1, -2).reshape(matrix.T.shape).T


def _map_propagator(frame: FrameMap, matrix: Any, start: Any, stop: Any, open_system: bool, *, to_lab: bool) -> Any:
    """Map the output and, for a full propagator, the input. Selected inputs already changed frame at the start."""
    mapped = _map_columns(frame, matrix, stop, open_system, to_lab=to_lab)
    if start is None:
        return mapped
    # A R† = (R A†)†, including when R acts on column-stacked operators.
    return _map_columns(frame, mapped.conj().T, start, open_system, to_lab=to_lab).conj().T


@dataclass(frozen=True, eq=False)
class Propagator:
    """Lab-frame propagator of a sequence over ``[t0, t1]``.

    Create it with :meth:`QuantumSequence.propagator
    <quchip.control.sequence.QuantumSequence.propagator>`.

    Attributes
    ----------
    matrix : array
        ``(d, d)`` unitary, ``(d, k)`` image of the input states,
        ``(d², d²)`` superoperator on column-stacked density matrices, or
        ``(d², k)`` image of the input density matrices.
    kind : {"unitary", "superoperator"}
        Closed or open evolution.
    t0, t1 : float
        Start and end times in ns.
    labels : tuple of str
        Device labels in coordinate order.
    levels : numpy.ndarray
        ``(d, devices)`` level index of each solver coordinate.
    dims : tuple of int
        Retained levels of each device.
    frame_frequencies : mapping
        Integration-frame frequency of each device in GHz.
    inputs : array or None
        ``(d, k)`` lab-frame input states, or ``(d², k)`` column-stacked
        density matrices, at ``t0`` when columns were requested.
    options : mapping
        Solver options of the calculation.
    cutoff : int or None
        Excitation cutoff ``K`` of the solve, or ``None`` for the product space.
    """

    matrix: Any
    kind: str
    t0: float
    t1: float
    labels: tuple[str, ...]
    levels: np.ndarray
    dims: tuple[int, ...]
    frame_frequencies: Mapping[str, Any]
    inputs: Any = None
    options: Mapping[str, Any] = field(default_factory=dict)
    cutoff: int | None = None
    _problem: Any = field(default=None, repr=False)

    @classmethod
    def from_problem(cls, problem: Any, *, columns: Any = None) -> "Propagator":
        """Solve a prepared problem for its propagator.

        Parameters
        ----------
        problem : SolveProblem
            Deterministic problem built on the full retained coordinates.
        columns : array_like or None, default None
            ``(d, k)`` lab-frame input states at the first time, or ``(d², k)``
            column-stacked density matrices on a problem with collapse channels.
        """
        backend = problem.backend
        xp = backend.array_module
        engine_result = problem.engine_result
        levels = solver_levels(engine_result)
        labels = tuple(device.label for device in problem.chip.devices)
        frame = propagator_frame(problem, labels)
        times = xp.asarray(problem.tlist, dtype=float)
        t0, t1 = times[0], times[-1]
        open_system = bool(engine_result.collapse_terms)
        inputs = None
        solver_columns = None
        if columns is not None:
            inputs = xp.asarray(columns, dtype=complex)
            if inputs.ndim == 1:
                inputs = inputs[:, None]
            rows = levels.shape[0] ** 2 if open_system else levels.shape[0]
            if inputs.shape[0] != rows:
                space = "column-stacked density matrices of the solver space have" if open_system else (
                    "the solver space has")
                raise ValueError(f"columns have {inputs.shape[0]} rows; {space} {rows}.")
            solver_columns = _map_columns(frame, inputs, t0, open_system, to_lab=False)
        native = backend.solve_propagator(problem, solver_columns)
        matrix = _map_propagator(frame, xp.asarray(native), t0 if inputs is None else None, t1, open_system,
                                 to_lab=True)
        reduction = engine_result.metadata.get("excitation_reduction") or {}
        return cls(
            matrix=matrix,
            kind="superoperator" if open_system else "unitary",
            t0=t0,
            t1=t1,
            labels=labels,
            levels=levels,
            dims=tuple(int(d) for d in problem.chip.dims),
            frame_frequencies=dict(problem.resolved_frame.frequencies),
            inputs=inputs,
            options=dict(problem.options),
            cutoff=reduction.get("cutoff"),
            _problem=problem,
        )

    @cached_property
    def unitarity_defect(self) -> float | None:
        """Return ``max |U† U - I|`` over the computed columns, or ``None`` for a superoperator.

        For a block of input states, the reference is the inputs' own overlap
        matrix. A large defect means the integrator, not the physics, limits a
        fit.
        """
        if self.kind != "unitary":
            return None
        matrix = np.asarray(self.matrix)
        gram = matrix.conj().T @ matrix
        reference = np.eye(matrix.shape[1]) if self.inputs is None else (
            np.asarray(self.inputs).conj().T @ np.asarray(self.inputs))
        return float(np.abs(gram - reference).max())

    def solver_frame(self) -> Any:
        """Return the matrix in the problem's integration frame."""
        frame = propagator_frame(self._problem, self.labels)
        return _map_propagator(frame, self.matrix, self.t0 if self.inputs is None else None, self.t1,
                               self.kind == "superoperator", to_lab=False)
