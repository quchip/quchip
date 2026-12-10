"""The solves of a pulse sequence, which the methods of :class:`~quchip.control.sequence.QuantumSequence` call."""

from __future__ import annotations

import functools
import warnings
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from quchip.control.batch import ZippedBatchAxis
from quchip.dynamics.problem import (
    build_default_frame_problems,
    build_solve_batch_from_results,
    build_solve_problem,
    prepare_solve_problem_context,
    warn_default_frame,
)
from quchip.dynamics.sampling import AutomaticTimeGrid, sample_problems
from quchip.engine.assembly import compile_hamiltonian_template, instantiate_engine_result
from quchip.utils.batching import axis_members, axis_metadata, expand_axes
from quchip.utils.stack import user_stacklevel
from quchip.utils.warning_categories import QuchipWarning

if TYPE_CHECKING:
    from quchip.approximations import Approximation
    from quchip.control.batch import BatchAxis
    from quchip.devices.base import BaseDevice
    from quchip.engine.ir import FrameSpec
    from quchip.dynamics.problems import SolveBatch, SolveProblem, StateStorage
    from quchip.results.channel import SubspaceChannel
    from quchip.results.propagator import Propagator, SubspacePropagator
    from quchip.results.results import SimulationBatchResult, SimulationResult


def build_problem(
    self,
    tlist: Any | None = None,
    solver: str | None = None,
    options: dict | None = None,
    e_ops: dict | None = None,
    initial_state: Any | None = None,
    approximation: Approximation | None = None,
    frame: FrameSpec | None = None,
    states: StateStorage | None = None,
    dissipation: bool = True,
    run_args: dict | None = None,
    *,
    duration: Any | None = None,
) -> "SolveProblem":
    """Body of :meth:`quchip.control.sequence.QuantumSequence.build_problem`."""
    actual_tlist = self._resolve_tlist(tlist, duration=duration)
    drive_ops = self._materialize_drive_ops()
    return build_solve_problem(
        self._chip,
        drive_ops,
        actual_tlist,
        solver=solver,
        options=options, run_args=run_args,
        e_ops=e_ops,
        initial_state=initial_state,
        approximation=approximation,
        states=states,
        dissipation=dissipation,
        frame=frame,
    )


def build_batch(
    self,
    *axes: BatchAxis | ZippedBatchAxis,
    tlist: Any | None = None,
    solver: str | None = None,
    options: dict | None = None,
    e_ops: dict | None = None,
    initial_state: Any | None = None,
    approximation: Approximation | None = None,
    states: StateStorage | None = None,
    dissipation: bool = True,
    run_args: dict | None = None,
    duration: Any | None = None,
) -> "SolveBatch":
    """Body of :meth:`quchip.control.sequence.QuantumSequence.build_batch`."""
    self._validate_axes(axes)
    # A point maps (entry index, field) to a value, with the index None for a value of the whole sequence.
    shape, expanded = expand_axes(axes, lambda member: member.override_key)
    params_store = np.empty(shape if shape else (), dtype=object)
    for coord, point in expand_axes(axes, lambda member: member.name)[1]:
        params_store[coord] = point

    parameter_axes = any(member.target_kind == "parameter" for axis in axes for member in axis_members(axis))
    point_tlists = [
        self._resolve_tlist(tlist, duration=duration, overrides=self._entry_overrides(overrides))
        for _, overrides in expanded
    ]
    actual_tlist = point_tlists[0] if point_tlists else self._resolve_tlist(tlist, duration=duration)
    different_intervals = tlist is None and any(
        grid != actual_tlist for grid in point_tlists
    )
    per_point = parameter_axes or different_intervals or self._auto_frames_differ(
        expanded, actual_tlist, approximation
    )
    if not per_point:
        reference_drive_ops = self._materialize_drive_ops()
        default_frame: list[Any] | None = [] if self._chip.frame is None else None
        context = prepare_solve_problem_context(
            self._chip,
            actual_tlist,
            solver=solver,
            options=options, run_args=run_args,
            e_ops=e_ops,
            drive_ops=reference_drive_ops,
            approximation=approximation,
            states=states,
            dissipation=dissipation,
            initial_states=[overrides.get((None, "initial_state"), initial_state) for _, overrides in expanded],
            _default_frame_notes=default_frame,
        )
        if default_frame:
            (mode, _), = default_frame
            # Whether the rotating frame fits does not depend on pulses, but the plan of "auto" and its fit do.
            per_point = mode != "rotating" and self._auto_frames_differ(
                expanded, actual_tlist, approximation, planned=True
            )
            if not per_point:
                warn_default_frame(mode)
    if per_point:
        # Every point proves its exact space from the union of all initial states.
        all_states = [overrides.get((None, "initial_state"), initial_state) for _, overrides in expanded]
        builders: list[Any] = []
        for (coord, overrides), point_tlist in zip(expanded, point_tlists):
            parameter_bindings = {
                field: value
                for (index, field), value in overrides.items()
                if index is None and field != "initial_state"
            }
            entry_overrides = self._entry_overrides(overrides)
            axis_initial_state = overrides.get((None, "initial_state"))
            if axis_initial_state is not None and initial_state is not None:
                raise ValueError(
                    "initial_state may be provided either as a shared scalar or as a batch axis, not both"
                )

            variant = self.with_params(parameter_bindings)
            drive_ops = variant._materialize_drive_ops(entry_overrides)
            builders.append(
                functools.partial(
                    build_solve_problem,
                    variant._chip,
                    drive_ops,
                    point_tlist.bounds if isinstance(point_tlist, AutomaticTimeGrid) else point_tlist,
                    solver=solver,
                    options=options, run_args=run_args,
                    e_ops=e_ops,
                    initial_state=(axis_initial_state if axis_initial_state is not None else initial_state),
                    approximation=approximation,
                    states=states,
                    dissipation=dissipation,
                    _initial_states=all_states,
                )
            )

        if self._chip.frame is None:
            problems, builders = build_default_frame_problems(builders)
        else:
            problems = [build() for build in builders]
        if len({tuple(problem.engine_result.dims) for problem in problems}) > 1:
            # The points proved different exact spaces. One product space keeps the batch homogeneous.
            problems = [build(_product_space=True) for build in builders]

        from quchip.dynamics.problems import SolveBatch

        if tlist is None:
            problems = sample_problems(problems)
        from quchip.dynamics.problem import assign_point_noise

        return SolveBatch(
            chip=self._chip,
            problems=tuple(assign_point_noise(problems, split_keys=True)),
            params=params_store,
            shape=shape,
            axes=axis_metadata(axes),
        )

    template = compile_hamiltonian_template(
        self._chip,
        reference_drive_ops,
        resolved_frame=context.resolved_frame,
        approximation=context.approximation,
        _base_result=context._base_result,
    )
    reference_result = instantiate_engine_result(template, reference_drive_ops, self._chip)

    engine_results: list[Any] = []
    initial_states: list[Any] = []
    for coord, overrides in expanded:
        axis_initial_state = overrides.get((None, "initial_state"))
        entry_overrides = self._entry_overrides(overrides)
        if axis_initial_state is not None and initial_state is not None:
            raise ValueError("initial_state may be provided either as a shared scalar or as a batch axis, not both")
        engine_result = reference_result
        if entry_overrides:
            # Scalar-only entry overrides keep the skeleton; engine errors must propagate.
            drive_ops = self._materialize_drive_ops(entry_overrides)
            engine_result = instantiate_engine_result(template, drive_ops, self._chip)
        engine_results.append(engine_result)
        initial_states.append(axis_initial_state if axis_initial_state is not None else initial_state)

    batch = build_solve_batch_from_results(
        context, engine_results, initial_states=initial_states
    )
    from quchip.dynamics.problem import assign_point_noise

    return replace(
        batch,
        problems=tuple(assign_point_noise(list(batch.problems), split_keys=True)),
        params=params_store,
        shape=shape,
        axes=axis_metadata(axes),
    )


def simulate(
    self,
    tlist: Any | None = None,
    solver: str | None = None,
    options: dict | None = None,
    e_ops: dict | None = None,
    initial_state: Any | None = None,
    *,
    backend: Any | None = None,
    partition: bool = True,
    approximation: Approximation | None = None,
    states: StateStorage | None = None,
    dissipation: bool = True,
    run_args: dict | None = None,
    duration: Any | None = None,
    frame: FrameSpec | None = None,
) -> "SimulationResult":
    """Body of :meth:`quchip.control.sequence.QuantumSequence.simulate`."""
    from quchip.dynamics.solve import simulate as _engine_simulate
    actual_tlist = self._resolve_tlist(tlist, duration=duration)
    drive_ops = self._materialize_drive_ops()
    return _engine_simulate(
        self._chip, drive_ops, actual_tlist,
        solver=solver, options=options, run_args=run_args, e_ops=e_ops,
        initial_state=initial_state,
        partition=partition,
        approximation=approximation,
        states=states,
        dissipation=dissipation,
        frame=frame,
    )


def simulate_batch(
    self,
    *axes: BatchAxis | ZippedBatchAxis,
    tlist: Any | None = None,
    solver: str | None = None,
    options: dict | None = None,
    e_ops: dict | None = None,
    initial_state: Any | None = None,
    backend: Any | None = None,
    progress: bool = True,
    approximation: Approximation | None = None,
    states: StateStorage | None = None,
    dissipation: bool = True,
    run_args: dict | None = None,
    duration: Any | None = None,
    max_workers: int | None = None,
) -> "SimulationBatchResult":
    """Body of :meth:`quchip.control.sequence.QuantumSequence.simulate_batch`."""
    problem_batch = self.build_batch(
        *axes,
        tlist=tlist,
        duration=duration,
        solver=solver,
        options=options, run_args=run_args,
        e_ops=e_ops,
        initial_state=initial_state,
        approximation=approximation,
        states=states,
        dissipation=dissipation,
    )
    result = self._chip.solve_many(
        problem_batch, progress=progress, max_workers=max_workers,
    )
    return result


def propagator(
    self,
    tlist: Any | None = None,
    *,
    columns: Any = None,
    frame: FrameSpec | None = None,
    options: dict | None = None,
    approximation: Approximation | None = None,
    dissipation: bool = True,
    backend: Any | None = None,
    duration: Any | None = None,
) -> "Propagator":
    """Body of :meth:`quchip.control.sequence.QuantumSequence.propagator`."""
    from quchip.dynamics.problem import build_solve_problem
    from quchip.results.propagator import Propagator

    if tlist is None:
        grid = self._resolve_tlist(None, duration=duration)
        times = np.array([0.0, float(grid.bounds[-1])])
    else:
        if duration is not None:
            raise ValueError("duration and tlist are mutually exclusive.")
        times = np.asarray(tlist, dtype=float)
        if times.ndim != 1 or times.size < 2:
            raise ValueError("tlist needs at least a start and an end time.")
        times = times[[0, -1]]
    problem = build_solve_problem(
        self._chip, self._materialize_drive_ops(), times, options=options,
        approximation=approximation, states="final", dissipation=dissipation, frame=frame,
        _product_space=True,
    )
    if columns is not None and not hasattr(columns, "shape"):
        columns = np.stack(
            [np.asarray(state.full() if hasattr(state, "full") else state).reshape(-1, order="F")
             for state in columns],
            axis=1,
        )
    return Propagator.from_problem(problem, columns=columns)


def subspace_propagator(
    self,
    devices: str | BaseDevice | Sequence[str | BaseDevice],
    levels: Sequence[int] = (0, 1),
    *,
    frame: str = "dressed",
    tlist: Any | None = None,
    duration: Any | None = None,
    solver: str | None = None,
    options: dict | None = None,
    backend: Any | None = None,
    approximation: Approximation | None = None,
    dissipation: bool = False,
    progress: bool = False,
    max_workers: int | None = None,
) -> "SubspacePropagator":
    """Body of :meth:`quchip.control.sequence.QuantumSequence.subspace_propagator`."""
    from quchip.results.propagator import FRAMES, subspace_propagator

    if dissipation:
        raise ValueError("subspace_propagator() gives the propagator of the Hamiltonian alone, so it cannot "
                         "include collapse channels. Use subspace_channel() for the gate with them.")
    if frame not in FRAMES:
        raise ValueError(f"frame must be one of {FRAMES}; got {frame!r}.")
    names, labels = self._subspace_labels(devices, levels)
    problem_batch = self.build_batch(
        self.vary("initial_state", [dict(zip(names, label)) for label in labels]),
        tlist=tlist,
        duration=duration,
        solver=solver,
        options=options,
        approximation=approximation,
        states="final",
        dissipation=False,
    )
    omitted = tuple(channel.key for channel in problem_batch.problems[0].engine_result.slh.channels)
    batch = self._chip.solve_many(problem_batch, progress=progress, max_workers=max_workers)
    return subspace_propagator(batch, names, labels, frame, omitted)


def subspace_channel(
    self,
    devices: str | BaseDevice | Sequence[str | BaseDevice],
    levels: Sequence[int] = (0, 1),
    *,
    frame: str = "dressed",
    tlist: Any | None = None,
    duration: Any | None = None,
    solver: str | None = None,
    options: dict | None = None,
    backend: Any | None = None,
    approximation: Approximation | None = None,
    progress: bool = False,
    max_workers: int | None = None,
) -> "SubspaceChannel":
    """Body of :meth:`quchip.control.sequence.QuantumSequence.subspace_channel`."""
    import itertools

    from quchip.dynamics.problems import SolveBatch
    from quchip.results.channel import subspace_channel
    from quchip.results.propagator import FRAMES

    if frame not in FRAMES:
        raise ValueError(f"frame must be one of {FRAMES}; got {frame!r}.")
    names, labels = self._subspace_labels(devices, levels)
    label_batch = self.build_batch(
        self.vary("initial_state", [dict(zip(names, label)) for label in labels]),
        tlist=tlist,
        duration=duration,
        solver=solver,
        options=options,
        approximation=approximation,
        states="final",
        dissipation=True,
    )
    problems = list(label_batch.problems)
    if problems[0].stochastic:
        raise ValueError("A channel needs the master equation; trajectory solvers give conditioned states.")
    channels = tuple(channel.key for channel in problems[0].engine_result.slh.channels)
    if not channels:
        warnings.warn("The chip has no collapse channels; subspace_propagator() gives this gate with "
                      "fewer solves.", QuchipWarning, stacklevel=user_stacklevel())
    native = problems[0].backend
    half = 2**-0.5
    for i, j in itertools.combinations(range(len(labels)), 2):
        first, second = problems[i].initial_state, problems[j].initial_state
        for phase in (1.0, 1j):
            state = native.linear_combination([(half, first), (half * phase, second)])
            problems.append(replace(problems[i], initial_state=state))
    pure_inputs = SolveBatch(chip=label_batch.chip, problems=tuple(problems), shape=(len(problems),))
    batch = self._chip.solve_many(pure_inputs, progress=progress, max_workers=max_workers)
    return subspace_channel(batch, names, labels, frame, channels)
