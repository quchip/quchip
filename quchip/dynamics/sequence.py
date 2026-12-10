"""The solves of a pulse sequence, which the methods of :class:`~quchip.control.sequence.QuantumSequence` call."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from quchip.dynamics.problem import build_solve_problem
from quchip.utils.stack import user_stacklevel
from quchip.utils.warning_categories import QuchipWarning

if TYPE_CHECKING:
    from quchip.approximations import Approximation
    from quchip.control.batch import BatchAxis, ZippedBatchAxis
    from quchip.devices.base import BaseDevice
    from quchip.engine.ir import FrameSpec, SolveProblem, StateStorage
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

    from quchip.engine.ir import SolveBatch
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
