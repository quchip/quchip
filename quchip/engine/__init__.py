"""Engine pipeline: ``Chip → ResolvedFrame → EngineResult → SolveProblem``.

The engine is the physics-to-solver layer. It owns no solvers and no
backend-specific types, and produces structured, backend-agnostic descriptions
that each backend converts to its own optimal form.

Responsibilities
----------------
* :mod:`quchip.engine.frames` resolves a
  ``FrameSpec`` into :class:`~quchip.engine.ir.ResolvedFrame`
  (per-device frame frequencies, demodulation frequencies, and the
  frame mode).
* :mod:`quchip.engine.assembly` assembles an
  :class:`~quchip.engine.ir.EngineResult` with static terms, dynamic terms, and
  their :class:`~quchip.declarative.signals.ScalarModulation` signal programs. It applies
  2π, rotating-frame subtraction, RWA band decomposition (Jaynes & Cummings
  1963; Gambetta et al., *PRA* **74**, 042318 (2006)).
* :mod:`quchip.engine.excitation` reads the excitation-number structure of a
  resolved chip into an :class:`~quchip.engine.excitation.ExcitationStructure`.
* :mod:`quchip.engine.observables` decomposes dict-form ``e_ops`` into
  solver-ready bands and, after the solve, demodulates expectations back into
  the lab/control frame.
* :mod:`quchip.dynamics.problem` packages solve inputs
  (including collapse operators) into a frozen
  :class:`~quchip.dynamics.problems.SolveProblem` or
  :class:`~quchip.dynamics.problems.SolveBatch`.

The solve calls (``simulate``, ``build_problem``, ``solve_problem``,
``solve_batch``, ``solve_many`` and the steady-state calls) are in
:mod:`quchip.dynamics.solve`, and the solve requests ``SolveProblem``,
``SolveBatch`` and ``SteadyStateProblem`` in :mod:`quchip.dynamics.problems`.
"""
# The single 2π boundary lives in `quchip.engine.assembly` and nowhere else.

from __future__ import annotations

from quchip.engine.ir import (
    CollapseTerm,
    DroppedTerm,
    DynamicTerm,
    EngineResult,
    HamiltonianProgram,
    LinearResponseProblem,
    ResolvedSLH,
    SLHChannel,
    StaticTerm,
)
from quchip.engine.basis import BasisRecord
from quchip.engine.frames import FramePlan, FrameResidual, FrameTone, plan_frame
from quchip.engine.slh import concatenate, feedback_reduce, series_product

__all__ = [
    "FramePlan",
    "FrameResidual",
    "FrameTone",
    "plan_frame",
    "CollapseTerm",
    "DroppedTerm",
    "DynamicTerm",
    "EngineResult",
    "HamiltonianProgram",
    "LinearResponseProblem",
    "ResolvedSLH",
    "SLHChannel",
    "StaticTerm",
    "BasisRecord",
    "series_product",
    "concatenate",
    "feedback_reduce",
]

