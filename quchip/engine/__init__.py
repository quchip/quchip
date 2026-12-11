"""Engine pipeline: ``Chip → ResolvedFrame → EngineResult → SolveProblem``.

The engine is the physics-to-solver layer. It owns no solvers and no
backend-specific types, and produces structured, backend-agnostic descriptions
that each backend converts to its own optimal form.

The solve calls (``simulate``, ``build_problem``, ``solve_problem``,
``solve_batch``, ``solve_many`` and the steady-state calls) are in
:mod:`quchip.dynamics.solve`, and the solve requests ``SolveProblem``,
``SolveBatch`` and ``SteadyStateProblem`` in :mod:`quchip.dynamics.problems`.
"""
# A Hamiltonian in GHz takes its 2π factor in `quchip.engine.assembly.angular` and nowhere else.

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
from quchip.declarative.basis import BasisRecord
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
