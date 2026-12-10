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
Their old paths in this module give them with a ``DeprecationWarning`` until
quchip 0.7.0.
"""
# The single 2π boundary lives in `quchip.engine.assembly` and nowhere else.

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING, Any

from quchip.engine.ir import (
    CanonicalOperator,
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
from quchip.declarative.signals import Carrier, ScalarModulation
from quchip.engine.basis import BasisRecord
from quchip.engine.frames import FramePlan, FrameResidual, FrameTone, plan_frame
from quchip.engine.slh import concatenate, feedback_reduce, series_product
from quchip.utils.deprecation import warn_renamed

if TYPE_CHECKING:
    # The names that moved out of this module, for type checkers.
    from quchip.dynamics.problems import SolveBatch, SolveProblem, SteadyStateProblem

__all__ = [
    "FramePlan",
    "FrameResidual",
    "FrameTone",
    "plan_frame",
    "simulate",
    "steadystate",
    "steadystate_batch",
    "build_problem",
    "build_steadystate_problem",
    "solve_problem",
    "solve_many",
    "solve_batch",
    "build_engine_result",
    "CanonicalOperator",
    "CollapseTerm",
    "Carrier",
    "DroppedTerm",
    "DynamicTerm",
    "EngineResult",
    "HamiltonianProgram",
    "LinearResponseProblem",
    "ResolvedSLH",
    "ScalarModulation",
    "SLHChannel",
    "SolveBatch",
    "SolveProblem",
    "SteadyStateProblem",
    "StaticTerm",
    "BasisRecord",
    "series_product",
    "concatenate",
    "feedback_reduce",
]


# Wrapper bodies defer the heavy imports so package import stays cheap and
# order-tolerant. ``chip.analysis`` (pulled by ``quchip.chip.__init__``)
# imports :func:`resolve_frame` from ``engine.frames``, which triggers
# this ``engine/__init__`` while ``quchip.chip`` is still partially
# initialized. ``assembly`` / ``problem`` import ``Chip`` only
# under TYPE_CHECKING, but they pull the backend and control stacks;
# deferring those into the wrapper bodies keeps their cost off the
# package-import path.


def build_engine_result(chip: Any, drive_ops: list, **kwargs: Any) -> EngineResult:
    """Assemble a :class:`EngineResult` for a resolved frame.

    Parameters
    ----------
    chip : Chip
        The chip whose device, coupling, and drive Hamiltonians are assembled.
    drive_ops : list of ControlOp
        Scheduled classical-drive or coherent-field operations to embed as dynamic terms.
    **kwargs
        Forwarded to
        :func:`quchip.engine.assembly.build_engine_result`
        (notably ``resolved_frame``).

    Returns
    -------
    EngineResult
        Static and dynamic terms plus dropped-term records.
    """
    from quchip.engine.assembly import build_engine_result as _build

    return _build(chip, drive_ops, **kwargs)


_MOVED_TO_DYNAMICS = frozenset({
    "build_problem", "build_steadystate_problem", "simulate", "solve_batch", "solve_many", "solve_problem",
    "steadystate", "steadystate_batch",
})
_MOVED_TO_PROBLEMS = frozenset({"SolveBatch", "SolveProblem", "SteadyStateProblem"})


def __getattr__(name: str) -> Any:
    """Return a name that moved to :mod:`quchip.dynamics`, with a ``DeprecationWarning``."""
    new: ModuleType
    if name in _MOVED_TO_DYNAMICS:
        import quchip.dynamics.solve as new
    elif name in _MOVED_TO_PROBLEMS:
        import quchip.dynamics.problems as new
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    warn_renamed(f"{__name__}.{name}", f"{new.__name__}.{name}", removal="0.7.0")
    return getattr(new, name)
