"""Model reduction: ``eliminate()`` and its device, coupling and effective-term targets."""

from __future__ import annotations

from quchip.transformations.active_patch import (
    ActivePatchResult,
    SpectatorEliminationResult,
    active_patch,
    eliminate_spectators,
)
from quchip.transformations.dispatch import eliminate
from quchip.analysis.sw import EliminationError
from quchip.transformations.result import EliminationResult, ReductionMap

__all__ = [
    "ActivePatchResult",
    "active_patch",
    "EliminationError",
    "EliminationResult",
    "ReductionMap",
    "eliminate",
    "eliminate_spectators",
    "SpectatorEliminationResult",
]
