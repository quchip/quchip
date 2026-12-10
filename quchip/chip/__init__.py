"""Chip topology: the composite quantum system and its two-body couplings.

A :class:`Chip` bundles devices, couplings, and (optionally) control equipment
into one composite system, which the engine assembles into a solver-ready
problem. Dressed-state analysis lives in :mod:`quchip.chip.analysis`.
"""
# Every chip holds the dressed-state analysis as `chip.analysis` and exposes it
# via the chip's public methods.

# The devices load before the engine (through chip.analysis), so that declarative.models finds them complete.
import quchip.devices  # noqa: F401
from quchip.chip.analysis import KerrMatrix
from quchip.chip.chip import Chip
from quchip.chip.port_network import ComponentPort, NetworkPort, PortNetwork
from quchip.chip.ports import Port
from quchip.chip.couplings import Capacitive, Coupling, CrossKerr, TunableCapacitive
from quchip.chip.transformations import (
    ActivePatchResult,
    ChipTransform,
    EliminationError,
    EliminationResult,
    ReductionMap,
    SpectatorEliminationResult,
    active_patch,
    eliminate,
    eliminate_spectators,
)
from quchip.engine.dressing import DressedResult

__all__ = [
    "Chip",
    "DressedResult",
    "KerrMatrix",
    "Port",
    "PortNetwork",
    "ComponentPort",
    "NetworkPort",
    "Capacitive",
    "Coupling",
    "CrossKerr",
    "TunableCapacitive",
    "ChipTransform",
    "EliminationError",
    "EliminationResult",
    "ReductionMap",
    "eliminate",
    "eliminate_spectators",
    "SpectatorEliminationResult",
    "ActivePatchResult",
    "active_patch",
]
