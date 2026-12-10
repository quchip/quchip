"""Record the route of a calculation, and choose how static calculations diagonalize a chip.

:class:`SolveRoute` records the numerical route of a stationary or static
calculation and the reason for it, and :data:`WORKFLOWS` lists what each
public workflow supports. Static calculations diagonalize the blocks of a
conserving chip or of an excitation cutoff, and otherwise the full static
model. The stationary route choice is in :mod:`quchip.dynamics.routes`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class SolveRoute:
    """The numerical route of one stationary or static calculation and the reason for it.

    Attributes
    ----------
    name : str
        ``"linear_response"`` for passive-linear mode equations,
        ``"vacuum_response"`` for the vacuum and one-excitation states under a
        weak probe, ``"conditional_response"`` for a frozen dressed reference,
        ``"sector_stationary"`` for the excitation sectors ``N <= K``, and
        ``"stationary_resolvent"`` for the backend's stationary Liouvillian on
        the product space or on the retained labels of an excitation cutoff.
        Static calculations use ``"sector_eigensystem"`` or ``"full_eigensystem"``.
    reason : str
        Why the planner chose the route.
    dimension : int
        Number of modes or states that the route solves on.
    arrays : str
        Array library of the solve, ``"numpy"`` or ``"jax"``.
    peak_bytes : int or None
        Estimated peak memory of the solve, calculated on request. ``None``
        means that the route has no estimate.
    """

    name: str
    reason: str
    dimension: int
    arrays: str
    _peak_bytes: Any = field(default=None, repr=False, compare=False)

    @property
    def peak_bytes(self) -> int | None:
        """Estimated peak memory of the solve in bytes, or ``None``."""
        value = self._peak_bytes
        return value() if callable(value) else value


@dataclass(frozen=True)
class Workflow:
    """What one public workflow supports.

    Attributes
    ----------
    name : str
        Public name of the workflow in messages.
    cutoff : bool
        Whether the workflow runs under an :class:`~quchip.ExcitationCutoff`.
    sectors : bool
        Whether the planner can solve the workflow on excitation sectors.
        The sector route needs concrete values, because it solves on host
        NumPy arrays. Traced values use the backend's Liouvillian.
    """

    name: str
    cutoff: bool
    sectors: bool


WORKFLOWS: Mapping[str, Workflow] = MappingProxyType({workflow.name: workflow for workflow in (
    Workflow("steadystate()", cutoff=True, sectors=True),
    Workflow("VNA.sweep()", cutoff=False, sectors=False),
    Workflow("VNA.resonances()", cutoff=False, sectors=False),
    Workflow("VNA.finite_power()", cutoff=True, sectors=True),
    Workflow("VNA.measure()", cutoff=True, sectors=True),
    Workflow("VNA.output_spectrum()", cutoff=True, sectors=True),
    Workflow("VNA.g1()", cutoff=True, sectors=True),
    Workflow("VNA.g2()", cutoff=True, sectors=True),
    Workflow("fit_a_dress(evaluator='local')", cutoff=False, sectors=False),
    Workflow("eliminate()", cutoff=False, sectors=False),
    Workflow("eliminate_spectators()", cutoff=False, sectors=False),
    Workflow("active_patch()", cutoff=False, sectors=False),
    Workflow("partition()", cutoff=False, sectors=False),
)})


def require_workflow(chip: Any, name: str) -> Workflow:
    """Return a workflow's capabilities, and raise when the chip's excitation cutoff is outside them.

    Parameters
    ----------
    chip : Chip
        Chip whose excitation cutoff is checked.
    name : str
        Key of the workflow in :data:`WORKFLOWS`.
    """
    from quchip.cutoff import active_cutoff

    workflow = WORKFLOWS[name]
    policy = active_cutoff(chip)
    if policy is not None and not workflow.cutoff:
        raise ValueError(
            f"{workflow.name} does not support an excitation cutoff, and this chip keeps only "
            f"N <= {policy.max_total}. Use chip.with_space(None) to run it on the full product space."
        )
    return workflow


def array_name(backend: Any) -> str:
    """Return the name of a backend's array library."""
    return "numpy" if backend.array_module is np else "jax"


def weak_probe_reason(chip: Any, labels: tuple[str, ...]) -> str:
    """Return why neither the harmonic nor the vacuum response gives a chip's small-signal matrix."""
    from quchip.engine.linear_response import UnsupportedLinearModel, sector_response_model

    try:
        sector_response_model(chip, labels)
    except UnsupportedLinearModel as error:
        detail = str(error) or "The model does not keep the excitation structure of the vacuum response."
    else:
        detail = "The vacuum response does not support this port network."
    return f"The chip is not passive and harmonic. {detail}"


def static_route(chip: Any, structure: Any) -> SolveRoute:
    """Return how static dressed calculations diagonalize a chip.

    Parameters
    ----------
    chip : Chip
        Chip whose static model is diagonalized.
    structure : ExcitationStructure
        Excitation structure of that static model.
    """
    arrays = array_name(chip.backend)
    if structure.cutoff is not None:
        return SolveRoute("sector_eigensystem", f"The excitation cutoff keeps N <= {structure.cutoff}, so a dressed "
                          "calculation diagonalizes the class of totals that holds its label.",
                          structure.largest_block(structure.cutoff), arrays)
    if structure.conserves:
        return SolveRoute("sector_eigensystem", "The static model conserves N, so a dressed calculation diagonalizes "
                          "the sector of its label.", structure.largest_block(2), arrays)
    return SolveRoute("full_eigensystem", "The static model does not conserve N, so dressed calculations diagonalize "
                      "the full static model. chip.excitation_structure() lists the terms that change N.",
                      prod(chip.dims), arrays)


