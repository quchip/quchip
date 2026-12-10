"""The public ``eliminate`` function, which gives a target to its reduction.

The reductions are in the sibling modules
(:mod:`quchip.transformations.eliminate_device`,
:mod:`quchip.transformations.eliminate_coupling`,
:mod:`quchip.transformations.eliminate_effective`). The generic P/Q
partitioning physics is in :mod:`quchip.analysis.sw`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from quchip.transformations.eliminate_coupling import reduce_coupling
from quchip.transformations.eliminate_device import reduce_device
from quchip.transformations.eliminate_effective import reduce_effective_terms
from quchip.transformations.methods import REDUCTION_METHODS
from quchip.transformations.result import EliminationResult
from quchip.utils.labeling import resolve_label

if TYPE_CHECKING:
    from quchip.chip.chip import Chip


def eliminate(chip: "Chip", target: Any, *, method: Literal["sw", "exact"] = "sw",
              local: bool = False) -> EliminationResult:
    """Reduce a far-detuned device, an edge coupling or effective terms, and return a reduced chip.

    ``target`` is resolved against the chip's device, coupling and
    effective-term labels. These labels are disjoint by construction, because
    :class:`~quchip.chip.chip.Chip` rejects colliding labels. ``target``
    dispatches to one of three model reductions:

    - **Device target**: remove a far-detuned mode and keep its calculated
      Hamiltonian correction, transformed channels and interpretation map.
      Surviving devices and direct couplings keep their values as defined. A mode
      that connects several survivors contributes a separate mediated exchange edge
      per pair. Each edge reports ``∂J/∂ω_c`` for control retargeting. Capacitive
      legs emit :class:`~quchip.chip.couplings.Capacitive` or
      :class:`~quchip.chip.couplings.TunableCapacitive` when controls require it.
      Other legs emit a first-transition exchange edge. Direct and mediated
      contributions can cancel in the complete Hamiltonian. Successive reductions
      compose through ``eliminate(eliminate(chip, "TC1").chip, "TC2")``.
    - **Coupling target**: keep both endpoints and remove the selected edge. A
      coordinate change from that isolated pair acts on the entire Hamiltonian,
      including parallel and spectator interactions. The exact route keeps a
      full unitary transformation, and SW keeps terms through second order. The
      correction keeps per-level shifts and does not fold them into endpoint
      frequencies or a uniform cross-Kerr coefficient.
    - **Effective-terms target**: keep every device and edge. Diagonalize the
      selected :class:`~quchip.chip.effective.EffectiveTerms` exactly with the
      local Hamiltonians of the devices they act on, for example the junction
      cosine of an energy-participation chip. The rotation acts on the entire
      Hamiltonian, and the correction keeps each level's shift, so dressed
      calculations on the reduced chip return the source spectrum. Only
      ``method="exact"`` is implemented.

    Parameters
    ----------
    chip
        Source chip (never mutated).
    target
        The device, coupling or effective terms to eliminate, as a label string
        or object.
    method
        ``"sw"`` (default) keeps second-order Schrieffer-Wolff terms with the
        chip's approximation. ``"exact"`` uses the static Hamiltonian that
        ``chip.approximation`` retains, without the bands that it discards. For
        device targets, it diagonalizes the full chip and selects a kept
        subspace, and it rejects ambiguous computational labels.
        For edge targets, it diagonalizes the selected isolated pair and
        transforms the full chip through that unitary. Surviving noise operators
        follow the captured map, and components keep rate ownership. Control
        operators are not transformed yet.
    local
        For a device target with ``method="sw"``, compute its generator on a
        patch. The patch holds the device and every device that shares a
        coupling, an effective Hamiltonian or a port with it. It also holds the
        far device of each coupling whose diagonal part depends on such a
        neighbour's level, as for a ``CrossKerr`` edge. It holds each such effective
        Hamiltonian and every device that the device's port operators act on.
        The reduction never assembles the full product space, and
        devices and couplings outside the patch stay unchanged. Each part of
        the correction and each transformed channel keeps its own support, so
        later patches stay local. The result matches full-chip reduction up to
        recorded numerical omissions. Devices linked only through a feedline
        do not enlarge the patch: the full network regenerates its terms from
        transformed ports. The removed mode's reference section reads its
        intermediate states from all local Hamiltonian terms, including
        spectator dressing.
        ``chi`` describes only the patch. In a chain of local steps, an
        operator on a kept device spreads over each patch that it meets, so
        the order of the steps sets its size. If every coupler of a ring
        goes first, a drive on one transmon spreads over all of them.
        :func:`~quchip.transformations.eliminate_spectators` chooses an
        order (PHYSICS.md §10.7). Each local step reports its widest operator
        support in ``notes`` and warns when one dense copy of that operator
        needs 256 MiB or more.

    Returns
    -------
    EliminationResult

    Examples
    --------
    >>> from quchip import DuffingTransmon, Resonator, Capacitive, Chip
    >>> from quchip.transformations import eliminate
    >>> q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    >>> r = Resonator(freq=7.0, levels=5, label="r")
    >>> chip = Chip([q, r], couplings=[Capacitive(q, r, g=0.05)])
    >>> result = eliminate(chip, r)          # r removed; its correction is retained
    >>> reduced = result.chip
    >>> [d.label for d in reduced.devices]
    ['q']
    """
    from quchip.engine.routes import require_workflow

    require_workflow(chip, "eliminate()")
    if method not in REDUCTION_METHODS:
        expected = " or ".join(repr(n) for n in sorted(REDUCTION_METHODS))
        raise ValueError(f"Unknown method {method!r} for eliminate(); expected {expected}.")
    # A chip rejects a label that two of these kinds share, so at most one kind holds the target.
    label = resolve_label(target)
    if label in chip.coupling_map:
        kind, reduce = "coupling", reduce_coupling
    elif label in chip.device_map:
        return reduce_device(chip, target, method, local=local)
    elif label in {terms.label for terms in chip.effective_terms}:
        kind, reduce = "effective terms", reduce_effective_terms
    else:
        raise KeyError(f"'{label}' names no device, coupling or effective terms on chip '{chip.label}'.")
    if local:
        raise NotImplementedError(f"local=True does not support {kind} targets.")
    return reduce(chip, target, method)
