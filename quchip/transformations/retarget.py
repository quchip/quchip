"""Retarget rules for control lines stranded by ``eliminate()``.

A control line's target has no image in the reduced model when its device was
eliminated or its coupling touched the eliminated mode. A converter replaces
such a line with equivalent lines wired to the reduced chip: a
:class:`~quchip.control.drive.FluxDrive` on an eliminated coupler becomes a
:class:`~quchip.control.drive.ParametricDrive` that pumps each emitted edge,
when the line shifts ``E_k - E_0`` of the coupler by ``k`` times its signal.
A target with no rule raises an error before the reduction starts, which says
to unwire the line or keep the target.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any, Callable

import jax
import numpy as np
from scipy import sparse

from quchip.algebra.array import array_kernel
from quchip.analysis.sw import EliminationError
from quchip.control.drive import FluxDrive
from quchip.devices.base import BaseDevice
from quchip.devices.protocols import FluxCoupled
from quchip.utils.jax_utils import concrete_array_module, contains_tracer


@dataclass(frozen=True)
class RetargetContext:
    """Everything a converter can consult, built by ``eliminate()`` after the fold.

    ``chip`` is the original chip before the elimination, read-only.
    ``reduced_chip`` is the final reduced chip: every emitted or upgraded edge
    already exists on it, and control equipment is not yet attached.
    ``mode_label`` is the label of the eliminated device, coupling or effective
    terms.

    ``result_kind`` is ``"edge"`` when the eliminated device mediated exchange
    between two or more survivors (one effective edge per survivor pair),
    ``"leaf-fold"`` for a single-survivor leaf, ``"coupling"`` for a coupling
    target and ``"effective"`` for effective terms.

    For ``"edge"``, ``edges`` holds the per-pair reduction entries, keyed
    ``(label_a, label_b)`` in emission order. Each entry has ``"coupling"`` (the
    edge's label on the reduced chip) and the exchange bookkeeping (``"j_eff"``,
    ``"dJ_domega_c"``, ...). The entries are always pair-keyed, so one entry is
    the two-survivor case, not a different shape. ``edges`` is an empty mapping
    for ``"coupling"`` and ``"effective"``, and ``None`` for ``"leaf-fold"``.
    """

    chip: Any
    reduced_chip: Any
    mode_label: str
    result_kind: str
    edges: dict[tuple[str, str], dict[str, Any]] | None


@dataclass(frozen=True)
class RetargetResult:
    """A converter's replacement lines, extra signal-chain transforms, and fold note.

    Exactly one of the replacement ``lines`` keeps the original line's label, so
    existing ``Crosstalk``/``Delay`` entries keyed by that label, and replayed
    ``schedule()`` calls, stay valid. All other lines carry derived labels.
    ``transforms`` are appended in application order: the equipment applies its
    chain front to back, so a transform that feeds a line must come before a
    transform that scales it. ``note`` is one line appended to
    :attr:`EliminationResult.notes`. ``check`` is called with the reduced chip
    once the replacement lines act in its retained coordinates. It raises when
    a line does not hold what the converter computed, or sets a traced factor
    of the converter's transforms to NaN.
    """

    lines: tuple[Any, ...]
    transforms: tuple[Any, ...] = ()
    note: str = ""
    check: Callable[[Any], None] | None = None


def _flux_edge_pump_rule(line: Any, ctx: RetargetContext) -> RetargetResult:
    """FluxDrive on an eliminated coupler → one baseband ParametricDrive per emitted edge.

    The flux line modulates the removed mode's frequency in GHz.
    Each emitted edge receives its second-order gain ``dJ_ab/domega_c``.
    The first pump keeps the original line label. Further pumps receive
    unit-amplitude crosstalk copies before their own gains apply.
    This order preserves relative weights without dividing traced values.

    The conversion is linear in frequency modulation and second order in
    dispersive coupling, including for exact elimination. It requires
    modulation small compared with detuning and holds charge elements fixed.
    The gain is the quasistatic derivative of the exchange, so it holds for a
    modulation frequency small compared with the detunings. Under ``RWA()``, a
    pump at the difference frequency of two survivors has the leading matrix
    element ``g_a g_b / (Delta_a Delta_b)`` in the source model, not the gain.
    Survivor Lamb-shift modulation is omitted. An undefined gain, where an
    eliminated state with a nonzero path product is degenerate with a
    survivor, raises an error, and so does a pump whose element
    ``<1_a 0_b|B|0_a 1_b>``, as the reduced chip applies it, differs from the
    edge's element ``u_ab`` that the gain was normalized by, and a pump label
    that already
    names a line or a signal-chain entry of the source equipment. The
    conversion checks a gain that is a number, and passes on NaN for an
    undefined traced gain, as under ``jax.jit``, and for a nonzero traced gain
    whose pump lacks the element ``u_ab``. PHYSICS.md §11.2 lists the
    limits of the conversion.
    """
    from quchip.control.drive import ParametricDrive
    from quchip.control.signal import Crosstalk, Gain

    assert ctx.edges  # guaranteed by result_kind == "edge"
    # A generated pump label must not already name a line or a signal of the source equipment.
    equipment = ctx.chip.control_equipment
    reserved = {source.label for source in equipment.lines} | {
        label for transform in equipment.signal_chain for label in transform.referenced_lines()}
    lines: list[Any] = []
    copies: list[Any] = []
    gains: list[Any] = []
    pump_labels: list[str] = []
    for position, ((label_a, label_b), entry) in enumerate(ctx.edges.items()):
        edge = ctx.reduced_chip.coupling(entry["coupling"])
        gain = entry["dJ_domega_c"]
        if not contains_tracer(gain) and not np.isfinite(complex(gain)):
            raise EliminationError(
                f"Flux line '{line.label}' cannot become a pump of edge '{entry['coupling']}': its gain "
                f"dJ_domega_c is {complex(gain).real}, since an eliminated state that couples '{label_a}' to "
                f"'{label_b}' is degenerate with one of them. Detune the coupler, or unwire the line first "
                f"(chip.unwire('{line.label}'))."
            )
        pump_label = line.label if position == 0 else f"{line.label}_{label_a}_{label_b}"
        if position > 0 and pump_label in reserved:
            raise EliminationError(
                f"Flux line '{line.label}' cannot become a pump of edge '{entry['coupling']}': the pump's label "
                f"'{pump_label}' already names a line or a signal-chain entry of the source chip. Rename that "
                f"entry, or unwire the line first (chip.unwire('{line.label}'))."
            )
        pump = ParametricDrive(edge, label=pump_label)
        if position > 0:
            copies.append(Crosstalk(line.label, pump_label, beta=1.0))
        lines.append(pump)
        gains.append(Gain(pump_label, gain))
        pump_labels.append(f"'{entry['coupling']}'")
    note = (
        f"drive '{line.label}': FluxDrive('{ctx.mode_label}') → ParametricDrive on "
        f"{', '.join(pump_labels)}. Each Gain uses the quasistatic second-order exchange derivative. "
        "The frequency shift and modulation frequency must both be small compared with the detunings. "
        "The pump omits modulation of the survivors' Lamb shifts."
    )

    def check(reduced_chip: Any) -> None:
        _require_exchange_element(line.label, list(zip(lines, gains)), reduced_chip)

    return RetargetResult(lines=tuple(lines), transforms=tuple(copies + gains), note=note, check=check)


def _require_exchange_element(label: str, pumps: list[tuple[Any, Any]], reduced_chip: Any) -> None:
    """Raise, or set a NaN gain, when a pump that *reduced_chip* applies lacks the exchange element of its gain.

    Each pump comes with its ``Gain``. The operator that the reduced chip
    applies for a unit pump signal, under its approximation and in its retained
    coordinates, must have the element ``<1_a 0_b|B|0_a 1_b>`` of the emitted
    edge per unit strength, ``u_ab``, to a relative 1e-9. A gain that is a
    number and zero needs no element. A comparison that is a number raises on a
    mismatch. A traced comparison sets a nonzero gain to NaN on a mismatch, as
    an undefined traced gain is.
    """
    from quchip.engine.assembly import drive_bands, resolve_system
    from quchip.transformations.eliminate_device import _unit_exchange_element

    backend = array_kernel()
    bases = resolve_system(reduced_chip, backend).bases
    approximation = reduced_chip.approximation
    for pump, gain in pumps:
        if not contains_tracer(gain.factor) and complex(gain.factor) == 0:
            continue
        edge = reduced_chip.coupling(pump.target_label)
        element = sum((_exchange_element(record.devices, backend.to_array(operator), edge, bases)
                       for record, operator, *_ in drive_bands(
                           reduced_chip, pump, edge, bases, (), backend, approximation, embed=False)), 0.0)
        unit = _unit_exchange_element(edge, bases, backend)
        xp = concrete_array_module(element, unit, gain.factor)
        # The pump that the reduced chip applies has the element <1_a 0_b|B|0_a 1_b> that the gain was computed for.
        holds = xp.abs(element - unit) <= 1e-9 * xp.abs(unit)
        if contains_tracer(holds):
            gain.factor = xp.where(holds | (gain.factor == 0), gain.factor, xp.nan)
        elif not holds:
            raise EliminationError(
                f"Flux line '{label}' cannot become a pump of edge '{edge.label}': the pump that the reduced chip "
                f"applies under {approximation!r} lacks the exchange element of the edge that its gain moves. "
                f"Keep the exchange bands in keep_bands, unwire the line first (chip.unwire('{label}')), or keep "
                f"the coupler."
            )


def _exchange_element(devices: tuple[str, ...], matrix: Any, edge: Any, bases: Any) -> Any:
    """Return ``<1_a 0_b|B|0_a 1_b>`` of a band operator on *devices*, with every other device in its ground state."""
    states = [(bases[device].energy_state(1 if device == edge.device_a_label else 0),
               bases[device].energy_state(1 if device == edge.device_b_label else 0)) for device in devices]
    xp = concrete_array_module(matrix, states)
    bra, ket = xp.ones(1, dtype=complex), xp.ones(1, dtype=complex)
    for row, column in states:
        bra, ket = xp.kron(bra, xp.asarray(row)), xp.kron(ket, xp.asarray(column))
    return bra.conj() @ xp.asarray(matrix) @ ket


def _band_keys(bands: Any) -> list[tuple[Any, ...]]:
    """Return the devices, charges, term and authored charge of each band that ``drive_bands`` returns."""
    return [(record.devices, record.charges, term, charge) for record, _, term, charge in bands]


def _shifts_level_k_by_k(chip: Any, line: Any, device: Any) -> bool:
    """Return whether the operator of *line* on *device* is ``N + beta I`` in the device's energy basis.

    ``N`` is the level operator of the device, ``diag(0, 1, ..., d-1)`` in its
    energy basis, and ``beta`` is any real number, so the line shifts
    ``E_k - E_0`` by ``k`` times its signal, as the gain assumes. The operator is read
    from *chip* after its earlier coordinate maps, as a solve of *chip* applies
    it. The comparison with ``N`` includes identities on any spectators of the map. The line
    also needs one authored band of charge zero, which the approximation of
    *chip* keeps, so that its whole signal multiplies the whole operator. An
    authored operator with charge bands that an earlier map turns into ``N``
    is refused also under ``Exact()``, which would apply it in full. A device without
    a flux operator, an operator that acts beyond the device, and a traced
    operator or level operator give False.
    """
    from quchip.approximations import Exact
    from quchip.engine.assembly import drive_bands, resolve_system
    from quchip.engine.bands import canonical_to_coo

    label = device.label
    if not isinstance(device, FluxCoupled):
        return False
    backend = array_kernel()
    bases = resolve_system(chip, backend).bases
    # Exact() keeps every band, so the sum is the whole operator of the line.
    bands = drive_bands(chip, line, device, bases, (), backend, Exact(), embed=False)
    applied = drive_bands(chip, line, device, bases, (), backend, chip.approximation, embed=False)
    # One authored band of charge zero takes the whole signal under every approximation.
    if not bands or {(term, charge) for *_, term, charge in bands} != {(bands[0][2], 0)}:
        return False
    labels = bands[0][0].devices
    if (_band_keys(applied) != _band_keys(bands) or label not in labels
            or any(record.devices != labels for record, *_ in bands)):
        return False
    with jax.ensure_compile_time_eval():
        operator = backend.linear_combination([(1., op) for _, op, _, _ in bands])
        stored = backend.to_canonical_operator(operator)
        transform = bases[label].energy_to_solver()
    if contains_tracer((stored.values, transform)):
        return False
    # Compare the whole support in solver coordinates. A map can include
    # spectators on either side even when only the coupler responds.
    dims = tuple(bases[name].resolved_dim for name in labels)
    axis = labels.index(label)
    left, right = prod(dims[:axis]), prod(dims[axis + 1:])
    levels = np.arange(dims[axis], dtype=float)
    rows, cols, entries = canonical_to_coo(stored)
    diagonal = np.asarray(stored.diagonal())
    off = rows != cols
    off_diagonal = np.asarray(entries)[off]
    expected_diagonal = levels
    if transform is not None:
        vectors = np.asarray(transform)
        local = (vectors * levels) @ vectors.conj().T
        expected_diagonal = local.diagonal().copy()
        np.fill_diagonal(local, 0.)
        expected = sparse.kron(sparse.eye(left), sparse.kron(local, sparse.eye(right), format="csr"), format="csr")
        actual = sparse.csr_matrix((off_diagonal, (rows[off], cols[off])), shape=stored.shape)
        off_diagonal = (actual - expected).data
    # Remove a large real identity offset before subtracting order-one spacings.
    residual = diagonal - diagonal[0].real - np.tile(np.repeat(expected_diagonal, right), left)
    residual -= np.mean(residual.real)
    scale = np.sqrt(left * right) * np.linalg.norm(levels - np.mean(levels))
    return bool(np.hypot(np.linalg.norm(residual), np.linalg.norm(off_diagonal)) <= 1e-12 * scale)


def retarget_rule(line: Any, target: Any, result_kind: str, chip: Any) -> Any | None:
    """Return the converter of *line* on the eliminated *target* of *chip*, or None.

    The converter is called as ``rule(line, ctx)`` and returns a ``RetargetResult``.

    A ``FluxDrive`` converts only when it shifts ``E_k - E_0`` of the target by
    ``k`` times its signal, the modulation that its gain assumes. A subclass of
    ``FluxDrive`` has no rule, since it can change the signal or its operator.
    """
    if (type(line) is FluxDrive and isinstance(target, BaseDevice) and result_kind == "edge"
            and _shifts_level_k_by_k(chip, line, target)):
        return _flux_edge_pump_rule
    return None
