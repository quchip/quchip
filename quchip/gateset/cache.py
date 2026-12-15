"""Gate propagators that are reused at any start time and virtual-Z frame.

For linear, time-invariant signal chains, each pulse of a native is resolved
alone in the lab frame to find its delivered terms and their time windows.
Otherwise a pulse can influence another, so the gate set resolves the whole
program and solves a circuit in one piece. A native splits into pieces where no
delivered window is open. A piece is covariant when the conditions below hold,
and then its propagator at start time ``τ`` and frame offset ``F`` follows
from the template without a new solve:

.. math::

    U(\\tau + t_1, \\tau + t_0) = C\\, U(t_1, t_0)\\, C^\\dagger,
    \\qquad C = e^{i(F - 2\\pi f_c \\tau) N},

with ``N`` the total excitation number and ``f_c`` the piece's carrier
``freq``. The start-referenced ``detuning`` does not enter. The conditions are
structural:

1. every static term has N-charge 0 and every collapse operator one N-charge
   (checked once for the chip);
2. the chip has no time-dependent terms of its own, and every transform of its
   signal chain sets ``linear_time_invariant``, as the built-in delays,
   gains, and crosstalk do;
3. every carrier pulse of the piece has the same ``freq`` ``f_c`` and frame;
4. every delivered term of a pulse has one N-charge q. A term of a carrier
   pulse turns by ``exp(iqθ)`` when the pulse phase turns by θ, and a term of
   a baseband pulse in a carrier piece has charge 0;
5. the pulse's drive builds its signal with the shared ``signal()``, and
   every term is built from the pulse's envelope, carriers, and the standard
   signal algebra, with no coefficient of absolute time.

Condition 2 lets each pulse be resolved alone: the delivered field of a piece
is the sum of its pulses' delivered fields, and each moves with its pulse.
Under conditions 2, 3, and 5, a carrier pulse that starts ``τ`` later gives
the field of the same pulse with its phase turned by ``-2π f_c τ``, shifted
by ``τ``, so condition 4 also covers the start time.

The gate set proves condition 4 on the structure of each delivered coefficient.
It resolves a carrier pulse a second time with a stand-in for its phase that
has no arithmetic, comparison, hash, conversion, or truth value, so the
resolution can only store it. The stand-in must reach each delivered tree only
as the angle of a polar scale, and the tree must equal the first resolution
everywhere else. Such a polar scale carries phase harmonic 1, and the node
types combine harmonics: a sum takes their union, a product adds them, a
conjugate negates them, a real or imaginary part takes both signs, and an
integer power adds them that many times. A term passes when its only harmonic
is its charge, so the result holds for every phase, amplitude, and envelope. A
resolution that computes with the phase, for example one that folds ``cos θ``
into a scale factor, fails the term. Signal bands cannot show the harmonic: at
zero delivered frequency both sidebands of a pulse fall on one band.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from functools import reduce
from typing import Any

import jax.tree_util as jtu
import numpy as np

from quchip.algebra.canonical import CanonicalOperator
from quchip.control.drive import BaseDrive
from quchip.control.ops import DriveOp
from quchip.declarative import signals
from quchip.declarative.signals import signal_children, signal_window_bounds
from quchip.results.propagator import solver_levels
from quchip.utils.jax_utils import concrete_array_module, contains_tracer

_CHARGE_ATOL = 1e-12
_PULSE_LOCAL_NODES = (signals.Constant, signals.EnvelopeRef, signals.Carrier, signals.Window, signals.Shift,
                      signals.Scale, signals.PolarScale, signals.Add, signals.Multiply, signals.Conjugate,
                      signals.RealPart, signals.ImagPart, signals.SignalPower)


def _dense(term_operator: Any) -> Any:
    dense = term_operator.to_dense()
    return concrete_array_module(dense).asarray(dense)


def _charges(rows: np.ndarray, cols: np.ndarray, values: np.ndarray, total: np.ndarray) -> frozenset[int]:
    """Return the N-charges, row minus column, of the entries above the amplitude threshold."""
    magnitude = np.abs(values)
    kept = magnitude > _CHARGE_ATOL * max(1.0, float(magnitude.max(initial=0.0)))
    return frozenset((total[rows[kept]] - total[cols[kept]]).tolist())


def _dense_entries(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, cols = np.nonzero(matrix)
    return rows, cols, matrix[rows, cols]


def _entries(operator: CanonicalOperator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return one sum per stored coordinate, so cancellation precedes the charge threshold."""
    values = np.asarray(operator.values)
    if operator.layout == "dense":
        return _dense_entries(values)
    size = operator.shape[0]
    if operator.layout == "csr":
        rows = np.repeat(np.arange(size), np.diff(np.asarray(operator.indptr)))
        cols = np.asarray(operator.indices)
        keys = rows * size + cols
        if np.all(keys[1:] > keys[:-1]):
            return rows, cols, values
        unique, targets = np.unique(keys, return_inverse=True)
        sums = np.zeros(len(unique), dtype=complex)
        np.add.at(sums, targets, values)
        return unique // size, unique % size, sums
    offsets = np.asarray(operator.offsets)
    grid = np.broadcast_to(np.arange(operator.shape[1]), values.shape)
    row_grid = grid - offsets[:, None]
    valid = (row_grid >= 0) & (row_grid < size)
    if operator.support is not None:
        valid &= operator.support
    return row_grid[valid], grid[valid], values[valid]


def _foreign_node(signal: Any) -> str:
    """Return the name of a node that is not pulse-local, or ``""``."""
    if not isinstance(signal, _PULSE_LOCAL_NODES):
        return type(signal).__name__
    for child in signal_children(signal):
        name = _foreign_node(child)
        if name:
            return name
    return ""


def model_check(problem: Any) -> str:
    """Return why the chip's own terms break placement reuse, or ``""``."""
    engine_result = problem.engine_result
    total = solver_levels(engine_result).sum(axis=1)
    for term in engine_result.static_terms:
        if _charges(*_entries(term.operator), total) - {0}:
            return "a static term changes the excitation number (no RWA)"
    for term in engine_result.collapse_terms:
        if len(_charges(*_entries(term.operator), total)) > 1:
            return f"collapse operator {term.source}.{term.channel} mixes excitation numbers"
    return ""


def _reached(matrix: np.ndarray | CanonicalOperator, levels: np.ndarray) -> np.ndarray:
    """Return a mask of the devices on which a term does not act as the identity.

    A term acts as the identity on a device when it keeps the device's level
    and each of its elements is the same for every level of the device that
    the basis holds.
    """
    if isinstance(matrix, CanonicalOperator) and matrix.layout == "dense":
        matrix = np.asarray(matrix.values)
    if isinstance(matrix, CanonicalOperator):
        rows, cols, values = _entries(matrix)
        stored = dict(zip(zip(rows, cols), values))
    else:
        dense = matrix
        rows, cols, values = _dense_entries(dense)
        stored = None
    magnitude = np.abs(values)
    tolerance = _CHARGE_ATOL * max(1.0, float(magnitude.max(initial=0.0)))
    keep = magnitude > tolerance
    rows, cols, values = rows[keep], cols[keep], values[keep]
    reached = np.any(levels[rows] != levels[cols], axis=0)
    index = {state: i for i, state in enumerate(map(tuple, levels.tolist()))}
    for device in np.flatnonzero(~reached):
        for row, col, value in zip(rows, cols, values):
            row_state, col_state = list(levels[row]), list(levels[col])
            for level in range(int(levels[:, device].max()) + 1):
                row_state[device] = col_state[device] = level
                i, j = index.get(tuple(row_state)), index.get(tuple(col_state))
                if i is not None and j is not None:
                    other = stored.get((i, j), 0.) if stored is not None else dense[i, j]
                    if abs(other - value) > tolerance:
                        reached[device] = True
                        break
            if reached[device]:
                break
    return reached


def signal_check(chip: Any) -> str:
    """Return why the chip's signal chain breaks placement reuse, or ``""``."""
    equipment = chip.control_equipment
    for transform in () if equipment is None else equipment.signal_chain:
        if not getattr(transform, "linear_time_invariant", False):
            return f"the signal transform {type(transform).__name__} does not set linear_time_invariant"
    return ""


def signal_override(chip: Any, ops: list[Any]) -> str:
    """Name the first drive class that builds its own signal among the scheduled pulses."""
    equipment = chip.control_equipment
    for drive in () if equipment is None else equipment.lines:
        if type(drive).signal is not BaseDrive.signal and any(
                isinstance(op, DriveOp) and op.drive_label == drive.label for op in ops):
            return type(drive).__name__
    return ""


@dataclass(frozen=True)
class DeliveredTerm:
    """One delivered term of a pulse: N-charges, a foreign signal node, the devices on which it does not act as
    the identity, and whether its structure proves that it turns by ``exp(iqθ)`` when the phase of its carrier
    pulse turns by θ (always true for a baseband pulse, which has no carrier phase)."""

    charges: frozenset[int]
    foreign: str
    devices: frozenset[str] = frozenset()
    follows_phase: bool = True


@dataclass(frozen=True)
class Delivered:
    """The delivered terms of one pulse, the hull of their windows (``None`` when nothing is delivered), and the
    class of the pulse's drive when that class builds the signal with its own ``signal()`` (else ``""``)."""

    support: tuple[float, float] | None
    terms: tuple[DeliveredTerm, ...]
    own_signal: str = ""


class _Phase:
    """A stand-in for a pulse phase. It has no arithmetic, comparison, hash, conversion, or truth value, so a
    resolution can only store it."""

    __slots__ = ()
    __hash__ = None  # type: ignore[assignment]

    def __eq__(self, other: object) -> bool:
        raise TypeError("the phase stand-in of a gate-set check has no value to compare")

    def __ne__(self, other: object) -> bool:
        raise TypeError("the phase stand-in of a gate-set check has no value to compare")

    def __bool__(self) -> bool:
        raise TypeError("the phase stand-in of a gate-set check has no truth value")

    def __repr__(self) -> str:
        return "<pulse phase>"


def _lowered(chip: Any, op: Any) -> Any:
    from quchip.dynamics.problem import build_solve_problem

    stop = float(op.start_time) + float(op.envelope.duration)
    return build_solve_problem(chip, [op], np.array([0.0, max(stop, 1.0)]), states="final", frame="lab",
                               dissipation=False, _product_space=True).engine_result


def program_windows(chip: Any, ops: list[Any], lab: Any, *, reached: set[str] | None = None
                    ) -> list[tuple[tuple[str, float, float], ...]]:
    """Resolve the whole signal map and collect the delivered windows of each scheduled pulse.

    A transform can route one pulse according to the presence of another.
    Keep the source indices from the same template that builds the fields.
    """
    from quchip.engine.assembly import compile_hamiltonian_template, instantiate_engine_result

    template = compile_hamiltonian_template(chip, ops, resolved_frame=lab.resolved_frame, _base_result=lab)
    result = instantiate_engine_result(template, ops, chip)
    drives = [i for i, op in enumerate(ops) if isinstance(op, DriveOp)]
    origins = [(drives[term.delivered_key[1]], term.delivered_key[0]) for term in template.drive_terms]
    # Each coherent input contributes a lowering and a raising term per output channel.
    origins.extend((pair.operation_index, pair.exposure) for pair in template.coherent_terms for _ in range(2))
    windows: list[set[tuple[str, float, float]]] = [set() for _ in ops]
    if reached is not None:
        labels = np.array([device.label for device in chip.devices])
        levels = solver_levels(result)
    for (index, line), term in zip(origins, result.applied_hamiltonian.dynamic_terms, strict=True):
        bounds = signal_window_bounds(term.time_dependence.signal)
        if not bounds or contains_tracer(bounds) or not np.isfinite(bounds).all():
            raise ValueError(f"The gate set needs a concrete time window for the delivered field on {line!r}.")
        windows[index].update((line, float(lo), float(hi)) for lo, hi in bounds)
        if reached is not None:
            reached.update(labels[_reached(term.operator, levels)].tolist())
    return [tuple(sorted(fields)) for fields in windows]


def _probed(chip: Any, op: Any) -> list[tuple[np.ndarray, Any]]:
    """Resolve a pulse with the phase stand-in and return each term's operator and signal, or an empty list when
    the resolution computes with the phase."""
    try:
        terms = _lowered(chip, replace(op, phase_offset=_Phase())).dynamic_terms
        return [(_dense(term.operator), term.time_dependence.signal) for term in terms]
    except Exception:  # any use of the stand-in other than storage
        return []


def _holds_phase(value: Any) -> bool:
    """Whether a node field holds the phase stand-in among its leaves."""
    return any(isinstance(leaf, _Phase) or (isinstance(leaf, np.ndarray) and leaf.dtype == object
                                            and any(isinstance(item, _Phase) for item in leaf.flat))
               for leaf in jtu.tree_leaves(value))


def _same(before: Any, after: Any) -> bool:
    """Whether two node fields hold the same values, compared by pytree leaves since the engine rebuilds envelopes."""
    if before is after:
        return True
    left, left_tree = jtu.tree_flatten(before)
    right, right_tree = jtu.tree_flatten(after)
    # PyTreeDef compares by value at runtime; jax's stubs give mypy no signature for it.
    same_tree = left_tree == right_tree  # type: ignore[operator]
    # A traced leaf has no value while tracing, so it matches only itself.
    return same_tree and all(
        a is b if contains_tracer(a) or contains_tracer(b) else np.array_equal(np.asarray(a), np.asarray(b))
        for a, b in zip(left, right))


def _harmonics(signal: Any, probed: Any, phase: Any) -> frozenset[int] | None:
    """Return the harmonics of the pulse phase in a delivered signal, or ``None`` when its structure does not
    prove them. ``probed`` is the same signal resolved with the phase stand-in, which may appear only as the angle
    of a polar scale. Every other field must equal its value in ``signal``, and that angle must equal ``phase``.
    """
    if type(signal) is not type(probed) or not isinstance(signal, _PULSE_LOCAL_NODES):
        return None
    children = getattr(type(signal), "_signal_child_fields", ())
    own = 0
    for item in fields(signal):
        if item.name in children:
            continue
        value, stand_in = getattr(signal, item.name), getattr(probed, item.name)
        if isinstance(signal, signals.PolarScale) and item.name == "theta" and isinstance(stand_in, _Phase):
            if not _same(value, phase):
                return None
            own = 1
        elif _holds_phase(stand_in) or not _same(value, stand_in):
            return None
    pairs = list(zip(signal_children(signal), signal_children(probed)))
    if len(pairs) != len(signal_children(signal)) or len(pairs) != len(signal_children(probed)):
        return None
    parts = [_harmonics(a, b, phase) for a, b in pairs]
    if any(part is None for part in parts):
        return None
    sets: list[frozenset[int]] = [part for part in parts if part is not None]

    def plus(left: frozenset[int], right: frozenset[int]) -> frozenset[int]:
        return frozenset(a + b for a in left for b in right)

    if isinstance(signal, signals.Add):
        combined = frozenset().union(*sets)
    elif isinstance(signal, signals.Multiply):
        combined = reduce(plus, sets, frozenset({0}))
    elif isinstance(signal, signals.Conjugate):
        combined = frozenset(-h for h in sets[0])
    elif isinstance(signal, (signals.RealPart, signals.ImagPart)):
        combined = sets[0] | frozenset(-h for h in sets[0])
    elif isinstance(signal, signals.SignalPower):
        exponent = float(signal.exponent)
        if sets[0] == frozenset({0}):
            combined = sets[0]
        elif exponent.is_integer() and exponent >= 0:
            combined = reduce(plus, [sets[0]] * int(exponent), frozenset({0}))
        else:
            return None
    else:
        combined = sets[0] if sets else frozenset({0})
    return frozenset(h + own for h in combined)


def lower_pulse(chip: Any, op: Any) -> Delivered:
    """Resolve one scheduled op alone and return its delivered terms.

    A carrier pulse is resolved a second time with a stand-in for its phase,
    which shows the phase harmonics of each term. Charges, windows, and
    harmonics depend on the pulse's structure, not on its amplitude or phase.
    """
    engine_result = _lowered(chip, op)
    levels = solver_levels(engine_result)
    total = levels.sum(axis=1)
    labels = np.array([device.label for device in chip.devices])
    probed = _probed(chip, op) if isinstance(op, DriveOp) and op.freq is not None else None
    windows: list[tuple[float, float]] = []
    terms = []
    for position, term in enumerate(engine_result.dynamic_terms):
        signal = term.time_dependence.signal
        bounds = signal_window_bounds(signal)
        if not bounds:
            raise ValueError(f"A delivered field of the pulse on {op.drive_label!r} at {float(op.start_time):g} ns "
                             "has no time window, so the gate set cannot bound the gate.")
        windows.extend((float(lo), float(hi)) for lo, hi in bounds)
        matrix = _dense(term.operator)
        charges = _charges(*_dense_entries(matrix), total)
        follows = True
        if probed is not None:
            harmonics = None
            if len(probed) == len(engine_result.dynamic_terms) and np.array_equal(probed[position][0], matrix):
                harmonics = _harmonics(signal, probed[position][1], op.phase_offset)
            follows = harmonics is not None and len(charges) <= 1 and harmonics <= {next(iter(charges), 0)}
        terms.append(DeliveredTerm(charges, _foreign_node(signal), frozenset(labels[_reached(matrix, levels)].tolist()),
                                   follows))
    support = (min(lo for lo, _ in windows), max(hi for _, hi in windows)) if windows else None
    return Delivered(support, tuple(terms), signal_override(chip, [op]))


@dataclass(frozen=True)
class Piece:
    """A time-disjoint part of a native gate.

    The span from ``start`` to ``stop`` is in ns, relative to the gate start.
    ``carrier`` is the common carrier ``freq`` in GHz, or ``None`` for baseband
    pulses only. ``reason`` says why reuse is not exact, or is ``""``. ``matrix``
    is the lab-frame template propagator over the span, in solver coordinates.
    """

    start: float
    stop: float
    carrier: float | None
    frame: str | None
    covariant: bool
    reason: str
    matrix: np.ndarray = field(repr=False)


def split_pieces(supports: list[tuple[float, float] | None]) -> list[tuple[float, float, list[int]]]:
    """Group pulses into time-disjoint pieces by their delivered spans, and touching spans stay apart."""
    spans = sorted((lo, hi, index) for index, span in enumerate(supports) if span is not None
                   for lo, hi in [span])
    pieces: list[tuple[float, float, list[int]]] = []
    for start, stop, index in spans:
        if pieces and start < pieces[-1][1] - 1e-12:
            last = pieces[-1]
            pieces[-1] = (last[0], max(last[1], stop), last[2] + [index])
        else:
            pieces.append((start, stop, [index]))
    return pieces


def covariance(ops: list[Any], delivered: list[Delivered], piece_indices: list[int],
               model_reason: str = "") -> tuple[bool, str, float | None, str | None]:
    """Check the structural conditions for one piece.

    Returns ``(covariant, reason, carrier, frame)``.
    """
    if model_reason:
        return False, model_reason, None, None
    piece_ops = [ops[i] for i in piece_indices]
    if any(not isinstance(op, DriveOp) for op in piece_ops):
        return False, "the piece holds an operation that is not a drive pulse", None, None
    carriers = {float(op.freq) for op in piece_ops if op.freq is not None}
    frames = {op.frame for op in piece_ops if op.freq is not None}
    if len(carriers) > 1:
        return False, f"pulses use {len(carriers)} carriers", None, None
    if len(frames) > 1:
        return False, f"carrier pulses use {len(frames)} frames", None, None
    carrier = next(iter(carriers)) if carriers else None
    frame = next(iter(frames)) if frames else None
    for index in piece_indices:
        op = ops[index]
        owner = delivered[index].own_signal
        if owner:
            return False, (f"the drive {op.drive_label!r} builds its signal with {owner}.signal(), so the gate set "
                           "cannot follow how its field moves with the start time"), carrier, frame
        for term in delivered[index].terms:
            if term.foreign:
                return False, f"a term of the pulse on {op.drive_label!r} uses {term.foreign}", carrier, frame
            if len(term.charges) > 1:
                return False, "a drive term mixes excitation numbers (no RWA)", carrier, frame
            charge = next(iter(term.charges)) if term.charges else 0
            # The placement conjugation turns every charge-q term at the piece's carrier, baseband pulses included.
            if op.freq is None and carrier is not None and charge != 0:
                return False, (f"a baseband term of the pulse on {op.drive_label!r} has charge {charge}, but the "
                               "piece has a carrier pulse, so only charge 0 keeps reuse"), carrier, frame
            if not term.follows_phase:
                how = "stays the same" if charge == 0 else f"turns by exp({charge}iθ)"
                return False, (f"the gate set cannot show that a charge-{charge} term of the pulse on "
                               f"{op.drive_label!r} {how} when the pulse phase turns by θ"), carrier, frame
    return True, "", carrier, frame


@dataclass
class GatePropagator:
    """Cached propagator of one calibrated native.

    ``duration`` is the span in ns from the gate start to the end of its defined
    window or of its last delivered field, whichever is later. ``pieces`` are in
    time order, and ``defect`` is the largest unitarity defect of their
    propagators.
    """

    duration: float
    pieces: list[Piece]
    defect: float
    _can_shift: bool = field(init=False, default=True, repr=False)

    @property
    def covariant(self) -> bool:
        return self._can_shift and all(piece.covariant for piece in self.pieces)

    def placed(self, start: float, offsets: dict[str, float], total: np.ndarray, idle: "Idle") -> np.ndarray:
        """Return the lab-frame propagator over ``[start, start + duration]``.

        ``start`` is in ns. ``offsets`` holds the accumulated virtual-Z angle of each
        frame at the gate start, and ``total`` the total excitation number of each
        solver coordinate.
        """
        if not self.covariant:
            raise ValueError("A non-covariant gate needs a solve for each placement.")
        result = np.eye(total.size, dtype=complex)
        cursor = 0.0
        for piece in self.pieces:
            if piece.start > cursor:
                result = idle(piece.start - cursor) @ result
            angle = offsets.get(piece.frame, 0.0) if piece.frame is not None else 0.0
            if piece.carrier is not None:
                angle = angle - 2 * np.pi * piece.carrier * start
            phases = concrete_array_module(angle).exp(1j * angle * total)
            result = (phases[:, None] * piece.matrix * phases.conj()[None, :]) @ result
            cursor = piece.stop
        if self.duration > cursor:
            result = idle(self.duration - cursor) @ result
        return result


class Idle:
    """Free evolution ``exp(-i H0 Δt)`` of the static lab Hamiltonian in solver coordinates."""

    def __init__(self, problem: Any) -> None:
        engine_result = problem.engine_result
        hamiltonian = sum(term.coefficient * _dense(term.operator) for term in engine_result.static_terms)
        # A chip with traced values gives a traced Hamiltonian, which JAX diagonalizes.
        xp = concrete_array_module(hamiltonian)
        hamiltonian = xp.asarray(hamiltonian, dtype=complex)
        self.frequencies, self.vectors = xp.linalg.eigh(0.5 * (hamiltonian + hamiltonian.conj().T))
        self._xp = xp
        self._cache: dict[float, Any] = {}

    def __call__(self, interval: float) -> Any:
        key = round(float(interval), 12)
        if key not in self._cache:
            phases = self._xp.exp(-1j * self.frequencies * key)
            self._cache[key] = (self.vectors * phases[None, :]) @ self.vectors.conj().T
        return self._cache[key]
