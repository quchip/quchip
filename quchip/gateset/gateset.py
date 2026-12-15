"""Gate sets: calibrated natives, virtual RZ, decomposition rules, and circuits."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import sys
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import prod
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from quchip.gateset.cache import (Delivered, GatePropagator, Idle, Piece, covariance, lower_pulse, model_check,
                                  program_windows, signal_check, signal_override, split_pieces)
from quchip.gateset.calibration import GateCalibration, fit_block, report
from quchip.gateset.ideals import IDEALS, canonical_name, embed, ideal_unitary, rule_table
from quchip.gateset.native import NativeGate, bind_pulses
from quchip.gateset.blocks import ComputationalBlock, computational_states, project_computational, solver_embedding
from quchip.results.propagator import average_fidelity, solver_levels
from quchip.utils.jax_utils import concrete_array_module, contains_tracer, outside_trace, squared_magnitude, staging
from quchip.utils.labeling import resolve_label
from quchip.utils.stack import user_stacklevel
from quchip.utils.warning_categories import AutoChoiceWarning

if TYPE_CHECKING:
    from quchip.chip.chip import Chip
    from quchip.control.sequence import QuantumSequence

#: QuTiP settings of gate-set solves (section "Solver settings" of the gate-set guide).
DEFAULT_OPTIONS = {"method": "vern9", "atol": 1e-10, "rtol": 1e-8, "nsteps": 10**7}
#: Tolerances of the dynamiqs ``Dopri8`` method in gate-set solves.
DYNAMIQS_TOLERANCES = {"atol": 1e-12, "rtol": 1e-10, "max_steps": 10**7}


def _default_solver_options(backend: Any) -> dict[str, Any]:
    """Return the default gate-set solver settings in the form of the backend that solves."""
    import sys

    from quchip.backend import coerce_backend

    resolved = coerce_backend(backend)
    module = sys.modules.get("quchip.backend.dynamiqs")
    if module is not None and isinstance(resolved, module.DynamiqsBackend):
        import dynamiqs as dq

        return {"method": dq.method.Dopri8(**DYNAMIQS_TOLERANCES)}
    return dict(DEFAULT_OPTIONS)

#: Full product spaces up to this size skip the automatic excitation cutoff.
AUTO_CUTOFF_DIMENSION = 64


def _defect(propagator: Any) -> float:
    defect = propagator.unitarity_defect
    return 0.0 if defect is None else float(defect)


def _cutoff_change(left: Sequence[Any], right: Sequence[Any], ideal: np.ndarray) -> float:
    """Largest change of the entries, the leakage and the average gate fidelity between two lists of blocks."""
    change = 0.0
    for before, after in zip(left, right):
        change = max(change, float(np.abs(np.asarray(before.matrix) - np.asarray(after.matrix)).max()),
                     float(np.abs(np.asarray(before.leakage) - np.asarray(after.leakage)).max()),
                     abs(float(average_fidelity(np.asarray(before.matrix), ideal))
                         - float(average_fidelity(np.asarray(after.matrix), ideal))))
    return change


def _most_at_once(windows: Sequence[tuple[float, float]]) -> int:
    """Return the largest number of ``(start, stop)`` windows open at one time."""
    return max((sum(start <= time < stop - 1e-12 for start, stop in windows) for time, _ in windows), default=0)


def _static_problem(chip: "Chip", dissipation: bool = False) -> Any:
    """Return the lab-frame problem of the chip's own terms on its product space."""
    from quchip.dynamics.problem import build_solve_problem

    return build_solve_problem(chip, [], np.array([0.0, 1.0]), states="final", frame="lab",
                               dissipation=dissipation, _product_space=True)


def _default_qubits(chip: "Chip") -> tuple[list[str], str]:
    """Return the computational devices with exactly one charge line, in chip order, and a sentence that says so."""
    from quchip.control.drive import ChargeDrive

    equipment = chip.control_equipment
    lines = [] if equipment is None else [line for line in equipment.lines if isinstance(line, ChargeDrive)]
    chosen: list[tuple[str, int]] = []
    skipped: list[tuple[str, int]] = []
    for device in chip.devices:
        if device.computational:
            count = sum(line.device_label == device.label for line in lines)
            (chosen if count == 1 else skipped).append((device.label, count))
    if not chosen:
        raise ValueError("The chip has no computational device with exactly one charge line; pass qubits=.")
    labels = [label for label, _ in chosen]
    reason = "The qubits are the computational devices with one charge line"
    if skipped:
        reason += "; it skipped " + ", ".join(f"{label} ({count} charge lines)" for label, count in skipped)
    return labels, reason + "."


# Longest automatic CR, in ns, of a pair that standard() takes without pairs=.
_PAIR_LIMIT = 5000.0


def _shorter_cr(
    chip: "Chip", first: str, second: str, *, echo: bool,
) -> tuple[tuple[str, str] | None, Any, list[str]]:
    """Return the direction of the shorter automatic CR between two qubits, its plan, and the refusals."""
    from quchip.gateset.builtins import _charge_line, _cr_plan, _CRRefusal

    found, refusals = {}, []
    for control, target in ((first, second), (second, first)):
        try:
            with warnings.catch_warnings():
                # The CR that the gate set builds warns for itself, so the direction left out stays quiet.
                warnings.simplefilter("ignore")
                found[(control, target)] = _cr_plan(
                    chip, control, target, _charge_line(chip, control, None), _charge_line(chip, target, None),
                    echo=echo, edge=None, sigmas=2.5, duration=None)
        except _CRRefusal as refusal:
            refusals.append(str(refusal) if str(refusal).endswith(".") else f"{refusal}.")
    if not found:
        return None, None, refusals
    # The shorter automatic CR, and on a tie the control with the higher dressed frequency.
    best = min(found, key=lambda pair: (found[pair].duration, -float(chip.freq(pair[0]))))
    return best, found[best], refusals


def _without_couplings(chip: "Chip", devices: set[str]) -> "Chip":
    """Return a copy of the chip without the couplings and effective terms that touch any of the devices."""
    from quchip.chip.partition import sub_chip
    from quchip.control.drive import CouplingDrive
    from quchip.control.equipment import ControlEquipment

    copies = [device.copy() for device in chip.devices]
    device_map = {device.label: device for device in copies}
    kept = [coupling.copy(device_map) for coupling in chip.couplings
            if not {coupling.device_a_label, coupling.device_b_label} & devices]
    copy = sub_chip(chip, copies, kept, label=chip.label,
                    port_network=None if chip.port_network is None else chip.port_network.copy(),
                    effective_terms=[terms for terms in chip.effective_terms if not set(terms.labels) & devices])
    equipment = chip.control_equipment
    if equipment is not None:
        # A line that drives a coupling of the copy stays, and each signal transform keeps its part on the lines that
        # stay, such as the rows of a crosstalk matrix.
        lines = [line for line in equipment.lines
                 if not isinstance(line, CouplingDrive) or line.target_label in copy.coupling_map]
        removed = [line.label for line in equipment.lines if line not in lines]
        chain = []
        for transform in equipment.signal_chain:
            projected: Any = transform
            for label in removed:
                projected = None if projected is None else projected.without_line(label)
            if projected is not None:
                chain.append(projected)
        copy.connect(ControlEquipment(lines=lines, signal_chain=chain).copy(copy.device_map, copy.coupling_map))
    return copy


def _automatic_pairs(
    gateset: "PulseGateSet", *, echo: bool,
) -> tuple[list[tuple[str, str]], dict[tuple[str, str], Any], str]:
    """Return the CR pairs that standard() chooses, their CR plans, and a sentence that says how it chose them."""
    chip, qubits = gateset.chip, list(gateset.qubits)
    pairs: list[tuple[str, str]] = []
    plans: dict[tuple[str, str], Any] = {}
    left_out: list[str] = []
    for index, first in enumerate(qubits):
        reached = gateset._reach([first])
        for second in [label for label in qubits[index + 1:] if label in reached]:
            best, plan, refusals = _shorter_cr(chip, first, second, echo=echo)
            if best is None:
                left_out.append(f"It left out {first} and {second}. " + " ".join(refusals))
                continue
            if plan.duration > _PAIR_LIMIT:
                left_out.append(f"It left out {first} and {second}, since the shorter automatic CR, "
                                f"{best[0]}->{best[1]}, takes {plan.duration:g} ns, more than {_PAIR_LIMIT:g} ns. "
                                "Pass pairs= to add it.")
                continue
            # A weak stray coupling can open a path that avoids a third gate-set qubit while the CR still runs through
            # that qubit, so the pair must also have a CR within the limit on a copy without the couplings of the
            # other gate-set qubits.
            others = set(qubits) - {first, second}
            if any({coupling.device_a_label, coupling.device_b_label} & others for coupling in chip.couplings) or any(
                    set(terms.labels) & others for terms in chip.effective_terms):
                alone, alone_plan, alone_refusals = _shorter_cr(_without_couplings(chip, others), first, second,
                                                                echo=echo)
                if alone is None:
                    left_out.append(f"It left out {first} and {second}, since without the couplings of the other "
                                    "gate-set qubits they have no automatic CR. " + " ".join(alone_refusals)
                                    + " Pass pairs= to add it.")
                    continue
                if alone_plan.duration > _PAIR_LIMIT:
                    left_out.append(f"It left out {first} and {second}, since without the couplings of the other "
                                    f"gate-set qubits the shorter automatic CR, {alone[0]}->{alone[1]}, takes "
                                    f"{alone_plan.duration:g} ns, more than {_PAIR_LIMIT:g} ns. Pass pairs= to add it.")
                    continue
            pairs.append(best)
            plans[best] = plan
    reason = " ".join(["The pairs are the qubit pairs that a coupling path joins without passing another gate-set "
                       "qubit, each with the control that gives the shorter automatic CR.", *left_out])
    if not pairs:
        reason += " No pair gets a ZX90."
    return pairs, plans, reason


class _Unresolved(KeyError):
    """No native or rule gives an instruction."""

    def __str__(self) -> str:
        # KeyError prints its message as a repr, inside quotes.
        return str(self.args[0]) if self.args else ""


def _value(value: Any) -> Any:
    """Return a concrete number as a float and keep a traced one, so circuit angles can be traced."""
    return value if contains_tracer(value) else float(value)


def _phase_factor(angle: Any) -> Any:
    """Return ``exp(iθ)`` for a concrete or traced angle."""
    return concrete_array_module(angle).exp(1j * angle)


@dataclass
class CircuitUnitary:
    """Propagator of a circuit composed from cached gates.

    Attributes
    ----------
    full : numpy.ndarray
        Lab-frame propagator ``U(T, 0)`` in solver coordinates. For a circuit
        solved in a larger space, its block on the solver coordinates.
    computational : numpy.ndarray
        Circuit unitary on the computational states, with the virtual-Z
        frame correction ``Π_q RZ_q(-F_q)`` applied.
    leakage : numpy.ndarray
        Leakage of each computational input.
    frame_offsets : dict of str to float
        Accumulated ``vz`` angle ``F_q`` of each qubit at the end.
    duration : float
        Circuit duration in ns.
    qubits : tuple of str
        Qubit order of ``computational``.
    ideal : numpy.ndarray
        Ideal circuit unitary in the same order.
    solves : int
        Propagator solves that composition needed (overlapping or
        non-covariant gates), or 1 for a circuit solved in one piece.
    """

    full: np.ndarray
    computational: np.ndarray
    leakage: np.ndarray
    frame_offsets: dict[str, float]
    duration: float
    qubits: tuple[str, ...]
    ideal: np.ndarray
    solves: int = 0

    def fidelity(self, ideal: Any = None) -> float:
        """Return the average gate fidelity against the ideal circuit, global phase removed.

        Parameters
        ----------
        ideal : array_like, optional
            Reference unitary in the order of ``qubits``. The default is the
            ideal circuit.
        """
        target = self.ideal if ideal is None else concrete_array_module(ideal).asarray(ideal, dtype=complex)
        return _value(average_fidelity(self.computational, target))


@dataclass
class CircuitRun:
    """Result of :meth:`PulseGateSet.run`.

    Attributes
    ----------
    state : numpy.ndarray
        Final computational state, a ket or a density matrix, after the frame
        correction.
    probabilities : dict of str to float
        Population of each computational bit string.
    leakage : float
        Population outside the computational states.
    result : object
        The underlying propagator or simulation result.
    ideal : numpy.ndarray or None
        Ideal output of the circuit from the same initial state, in the order
        of :attr:`state`. The other qubits that the circuit's gates act on
        start in ``|0>``, and the output keeps its normalized part with them in
        ``|0>``, as the run reads them. None when that part is empty.
    """

    state: np.ndarray
    probabilities: dict[str, float]
    leakage: float
    result: Any = field(repr=False, default=None)
    ideal: np.ndarray | None = field(repr=False, default=None)

    def fidelity(self, target: Any = None) -> float:
        """Return the fidelity of :attr:`state` with the ideal output of the circuit or with a target state.

        A ket ψ and a pure target φ give ``|⟨φ|ψ⟩|²``, and a density matrix ρ
        gives ``⟨φ|ρ|φ⟩``. A mixed target σ gives ``(Tr √(√σ ρ √σ))²``.
        :attr:`state` is not renormalized, so leaked population counts as
        error.

        Parameters
        ----------
        target : str, tuple of bits, array_like, or qutip.Qobj, optional
            Bit string, unit-norm ket or positive semidefinite density matrix
            of trace one in the order of :attr:`state`. The default is
            :attr:`ideal`.
        """
        if target is None:
            if self.ideal is None:
                raise ValueError("This run has no ideal output, since the ideal circuit moves the qubits that the "
                                 "run does not read out of |0>. Pass a target.")
            target = self.ideal
        xp = concrete_array_module(self.state, target)
        state = xp.asarray(self.state)
        target = _register_state(target, int(round(np.log2(state.shape[0]))))
        if target.ndim == 1:
            if state.ndim == 1:
                return _value(squared_magnitude(xp.vdot(target, state)))
            return _value(xp.real(xp.vdot(target, state @ target)))
        if state.ndim == 1:
            return _value(xp.real(xp.vdot(state, target @ state)))
        # Uhlmann fidelity as the squared trace norm of √σ √ρ, with positive semidefinite roots.
        singular = xp.linalg.svd(_psd_root(target) @ _psd_root(state), compute_uv=False)
        return _value(xp.sum(singular) ** 2)


def _register_state(value: Any, n: int) -> np.ndarray:
    """Return a register ket or density matrix from a bit string, an array, a kernel object or a qutip Qobj."""
    if hasattr(value, "isket"):
        matrix = np.asarray(value.full() if hasattr(value, "full") else value)
        value = matrix.ravel() if value.isket else matrix
    if isinstance(value, (str, tuple, list)) and len(value) == n and all(str(b) in ("0", "1") for b in value):
        vector = np.zeros(2 ** n, dtype=complex)
        vector[int("".join(str(int(b)) for b in value), 2)] = 1.0
        return vector
    array = concrete_array_module(value).asarray(value, dtype=complex)
    return array[:, 0] if array.ndim == 2 and array.shape[1] == 1 else array


def _apply_gate(tensor: np.ndarray, matrix: np.ndarray, axes: Sequence[int]) -> np.ndarray:
    """Apply a gate to the qubit axes ``axes`` of a state tensor with one axis of length 2 per qubit."""
    if not axes:
        return matrix[0, 0] * tensor
    count = len(axes)
    xp = concrete_array_module(tensor, matrix)
    gate = matrix.reshape((2,) * (2 * count))
    moved = xp.tensordot(gate, tensor, axes=(list(range(count, 2 * count)), list(axes)))
    return xp.moveaxis(moved, list(range(count)), list(axes))


def _psd_root(matrix: np.ndarray) -> np.ndarray:
    """Return the positive semidefinite square root of a Hermitian matrix, with negative roundoff eigenvalues cut."""
    xp = concrete_array_module(matrix)
    values, vectors = xp.linalg.eigh((matrix + matrix.conj().T) / 2)
    return (vectors * xp.sqrt(xp.clip(values, 0.0, None))) @ vectors.conj().T




class PulseGateSet:
    """Calibrated native gates of a chip and the circuits built from them.

    Gate-set solves integrate in the rotating frame with tight tolerances and
    return lab-frame propagators, so the integration frame changes only cost
    and accuracy. Gate matrices use dressed computational states: each
    gate-set qubit in dressed level 0 or 1, every other device in dressed
    level 0, the first qubit most significant, and the phases of
    ``chip.state()``. RZ is virtual on every qubit.

    Parameters
    ----------
    chip : Chip
        Chip whose natives the gate set holds.
    qubits : sequence of str or device
        Computational qubits in matrix order.
    frame : FrameSpec, default "rotating"
        Integration frame of gate-set solves.
    options : dict, optional
        Solver options, which replace the defaults. The default is QuTiP's
        ``vern9`` at ``rtol=1e-8`` and ``atol=1e-10``, or a dynamiqs
        ``Dopri8`` method at ``rtol=1e-10`` and ``atol=1e-12``.
    backend : object or str, optional
        Backend of gate-set solves.
    space : "auto", ExcitationCutoff, or None, default "auto"
        Solver space. ``"auto"`` keeps the chip's policy when it has one.
        Otherwise it keeps the full product space up to 64 states and above
        that picks ``ExcitationCutoff(n + 1)`` for ``n`` qubits, raising the
        cutoff until each calibration block's amplitudes, leakage, and
        average gate fidelity change by less than ``cutoff_tolerance`` at
        the next cutoff, with the other qubits in level 0 and in level 1.
        :meth:`unitary` and :meth:`run` solve a circuit with ``m`` gates
        at once in one piece with ``m - 1`` more excitations. A warning states
        each choice. These rules are heuristics, not bounds. ``None`` forces
        the full product space.
    cutoff_tolerance : float, default 1e-6
        Largest change of a gate's computational amplitudes, leakage, or
        average gate fidelity accepted when the cutoff is raised by one.
    spectators : {"coupled", "all", "none"}, default "coupled"
        Other gate-set qubits in each calibration block. The fit then targets
        ``U ⊗ I`` on the joint block, with a free virtual Z on each spectator,
        so static ZZ and drive crosstalk during the gate enter the objective.
        ``"coupled"`` takes the gate-set qubits that a coupling path reaches
        without passing another gate-set qubit, ``"all"`` takes every other
        gate-set qubit, and ``"none"`` fits with the others in level 0.
    """

    def __init__(
        self,
        chip: "Chip",
        qubits: Sequence[Any],
        *,
        frame: Any = "rotating",
        options: Mapping[str, Any] | None = None,
        backend: Any = None,
        space: Any = "auto",
        cutoff_tolerance: float = 1e-6,
        spectators: str = "coupled",
    ) -> None:
        self.chip = chip
        self.qubits = tuple(resolve_label(qubit) for qubit in qubits)
        unknown = [label for label in self.qubits if label not in chip.device_map]
        if unknown:
            raise ValueError(f"Unknown qubits {unknown}.")
        if len(set(self.qubits)) != len(self.qubits):
            raise ValueError(f"Gate-set qubits must be distinct, got {list(self.qubits)}.")
        self.frame = frame
        self._default_options: dict[Any, dict[str, Any]] = {}
        self.options = options
        self.backend = backend
        self.cutoff_tolerance = float(cutoff_tolerance)
        if spectators not in ("coupled", "all", "none"):
            raise ValueError(f"spectators must be 'coupled', 'all', or 'none'; got {spectators!r}.")
        self.spectators = spectators
        self._space_request = space
        self._natives: dict[tuple[str, tuple[str, ...]], NativeGate] = {}
        self._calibrations: dict[tuple[str, tuple[str, ...]], GateCalibration] = {}
        self._entries: dict[tuple[str, tuple[str, ...]], GatePropagator] = {}
        self._user_rules: dict[str, list[tuple[int, Callable[..., Any]]]] = {}
        self._versions: dict[tuple[str, tuple[str, ...]], int] = {}
        self._calibrating: list[tuple[str, tuple[str, ...]]] = []
        self._used: list[set[tuple[str, tuple[str, ...]]]] = []
        self._solver_chip: Any = None
        self._cutoff_checked = False
        self._lab: Any = None
        self._idle: Idle | None = None
        self._placed: dict[Any, np.ndarray] = {}
        self._delivered: dict[Any, Delivered] = {}
        self._model_reason: str | None = None
        self._warm: dict[tuple[str, tuple[str, ...]], dict[str, float]] = {}
        self._overlap_spaces: dict[int, tuple[Any, np.ndarray]] = {}
        # Settings of the calibrations in progress, inherited by the natives that a composite needs.
        self._settings: list[tuple[int, bool | None, float, bool]] = []
        # Knobs and cost of each calibration when a calibration starts; the cost is None after max_nfev=0.
        self._previous: dict[tuple[str, tuple[str, ...]], tuple[dict[str, float], float | None]] = {}
        self._seed_only: set[tuple[str, tuple[str, ...]]] = set()
        # Digest of the chip the derived state belongs to, and the digest each calibration used.
        # The natives are declared on the chip as it is now, so a change before the first solve declares them again.
        self._fingerprint: str | None = _chip_fingerprint(self.chip)
        self._calibrated_on: dict[tuple[str, tuple[str, ...]], str | None] = {}
        self._stale: dict[tuple[str, tuple[str, ...]], str] = {}
        # A gate set from with_params() keeps the gate set it came from, which holds the pulse structure and timing.
        self._source: PulseGateSet | None = None
        self._traced = False
        self._traced_chip = False
        self._carrier_bound: frozenset[tuple[str, tuple[str, ...]]] = frozenset()
        self._frozen: tuple[Any, PulseGateSet] | None = None
        self._checked: set[tuple[str, tuple[str, ...]]] = set()
        self._chip_paths: frozenset[str] = frozenset()

    def __getstate__(self) -> dict[str, Any]:
        """Return the state without the lab model and the free evolution, which the gate set rebuilds on demand."""
        state = self.__dict__.copy()
        state.update(_lab=None, _idle=None)
        return state

    # ------------------------------------------------------------------ setup

    @property
    def options(self) -> dict[str, Any]:
        """Solver options of gate-set solves."""
        if self._options is not None:
            return self._options
        backend = self.chip.backend if self.backend is None else self.backend
        # One options object per backend, so that a backend that caches compiled solves can reuse them.
        key = backend if isinstance(backend, str) else id(backend)
        if key not in self._default_options:
            self._default_options[key] = _default_solver_options(backend)
        return self._default_options[key]

    @options.setter
    def options(self, value: Mapping[str, Any] | None) -> None:
        self._options = None if value is None else dict(value)

    @classmethod
    def standard(
        cls,
        chip: "Chip",
        qubits: Sequence[Any] | None = None,
        *,
        pairs: Iterable[tuple[Any, Any]] | None = None,
        sx_duration: float = 40.0,
        x_duration: float | None = None,
        cr_duration: float | Mapping[tuple[Any, Any], float] | None = None,
        echo: bool = True,
        rotary: bool | None = None,
        **options: Any,
    ) -> "PulseGateSet":
        """Return a gate set with DRAG SX and X on each qubit and a ZX90 on each directed pair.

        One ``AutoChoiceWarning`` gives the qubits, pairs, and CR durations
        that it chose, written as arguments to pass.

        Parameters
        ----------
        chip : Chip
            Chip with one charge line per qubit.
        qubits : sequence of str or device, optional
            Computational qubits. The default is every device marked
            ``computational`` that has exactly one charge line, in chip
            order.
        pairs : iterable of (control, target), or None, default None
            Directed cross-resonance pairs. The default takes each pair of
            gate-set qubits that a coupling path joins without passing another
            gate-set qubit, with the control whose automatic CR duration is
            shorter. A tie takes the control with the higher dressed
            frequency. It leaves out a pair that has no automatic CR within
            5000 ns, either on the chip or on a copy without the couplings of
            the other gate-set qubits. The notice names each pair that it
            leaves out. On a shared bus, every pair of its qubits gets a ZX90,
            so pass ``pairs`` to calibrate fewer. With a ``cr_duration``
            mapping, the default is the pairs of the mapping. Pass ``()`` for
            no ZX90.
        sx_duration : float, default 40.0
            SX pulse duration in ns.
        x_duration : float or None, default None
            X pulse duration in ns. The default is ``sx_duration``.
        cr_duration : float, mapping, or None, default None
            Total CR tone duration in ns, for every pair, or a mapping from
            (control, target) to ns. A pair without a duration gets the one
            that :func:`~quchip.gateset.cross_resonance` chooses.
        echo : bool, default True
            Echo each CR with X pulses on the control.
        rotary : bool or None, default None
            Add the rotary seeds of :func:`~quchip.gateset.cross_resonance`
            to each echoed ZX90. The default adds them when the target couples
            to another gate-set qubit, directly or through devices that are
            not gate-set qubits, and the gate set has spectators.
        **options
            Passed to :class:`PulseGateSet`.
        """
        from quchip.gateset.builtins import _charge_line, _cr_plan, cross_resonance, drag_sx

        chosen, reasons = [], []
        if qubits is None:
            qubits, reason = _default_qubits(chip)
            chosen.append(f"qubits={list(qubits)!r}")
            reasons.append(reason)
        gateset = cls(chip, qubits, **options)
        plans: dict[tuple[str, str], Any] = {}
        if pairs is None and isinstance(cr_duration, Mapping):
            pairs = list(cr_duration)
        if pairs is None:
            pairs, plans, reason = _automatic_pairs(gateset, echo=echo)
            if len(gateset.qubits) > 1:
                chosen.append(f"pairs={pairs!r}")
                reasons.append(reason)
        pairs = [(resolve_label(control), resolve_label(target)) for control, target in pairs]
        if isinstance(cr_duration, Mapping):
            durations = {(resolve_label(c), resolve_label(t)): float(value) for (c, t), value in cr_duration.items()}
            unknown = sorted(set(durations) - set(pairs))
            if unknown:
                raise ValueError(f"cr_duration names pairs that are not in pairs: {unknown}.")
        else:
            durations = {} if cr_duration is None else {pair: float(cr_duration) for pair in pairs}
        for qubit in gateset.qubits:
            gateset.add(drag_sx(chip, qubit, duration=sx_duration))
            gateset.add(drag_sx(chip, qubit, duration=sx_duration if x_duration is None else x_duration,
                              angle=np.pi, name="X"))
        automatic: dict[tuple[str, str], str | None] = {}
        for control, target in pairs:
            on = rotary
            if on is None:
                # A static ZZ between the target and a spectator is what the rotary tone averages out.
                others = gateset._reach([target]) - {control}
                on = echo and gateset.spectators != "none" and bool(others)
            if (control, target) not in durations:
                plan = plans.get((control, target))
                if plan is None:
                    plan = _cr_plan(chip, control, target, _charge_line(chip, control, None),
                                    _charge_line(chip, target, None), echo=echo, edge=None, sigmas=2.5, duration=None)
                durations[(control, target)] = plan.duration
                automatic[(control, target)] = plan.reason
            with warnings.catch_warnings():
                # The native records an automatic duration as its own choice: it keeps it after an in-place chip
                # change and warns when the choice for the changed chip differs.
                warnings.filterwarnings("ignore", "cross_resonance chose", AutoChoiceWarning)
                duration = None if (control, target) in automatic else durations[(control, target)]
                gateset.add(cross_resonance(chip, control, target, duration=duration, echo=echo, rotary=on))
        if automatic:
            ordered = {pair: durations[pair] for pair in pairs}
            values = set(ordered.values())
            chosen.append(f"cr_duration={values.pop()!r}" if len(values) == 1 else f"cr_duration={ordered!r}")
            reasons.append("; ".join(f"{control}->{target} is set by {why}"
                                     for (control, target), why in automatic.items()) + ".")
        if chosen:
            keep = "Pass them to keep these choices." if len(chosen) > 1 else "Pass it to keep this choice."
            warnings.warn(f"PulseGateSet.standard chose {', '.join(chosen)}. {keep} " + " ".join(reasons),
                          AutoChoiceWarning, stacklevel=user_stacklevel())
        return gateset

    def add(self, native: NativeGate) -> NativeGate:
        """Add a native gate after checking its template.

        Parameters
        ----------
        native : NativeGate
            Gate on gate-set qubits whose template uses the gate set's chip.
        """
        self._refuse_bound("add natives")
        outside = [label for label in native.qubits if label not in self.qubits]
        if outside:
            raise ValueError(f"{native.name} acts on {outside}, which are not gate-set qubits {list(self.qubits)}.")
        if native.key in self._natives:
            raise ValueError(f"The gate set already has {native.name} on {native.qubits}.")
        if not native.is_composite:
            self._check_template(native)
        self._natives[native.key] = native
        return native

    def rule(self, name: str, qubits: int, expansion: Callable[..., list[tuple[Any, ...]]]) -> None:
        """Add a decomposition rule ahead of the built-in ones.

        Parameters
        ----------
        name : str
            Gate name.
        qubits : int
            Qubit count of the gate.
        expansion : callable
            Function of the gate's parameters that returns a time-ordered list
            of instructions on qubit slots ``0, 1, ...``.
        """
        self._user_rules.setdefault(canonical_name(name), []).append((int(qubits), expansion))

    def _check_template(self, native: NativeGate) -> None:
        sequence = native.sequence
        assert sequence is not None
        if sequence._chip is not self.chip:
            raise ValueError(f"The template of {native.name} uses another chip object than the gate set.")
        native.resolved_knobs()
        duration = native.duration
        if not np.isfinite(duration) or duration < 0:
            raise ValueError(f"The duration of {native.name} must be finite and nonnegative.")
        for op in sequence.scheduled_ops:
            stop = float(op.start_time) + float(op.envelope.duration)
            if float(op.start_time) < -1e-12 or stop > duration + 1e-9:
                raise ValueError(f"A pulse of {native.name} lies outside [0, {duration:g}] ns.")
            if op.freq is not None and op.frame not in native.qubits:
                raise ValueError(
                    f"A carrier pulse of {native.name} uses frame {op.frame!r}; use one of the gate qubits "
                    f"{list(native.qubits)} so virtual-Z frames follow circuit order."
                )
        if sequence.total_duration > duration + 1e-9:
            raise ValueError(f"The template of {native.name} extends outside [0, {duration:g}] ns.")

    @property
    def natives(self) -> dict[tuple[str, tuple[str, ...]], NativeGate]:
        """Native gates by ``(name, qubits)``."""
        return dict(self._natives)

    def native(self, name: str, qubits: Any) -> NativeGate:
        """Return one native gate.

        Parameters
        ----------
        name : str
            Gate name or alias.
        qubits : str, device, or sequence of them
            Gate qubits in gate order.
        """
        return self._natives[self._key(name, qubits)]

    def calibration(self, name: str, qubits: Any) -> GateCalibration:
        """Return the calibration report of one native.

        Parameters
        ----------
        name : str
            Gate name or alias.
        qubits : str, device, or sequence of them
            Gate qubits in gate order.
        """
        key = self._key(name, qubits)
        self._sync_chip()
        if key not in self._calibrations:
            raise KeyError(f"{key[0]} on {key[1]} is not calibrated.")
        return self._calibrations[key]

    @staticmethod
    def _key(name: str, qubits: Any) -> tuple[str, tuple[str, ...]]:
        labels = (resolve_label(qubits),) if isinstance(qubits, str) or not isinstance(qubits, Iterable) else tuple(
            resolve_label(q) for q in qubits)
        return (canonical_name(name), labels)

    # ------------------------------------------------------------ solver space

    @property
    def solver_chip(self) -> "Chip":
        """Chip of gate-set solves, with the excitation cutoff in use."""
        if self._solver_chip is None:
            self._solver_chip = self._initial_space()
        return self._solver_chip

    @property
    def cutoff(self) -> int | None:
        """Excitation cutoff of gate-set solves, or ``None`` for the product space."""
        space = self.solver_chip.space
        return None if space is None else int(space.max_total)

    def _initial_space(self) -> "Chip":
        from quchip.cutoff import ExcitationCutoff

        request = self._space_request
        if request is None:
            return self.chip.with_space(None) if self.chip.space is not None else self.chip
        if isinstance(request, ExcitationCutoff):
            return self.chip.with_space(request)
        if request != "auto":
            raise ValueError(f"space must be 'auto', an ExcitationCutoff, or None; got {request!r}.")
        if self.chip.space is not None or prod(int(d) for d in self.chip.dims) <= AUTO_CUTOFF_DIMENSION:
            return self.chip
        return self.chip.with_space(ExcitationCutoff(max_total=len(self.qubits) + 1))

    def _set_solver_chip(self, chip: "Chip") -> None:
        self._solver_chip = chip
        self._lab = None
        self._idle = None
        self._entries.clear()
        self._placed.clear()
        self._delivered.clear()
        self._overlap_spaces.clear()
        self._model_reason = None

    def _overlap_space(self, count: int, stacklevel: int = 3) -> tuple["Chip", np.ndarray | None]:
        """Return the chip of a solve with ``count`` gates at once, and the solver coordinates in it.

        Each drive adds a transient excitation, so an automatic cutoff rises
        by one for each gate after the first. The ``(D', D)`` embedding puts
        the solver coordinates into the larger space. It is ``None`` when the
        solver chip is kept.
        """
        if count <= 1 or self.cutoff is None or self._space_request != "auto" or self.chip.space is not None:
            return self.solver_chip, None
        from quchip.cutoff import ExcitationCutoff

        maximum = sum(int(d) - 1 for d in self.chip.dims)
        cutoff = min(self.cutoff + count - 1, maximum)
        if cutoff not in self._overlap_spaces:
            chip = self.chip if cutoff == maximum else self.chip.with_space(ExcitationCutoff(max_total=cutoff))
            if self._source is not None and (cutoff < maximum or not self._chip_paths):
                # Compact levels are fixed. A bound chip can change the native product basis.
                embedding = self._source._overlap_space(count, stacklevel + 1)[1]
                assert embedding is not None
                self._overlap_spaces[cutoff] = (chip, embedding)
                return self._overlap_spaces[cutoff]

            def embedding_of() -> Any:
                problem = self._lab_problem()
                space = None if cutoff == maximum else _static_problem(chip).engine_result.excitation_space
                return solver_embedding(problem, solver_levels(problem.engine_result), space)

            self._overlap_spaces[cutoff] = (chip, self._eager(embedding_of))
            where = "on the full product space" if cutoff == maximum else f"with ExcitationCutoff(max_total={cutoff})"
            warnings.warn(f"{count} gates at once solve {where}: an automatic cutoff rises by one excitation for "
                          f"each gate after the first.", UserWarning, stacklevel=stacklevel)
        return self._overlap_spaces[cutoff]

    @property
    def _structure(self) -> "PulseGateSet":
        """The gate set whose calibrated pulses give the pulse structure and timing: itself, or its source."""
        return self if self._source is None else self._source

    def _eager(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Compute fixed work outside a JAX trace, or inline on a chip with traced values."""
        # The fixed work builds solve problems, which dynamiqs cannot build inside jax.ensure_compile_time_eval().
        return fn(*args) if self._traced_chip else outside_trace(fn, *args)

    def _refuse_bound(self, action: str) -> None:
        if self._source is not None:
            raise ValueError(f"A gate set from with_params() evaluates the calibrated gates at bound values, so it "
                             f"cannot {action}. Use the gate set it came from.")

    def _snapshot(self) -> "PulseGateSet":
        """Return a frozen copy of the calibrated state, from which :meth:`with_params` copies take their structure.

        The snapshot holds its own clone of the chip, so a later change of this
        gate set, in place or by calibration, does not reach the copies made
        before it. It is reused while this gate set stays the same.
        """
        self._sync_chip()
        token = (self._fingerprint, id(self.solver_chip), tuple(map(id, self._natives.values())),
                 tuple((key, id(item), item.status) for key, item in self._calibrations.items()))
        if self._frozen is None or self._frozen[0] != token:
            frozen = copy.copy(self)
            frozen.chip = self.chip.with_params({})
            solver = self.solver_chip
            frozen._solver_chip = frozen.chip if solver is self.chip else frozen.chip.with_space(solver.space)
            frozen._calibrations = {}
            for key, item in self._calibrations.items():
                frozen._calibrations[key] = copy.copy(item)
                frozen._calibrations[key].sequence = item.sequence._copy_with_chip(frozen.chip)
            frozen._natives = dict(self._natives)
            frozen._entries, frozen._placed, frozen._delivered = dict(self._entries), dict(self._placed), dict(
                self._delivered)
            frozen._overlap_spaces = {}
            frozen._calibrating, frozen._used, frozen._settings = [], [], []
            frozen._user_rules = {name: list(rules) for name, rules in self._user_rules.items()}
            frozen._frozen, frozen._checked = None, set()
            self._frozen = (token, frozen)
        return self._frozen[1]

    def _breaks_structure(self, key: tuple[str, tuple[str, ...]], chip: "Chip", model: str) -> str:
        """Return how a solver chip with other values breaks a native's calibrated pieces, or ``""``.

        The pieces must keep their time windows, and a piece that the gate set
        reuses at other placements must stay reusable with the chip's terms,
        whose reason against reuse ``model`` gives.
        """
        template = list(self._on_solver(self._calibrations[key].sequence).scheduled_ops)
        delivered = [self._delivered_of(op) for op in template]
        records = [lower_pulse(chip, op) for op in template]
        for op, record, own in zip(template, delivered, records):
            if own.support != record.support and not (own.support is not None and record.support is not None
                                                      and np.allclose(own.support, record.support, rtol=0, atol=1e-9)):
                return f"the time window of the pulse on {op.drive_label!r} moves"
        for _, _, indices in split_pieces([item.support for item in delivered]):
            covariant, _, carrier, frame = covariance(template, delivered, indices, self._model())
            after = covariance(template, records, indices, model)
            if covariant and (not after[0] or (after[2], after[3]) != (carrier, frame)):
                return after[1] or "a piece that the gate set reuses changes its carrier or frame"
        return ""

    def _check_bound(self, key: tuple[str, tuple[str, ...]]) -> None:
        """Raise when concrete bound chip values break the calibrated pieces of a native, once per native."""
        structure = self._structure
        if self._source is None or self.chip is structure.chip or self._traced_chip or key in self._checked:
            return
        model = outside_trace(lambda: model_check(self._lab_problem()) or signal_check(self.chip))
        change = outside_trace(structure._breaks_structure, key, self.solver_chip, model)
        if change:
            raise ValueError(f"With the bound chip values, {key[0]} on {key[1]} cannot keep its calibrated pieces: "
                             f"{change}. Change the chip and calibrate again.")
        self._checked.add(key)

    def _on_solver(self, sequence: "QuantumSequence", chip: "Chip | None" = None) -> "QuantumSequence":
        target = self.solver_chip if chip is None else chip
        return sequence if sequence._chip is target else sequence._copy_with_chip(target)

    def _lab_problem(self) -> Any:
        if self._lab is None:
            lab = self._eager(_static_problem, self.solver_chip)
            if lab.engine_result.dynamic_terms:
                raise ValueError("The chip has time-dependent terms of its own; gate sets need a chip whose "
                                 "Hamiltonian changes only through scheduled pulses.")
            self._lab = lab
        return self._lab

    def _model(self) -> str:
        """Why the chip's own terms break placement reuse, or ``""``."""
        if self._model_reason is None:
            self._model_reason = outside_trace(lambda: model_check(self._lab_problem()) or signal_check(self.chip))
        return self._model_reason

    def _delivered_of(self, op: Any) -> Delivered:
        """Delivered terms and window of one scheduled op, cached by its structure and timing."""
        def number(value: Any) -> Any:
            return None if value is None else round(float(value), 12)

        key = (type(op).__name__, getattr(op, "target_label", None), getattr(op, "drive_label", None),
               number(getattr(op, "freq", None)), number(getattr(op, "detuning", None)), getattr(op, "frame", None),
               number(op.start_time), type(op.envelope).__name__, number(op.envelope.duration))
        if key not in self._delivered:
            if contains_tracer(getattr(op, "phase_offset", None)):
                # The record holds the pulse's structure, which does not depend on its phase, so zero stands in.
                op = replace(op, phase_offset=0.0)
            delivery = outside_trace(self._lower, op)
            # A switch can inspect the pulse itself when choosing a delay.
            if delivery.own_signal or signal_check(self.chip):
                return delivery
            self._delivered[key] = delivery
        return self._delivered[key]

    def _lower(self, op: Any) -> Delivered:
        self._lab_problem()
        return lower_pulse(self.solver_chip, op)

    def _program_supports(self, sequence: "QuantumSequence", ops: list[Any],
                          placements: Sequence[tuple[Any, int, int]] = ()) -> list[tuple[float, float] | None] | None:
        """Resolve placed fields when a drive or transform can change their timing."""
        if not ops or not (signal_check(self.chip) or signal_override(self.chip, ops)):
            return None

        def windows(model: "PulseGateSet", pulses: list[Any]) -> list[tuple[tuple[str, float, float], ...]]:
            lab = model._lab_problem().engine_result
            if model._traced or contains_tracer([getattr(op, "phase_offset", None) for op in pulses]):
                return program_windows(model.solver_chip, pulses, lab)
            return outside_trace(program_windows, model.solver_chip, pulses, lab)

        actual = windows(self, ops)
        if self._source is not None:
            # Replay the same placements and virtual frame shifts with unbound pulses. A binding may
            # leave a window fixed at calibration but move it at a later start or with another pulse.
            from quchip.control.sequence import PulseEntry

            source = self._source
            original = (entry for key, _, _ in placements for entry in source._calibrations[key].sequence._entries
                        if isinstance(entry, PulseEntry))
            reference = copy.copy(sequence)
            reference._chip = source.solver_chip
            reference._entries = [next(original) if isinstance(entry, PulseEntry) else entry
                                  for entry in sequence._entries]
            expected = windows(source, list(reference.scheduled_ops))
            for op, before, after in zip(ops, expected, actual, strict=True):
                if len(before) != len(after) or any(a[0] != b[0] or not np.allclose(a[1:], b[1:], rtol=0, atol=1e-9)
                                                    for a, b in zip(before, after)):
                    raise ValueError(f"With the bound values, the time window of the pulse on {op.drive_label!r} "
                                     "moves. Change the chip and calibrate again.")
        return [(min(a for _, a, _ in fields), max(b for _, _, b in fields)) if fields else None
                for fields in actual]

    def _window(self, key: tuple[str, tuple[str, ...]], placed: Sequence[Any],
                supports: Sequence[tuple[float, float] | None] | None = None) -> tuple[float, float, list[Any]]:
        """Return a placed gate's start and end, with its end at its last delivered field, and its template ops."""
        structure = self._structure
        calibration = structure._calibrations[key]
        template = list(structure._on_solver(calibration.sequence).scheduled_ops)
        start = float(placed[0].start_time) - float(template[0].start_time)
        duration = calibration._nominal_duration
        if supports is not None:
            return start, self._span(placed, duration, start, supports), template
        self._check_bound(key)
        return start, start + structure._span(template, duration), template

    def _span(self, ops: Sequence[Any], duration: float, start: float = 0.0,
              supports: Sequence[tuple[float, float] | None] | None = None) -> float:
        """Return the end of ``[start, start + duration]`` extended to the last delivered field."""
        stop = start + float(duration)
        for index, op in enumerate(ops):
            support = self._delivered_of(op).support if supports is None else supports[index]
            if support is None:
                continue
            if support[0] < start - 1e-9:
                raise ValueError(f"The pulse on {op.drive_label!r} delivers a field at {support[0]:g} ns, before "
                                 f"its gate starts at {start:g} ns; negative line delays are not supported.")
            stop = max(stop, support[1])
        return stop

    def _states(self, qubits: Sequence[str], background: Mapping[str, int] | None = None,
                chip: "Chip | None" = None) -> tuple[np.ndarray, np.ndarray]:
        def states() -> tuple[Any, Any]:
            problem = self._lab_problem() if chip is None else _static_problem(chip)
            levels = solver_levels(problem.engine_result)
            columns, energies = computational_states(problem, tuple(qubits), levels, background)
            xp = concrete_array_module(columns, energies)
            return xp.asarray(columns), xp.asarray(energies)

        columns, energies = self._eager(states)
        if self._source is not None:
            # The frame clocks keep the calibrated chip's dressed frequencies.
            energies = self._source._states(qubits, background)[1]
        return columns, energies

    def _block(self, sequence: "QuantumSequence", qubits: Sequence[str], duration: float, *,
               background: Mapping[str, int] | None = None, chip: "Chip | None" = None) -> tuple[Any, float]:
        """Return the gate block ``Π_q RZ_q(-F_q) V`` of a sequence and the unitarity defect.

        The block spans ``[0, duration]``, extended to the last delivered
        field when the signal chain delays a pulse. ``F_q`` sums the
        sequence's own ``vz`` angles, as in a circuit.
        """
        columns, energies = self._states(qubits, background, chip)
        _, _, stop = self._block_times(sequence, duration)
        if stop == 0.0:
            # Instantaneous virtual frame shifts act even when the lab evolution is the identity.
            size = columns.shape[1]
            block = ComputationalBlock(np.eye(size, dtype=complex), np.zeros_like(columns), np.zeros(size),
                                       tuple(qubits))
            defect = 0.0
        else:
            propagator = self._on_solver(sequence, chip).propagator(
                tlist=[0.0, stop], columns=columns, frame=self.frame, options=self.options, dissipation=False,
                backend=self.backend)
            image = np.asarray(propagator.matrix)
            block = project_computational(image, columns, energies, 0.0, stop, tuple(qubits))
            defect = _defect(propagator)
        correction = self._frame_correction(tuple(qubits), self._offsets(sequence))
        block = replace(block, matrix=correction[:, None] * np.asarray(block.matrix))
        return block, defect

    def _block_times(self, sequence: "QuantumSequence", duration: float) -> tuple[float, float, float]:
        """Return the scheduled duration, trailing idle and end of the calibration solve."""
        # A fitted timing knob can shorten or lengthen the program. The template sets its minimum.
        program = float(sequence.total_duration)
        nominal = max(duration, program)
        solver = self._on_solver(sequence)
        ops = list(solver.scheduled_ops)
        return nominal, nominal - program, self._span(ops, nominal, supports=self._program_supports(solver, ops))

    # ------------------------------------------------------------- rebinding

    @property
    def parameters(self) -> Mapping[str, Any]:
        """Values that :meth:`with_params` can bind, by path.

        Chip paths are those of :attr:`~quchip.chip.chip.Chip.parameters`,
        such as ``"q0.freq"``. ``"NAME[q0,q1].knob"`` names a calibrated knob
        of a native, such as ``"ZX90[q0,q1].cr_amplitude"``, and
        ``"NAME[q0,q1].pulse.<n>.<field>"`` a value of the n-th pulse of its
        calibrated sequence, as in
        :attr:`~quchip.control.sequence.QuantumSequence.parameters`, such as
        ``"SX[q0].pulse.0.beta"``.
        """
        values = dict(self.chip.parameters)
        for key, calibration in self._calibrations.items():
            prefix = _native_path(key)
            values.update({f"{prefix}.{name}": knob.value for name, knob in calibration.knobs.items()})
            values.update({f"{prefix}.{path}": value for path, value in calibration.sequence.parameters.items()
                           if path.startswith("pulse.")})
        return MappingProxyType(values)

    def with_params(self, bindings: Mapping[str, Any]) -> "PulseGateSet":
        """Return a gate set that evaluates the calibrated gates at changed chip and pulse values.

        Nothing is calibrated again. Each native keeps its calibrated pulses,
        free-Z phases and timing, except the values that ``bindings`` set.
        The values can be JAX tracers, so ``jax.grad`` of a gate or circuit
        fidelity reaches chip and pulse values. The dressed states and the
        idle evolution follow the new chip, while the frame clocks keep the
        calibrated chip's dressed frequencies, so a drifted qubit shows its
        error as a Z rotation. The structure stays as calibrated: the
        excitation cutoff, the spectators, the pulses' time windows, and which
        gates the gate set reuses at other start times. A native whose pulse
        carrier a binding moves, and every native when chip values are traced,
        is solved at each placement. The copy evaluates the gate set as it is
        when ``with_params`` runs, so a later change of this gate set does not
        reach it.

        Parameters
        ----------
        bindings : mapping of str to float or array
            Paths of :attr:`parameters` and their values. A knob moves its
            tied pulse fields as in calibration. A composite native, such as
            an echoed CR, holds its own copy of the pulses of its parts, so a
            binding of a part does not reach it.

        Returns
        -------
        PulseGateSet
            A gate set that runs ``unitary``, ``run`` and ``entry`` but does
            not calibrate or add natives.

        Raises
        ------
        KeyError
            If a path is not in :attr:`parameters`.
        ValueError
            If a binding moves a pulse's start time or duration, or a delay of
            the signal chain, which set the schedule's timing. If two bindings
            set the same pulse field. If bound values move a pulse's time
            window or stop the reuse of a gate at other placements. The
            check runs on first use and at every placement when a drive
            overrides ``signal()`` or a signal transform lacks declared
            linearity and time invariance. If chip
            values are traced and a chip value bound on this copy or an earlier
            one can move the delivered fields in time: a parameter of a signal
            transform other than the factor of a ``Gain`` or the amplitude and
            phase of a crosstalk, or of a drive that builds its own signal.
        """
        # The snapshot and the concrete parts of the copy are built outside any trace, so the copy can check and cache
        # what they give also when its first use is inside jax.jit.
        origin = self if self._source is not None else outside_trace(self._snapshot)
        available = origin.parameters
        unknown = sorted(set(bindings) - set(available))
        if unknown:
            raise KeyError(f"Unknown gate-set parameter paths {unknown}; gateset.parameters lists the paths.")
        targets = origin._structure.chip.parameter_targets()
        chip_bindings = {path: value for path, value in bindings.items() if path in targets}
        for path in chip_bindings:
            kind, _, name, _ = targets[path]
            if kind == "control" and name in ("delta_t", "delay"):
                raise ValueError(f"{path} delays pulses in the signal chain, which sets the gates' timing, and "
                                 "with_params() keeps the calibrated timing. Change the chip and calibrate again.")
        traced_chip = origin._traced_chip or contains_tracer(list(chip_bindings.values()))
        bound_paths = origin._chip_paths | frozenset(chip_bindings)
        if traced_chip:
            # A traced chip skips the check of the windows at solve time, so every bound chip value, also a concrete
            # or an inherited one, must keep them by structure.
            for path in sorted(bound_paths):
                kind, index, name, _ = targets[path]
                if not _keeps_windows(origin._structure.chip, kind, index, name):
                    raise ValueError(f"{path} can move the fields that pulses deliver in time, which with_params() "
                                     "cannot check when chip values are traced. Bind every chip value concretely, "
                                     f"or leave {path} as calibrated.")
        chip_paths = set(chip_bindings)
        pulses: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
        knobs: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
        for path, value in bindings.items():
            if path in chip_paths:
                continue
            key, field_path = _parse_native_path(path)
            calibration = origin._calibrations[key]
            if field_path in calibration.knobs:
                resolved = {knob.name: knob for knob in origin._natives[key].resolved_knobs()}[field_path]
                updates = resolved.bindings(value)
                knobs.setdefault(key, {})[field_path] = value
            else:
                updates = {field_path: value}
            for target in updates:
                if target.split(".", 2)[2] in ("start_time", "duration"):
                    raise ValueError(f"{path} moves {target}, which sets the schedule's timing, and with_params() "
                                     "keeps the calibrated timing.")
            repeated = sorted(pulses.setdefault(key, {}).keys() & updates.keys())
            if repeated:
                raise ValueError(f"Two bindings set {repeated} of {_native_path(key)}.")
            pulses[key].update(updates)
        carriers = {key for key, updates in pulses.items()
                    if any(target.split(".", 2)[2] in ("freq", "detuning") for target in updates)}

        bound = copy.copy(origin)
        bound._source = origin._structure
        bound._traced = origin._traced or contains_tracer(list(bindings.values()))
        bound._traced_chip = traced_chip
        bound._chip_paths = bound_paths
        bound._carrier_bound = origin._carrier_bound | carriers
        bound._frozen, bound._checked = None, set()
        if chip_bindings:
            def bind_chip() -> tuple[Any, Any]:
                chip = origin.chip.with_params(chip_bindings)
                solver = origin.solver_chip
                return chip, chip if solver is origin.chip else chip.with_space(solver.space)

            bound.chip, bound._solver_chip = bind_chip() if traced_chip else outside_trace(bind_chip)
            bound._lab, bound._idle = None, None
            bound._entries = {}
        else:
            bound._entries = {key: entry for key, entry in origin._entries.items() if key not in pulses}
        bound._calibrations = {}
        for key, calibration in origin._calibrations.items():
            def rebind(sequence: Any = calibration.sequence, updates: Any = pulses.get(key)) -> Any:
                if bound.chip is not origin.chip:
                    sequence = sequence._copy_with_chip(bound.chip)
                return sequence if updates is None else bind_pulses(sequence, updates)

            sequence = rebind() if traced_chip or contains_tracer(pulses.get(key)) else outside_trace(rebind)
            if sequence is not calibration.sequence:
                calibration = copy.copy(calibration)
                calibration.sequence = sequence
                calibration.knobs = {**calibration.knobs, **{name: replace(calibration.knobs[name], value=value)
                                                              for name, value in knobs.get(key, {}).items()}}
            bound._calibrations[key] = calibration
        bound._placed, bound._delivered, bound._overlap_spaces = {}, {}, {}
        bound._calibrating, bound._used, bound._settings = [], [], []
        bound._user_rules = {name: list(rules) for name, rules in origin._user_rules.items()}
        return bound

    # ------------------------------------------------------------- calibration

    def calibrate(
        self,
        *selection: Any,
        max_nfev: int = 200,
        explore: bool | None = None,
        target: float = 1e-3,
        progress: bool = True,
    ) -> dict[tuple[str, tuple[str, ...]], GateCalibration]:
        """Calibrate natives against their ideals and fill the cache.

        Parameters
        ----------
        *selection : str, (name, qubits), or NativeGate
            Natives to calibrate. Empty means all. Natives inside a selected
            composite run first, with the same settings, when they are
            uncalibrated or stale. A native that was calibrated before also
            starts from its previous knobs. When that fit converges within
            ``target`` and at most doubles the previous error, the gate set
            keeps it, so a gate that still fits stops after a few solves.
            Otherwise, and after a calibration with ``max_nfev=0``, every
            start competes, the previous knobs among them.
        max_nfev : int, default 200
            Bound on residual evaluations of each fit. ``0`` skips the knob
            search: each knob keeps its best start, the template value or a
            seed, and only the virtual-Z phases are fitted. The templates of
            the built-in natives hold closed-form seeds from the chip.
        explore : bool or None, default None
            Override each native's ``explore`` flag.
        target : float, default 1e-3
            Infidelity above which the status is ``"poor_fit"``: at start
            time 0, at the worst sampled start time of
            ``placement_infidelity``, or in the state of the other qubits of
            ``worst_spectators``.
        progress : bool, default True
            Print one line per native as it finishes.

        Returns
        -------
        dict
            Calibration reports by ``(name, qubits)``. A ``UserWarning`` names
            each native whose status is not ``"ok"``.
        """
        self._refuse_bound("calibrate")
        selected = keys = self._select(selection)
        self._sync_chip()
        self._previous = {key: ({name: knob.value for name, knob in calibration.knobs.items()},
                                None if key in self._seed_only else calibration.cost)
                          for key, calibration in self._calibrations.items()}
        self._check_cutoff([key for key in keys if not self._natives[key].is_composite])
        while True:
            results = {}
            for key in keys:
                results[key] = self._calibrate(key, max_nfev=max_nfev, explore=explore, target=target,
                                               progress=progress)
            failing = self._check_cutoff_after(list(results))
            if not failing:
                self._warm.clear()
                self._previous.clear()
                return {key: results[key] for key in selected}
            # Recalibrate every calibrated native in the larger space, starting from its fitted knobs.
            self._warm = {key: {name: knob.value for name, knob in calibration.knobs.items()}
                          for key, calibration in self._calibrations.items()}
            keys = sorted(set(keys) | set(self._calibrations), key=lambda k: self._natives[k].is_composite)
            self._calibrations.clear()
            self._versions.clear()
            self._previous.clear()

    def _select(self, selection: Sequence[Any]) -> list[tuple[str, tuple[str, ...]]]:
        if not selection:
            keys = list(self._natives)
        else:
            keys = []
            for item in selection:
                if isinstance(item, NativeGate):
                    keys.append(item.key)
                elif isinstance(item, str):
                    found = [key for key in self._natives if key[0] == canonical_name(item)]
                    if not found:
                        raise KeyError(f"No native named {item!r}.")
                    keys.extend(found)
                else:
                    keys.append(self._key(*item))
        missing = [key for key in keys if key not in self._natives]
        if missing:
            raise KeyError(f"Unknown natives {missing}.")
        plain = [key for key in keys if not self._natives[key].is_composite]
        return plain + [key for key in keys if self._natives[key].is_composite]

    def _calibrate(self, key: tuple[str, tuple[str, ...]], *, max_nfev: int, explore: bool | None,
                   target: float = 1e-3, progress: bool = False) -> GateCalibration:
        if key in self._calibrating:
            cycle = " -> ".join(f"{name}{qubits}" for name, qubits in [*self._calibrating, key])
            raise RecursionError(f"Composite natives form a cycle: {cycle}.")
        native = self._natives[key]
        if staging() or (native.sequence is not None and contains_tracer(dict(native.sequence.parameters))):
            raise ValueError(f"{native.name} on {native.qubits} needs calibration, which fits its knobs with SciPy on "
                             "concrete values. Calibrate outside jax.jit and jax.grad, with concrete pulse values.")
        self._calibrating.append(key)
        self._settings.append((max_nfev, explore, target, progress))
        try:
            dependencies: dict[Any, int] = {}
            if native.is_composite:
                assert native._build is not None
                self._used.append(set())
                try:
                    sequence, knobs = native._build(self)
                finally:
                    used = self._used.pop()
                dependencies = {dep: self._versions.get(dep, 0) for dep in used}
                native.sequence, native.knobs = sequence, dict(knobs)
            self._check_template(native)
            calibration = self._fit(native, max_nfev=max_nfev, explore=native.explore if explore is None else explore,
                                    target=target)
            calibration.dependencies = dependencies
        finally:
            self._calibrating.pop()
            self._settings.pop()
        self._versions[key] = self._versions.get(key, 0) + 1
        calibration.version = self._versions[key]
        self._calibrations[key] = calibration
        if max_nfev:
            self._seed_only.discard(key)
        else:
            self._seed_only.add(key)
        self._calibrated_on[key] = self._fingerprint
        self._stale.pop(key, None)
        for other_key, other in self._calibrations.items():
            if other.dependencies.get(key, calibration.version) != calibration.version:
                other.status = "stale"
                self._stale[other_key] = ("holds natives that were calibrated again after it; its pulses keep the "
                                          "earlier ones. Calibrate it again to use the new ones.")
        self._entries.pop(key, None)
        self._placed.clear()
        self._post_checks(native, calibration)
        # The gate must also meet the target at other start times and in every state of the other qubits.
        errors = [calibration.infidelity, *(calibration.placement_infidelity or ())]
        if calibration.worst_spectators is not None:
            errors.append(1.0 - calibration.worst_spectators[1])
        if calibration.status == "ok" and max(errors) > target:
            calibration.status = "poor_fit"
        if calibration.status != "ok":
            warnings.warn(f"{native.name} on {native.qubits}: calibration status {calibration.status!r}.\n"
                          f"{calibration.summary()}", UserWarning, stacklevel=user_stacklevel())
        if progress:
            print(calibration.summary().splitlines()[0])
        return calibration

    def spectators_of(self, native: NativeGate) -> tuple[str, ...]:
        """Return the gate-set qubits that join a native's calibration block, in gate-set order.

        Parameters
        ----------
        native : NativeGate
            Native gate.
        """
        others = [q for q in self.qubits if q not in native.qubits]
        if self.spectators == "none":
            return ()
        if self.spectators == "all":
            return tuple(others)
        # The native's own pulses reach their devices directly, through the signal chain's crosstalk too.
        sources = set(native.qubits)
        ops = [] if native.sequence is None else list(native.sequence.scheduled_ops)
        if ops and signal_check(self.chip):
            program_windows(self.solver_chip, ops, self._lab_problem().engine_result, reached=sources)
        else:
            for op in ops:
                for term in self._delivered_of(op).terms:
                    sources |= term.devices
        reached = {device for device in sources if device in others}
        reached |= self._reach(device for device in sources if device not in reached)
        return tuple(q for q in others if q in reached)

    def _reach(self, starts: Iterable[str]) -> set[str]:
        """Return the gate-set qubits that a coupling path from ``starts`` reaches without passing a gate-set qubit."""
        links: dict[str, set[str]] = {}
        for coupling in self.chip.couplings:
            a, b = getattr(coupling, "device_a_label", None), getattr(coupling, "device_b_label", None)
            if a is None or b is None:
                continue
            links.setdefault(a, set()).add(b)
            links.setdefault(b, set()).add(a)
        frontier = list(starts)
        seen = set(frontier)
        reached: set[str] = set()
        while frontier:
            device = frontier.pop()
            for neighbor in links.get(device, ()):
                if neighbor in seen:
                    continue
                seen.add(neighbor)
                if neighbor in self.qubits:
                    reached.add(neighbor)
                else:
                    frontier.append(neighbor)
        return reached

    def _fit(self, native: NativeGate, *, max_nfev: int, explore: bool, target: float) -> GateCalibration:
        template = native.sequence
        assert template is not None
        knobs = native.resolved_knobs()
        spectators = self.spectators_of(native)
        block_qubits = (*native.qubits, *spectators)
        ideal = np.kron(native.ideal_matrix(), np.eye(2 ** len(spectators)))
        free_z = (*native.free_z, *spectators)
        duration = native.duration
        bits = np.array(list(itertools.product((0, 1), repeat=len(block_qubits))), dtype=float).reshape(
            -1, len(block_qubits))
        z_bits = bits[:, [block_qubits.index(q) for q in free_z]]

        def bindings(values: np.ndarray) -> dict[str, float]:
            out: dict[str, float] = {}
            for knob, value in zip(knobs, values):
                out.update(knob.bindings(float(value)))
            return out

        def evaluate(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
            block, defect = self._block(bind_pulses(template, bindings(values)), block_qubits, duration)
            return np.asarray(block.matrix), np.asarray(block.leaked), defect

        initial = np.array([knob.initial for knob in knobs], dtype=float)
        starts = [(initial, "template")]
        names = [knob.name for knob in knobs]
        warm = self._warm.get(native.key)
        if warm is not None and set(warm) == set(names):
            starts.append((np.array([warm[name] for name in names], dtype=float), "previous space"))
        screened: list[tuple[np.ndarray, str]] = []
        for seed in native.seeds:
            unknown = set(seed.values) - set(names)
            if unknown:
                raise KeyError(f"Seed {seed.provenance!r} of {native.name} names unknown knobs {sorted(unknown)}.")
            values = initial.copy()
            for name, value in seed.values.items():
                values[names.index(name)] = float(value)
            (screened if seed.screen else starts).append((values, seed.provenance))
        previous, previous_cost = self._previous.get(native.key, (None, None))
        if previous is not None and set(previous) == set(names):
            starts.append((np.array([previous[name] for name in names], dtype=float), "previous calibration"))
        outcome = None
        if previous_cost is not None and max_nfev and starts[-1][1] == "previous calibration":
            # Check before refitting: a fit from fitted knobs is kept when it converges within the target and at
            # most doubles the previous cost, or stays below ten times the solver's unitarity defect, as for the
            # "solver_floor" status. Otherwise every start competes, the previous knobs among them.
            outcome = fit_block(evaluate, ideal, z_bits, knobs, starts=starts[-1:], max_nfev=max_nfev, explore=False,
                                phase_names=free_z)
            if not (outcome.converged and outcome.cost <= min(target, max(2 * previous_cost, 10 * outcome.defect))):
                checked = outcome
                outcome = fit_block(evaluate, ideal, z_bits, knobs, starts=starts, max_nfev=max_nfev,
                                    explore=explore, phase_names=free_z, screened=screened)
                outcome.solves += checked.solves
                outcome.seconds += checked.seconds
        if outcome is None:
            outcome = fit_block(evaluate, ideal, z_bits, knobs, starts=starts, max_nfev=max_nfev, explore=explore,
                                phase_names=free_z, screened=screened)
        calibration = report(outcome, name=native.name, qubits=native.qubits, knobs=knobs, ideal=ideal,
                             z_bits=z_bits, phase_names=free_z, options=self.options, frame=self.frame,
                             cutoff=self.cutoff)
        calibration.block_qubits = block_qubits
        sequence = bind_pulses(template, bindings(outcome.values))
        for qubit, phase in calibration.free_z.items():
            sequence.vz(qubit, -phase)
        calibration.sequence = sequence
        calibration._nominal_duration, calibration._padding, calibration.fit_duration = self._block_times(
            sequence, duration)
        if calibration.fit_duration == 0.0:
            calibration.solves = 0
            calibration.history = np.empty((0, 2))
        return calibration

    def _post_checks(self, native: NativeGate, calibration: GateCalibration) -> None:
        """Fill the spectator, placement, and repetition fields of a fresh calibration."""
        key = native.key
        others = tuple(q for q in self.qubits if q not in native.qubits)
        if others:
            # The gate's own block in each computational state of the other qubits, from the composed gate.
            composed = self.unitary([(native.name, native.qubits)], qubits=(*native.qubits, *others))
            size, count = 2 ** len(native.qubits), 2 ** len(others)
            blocks = np.asarray(composed.computational).reshape(size, count, size, count)
            fidelities = [float(average_fidelity(blocks[:, b, :, b], native.ideal_matrix())) for b in range(count)]
            if len(calibration.block_qubits) > len(native.qubits):
                calibration.ground_fidelity = fidelities[0]
            calibration.spectators = {q: fidelities[1 << (len(others) - 1 - i)] for i, q in enumerate(others)}
            worst = int(np.argmin(fidelities))
            calibration.worst_spectators = (
                {q: (worst >> (len(others) - 1 - i)) & 1 for i, q in enumerate(others)}, fidelities[worst])
        entry = self._entry(key)
        block_qubits = calibration.block_qubits or native.qubits
        if entry.covariant:
            columns, energies = self._states(block_qubits)
            total = solver_levels(self._lab_problem().engine_result).sum(axis=1)
            correction = self._frame_correction(block_qubits, self._offsets(calibration.sequence))
            errors = []
            # Start times spread over 100 ns without a common period, so no carrier aliases them.
            for start in np.concatenate([[0.0], 100.0 * ((np.arange(1, 21) * 0.6180339887498949) % 1.0)]):
                placed = entry.placed(float(start), {}, total, self._idle_of())
                block = project_computational(placed @ columns, columns, energies, float(start),
                                              float(start) + entry.duration, block_qubits)
                errors.append(1.0 - float(average_fidelity(correction[:, None] * np.asarray(block.matrix),
                                                           calibration.ideal)))
            calibration.placement_infidelity = (min(errors), max(errors))
        for count in (1, 4, 20) if entry.covariant else (1, 4):
            composed = self.unitary([(native.name, native.qubits)] * count, qubits=block_qubits)
            calibration.repetitions[count] = 1.0 - composed.fidelity()

    def _check_cutoff(self, keys: list[tuple[str, tuple[str, ...]]]) -> None:
        """Raise an automatic cutoff until the native templates converge."""
        if self._cutoff_checked or self._space_request != "auto" or self.chip.space is not None:
            return
        self._cutoff_checked = True
        if self.cutoff is None:
            return
        from quchip.cutoff import ExcitationCutoff

        maximum = sum(int(d) - 1 for d in self.chip.dims)
        cutoff = self.cutoff
        difference = 0.0
        # The blocks at the larger cutoff of one trial are the blocks at the smaller cutoff of the next.
        carried: dict[tuple[str, tuple[str, ...]], list[Any]] = {}
        while cutoff < maximum:
            larger = self.chip.with_space(ExcitationCutoff(max_total=cutoff + 1))
            difference = 0.0
            for key in keys:
                native = self._natives[key]
                assert native.sequence is not None
                spectators = self.spectators_of(native)
                ideal = np.kron(native.ideal_matrix(), np.eye(2 ** len(spectators)))
                block_qubits = (*native.qubits, *spectators)
                if key not in carried:
                    current = self.chip.with_space(ExcitationCutoff(max_total=cutoff))
                    carried[key] = self._cutoff_blocks(native.sequence, block_qubits, native.duration, current)
                right = self._cutoff_blocks(native.sequence, block_qubits, native.duration, larger)
                difference = max(difference, _cutoff_change(carried[key], right, ideal))
                carried[key] = right
            if difference <= self.cutoff_tolerance:
                break
            cutoff += 1
        if cutoff >= maximum:
            self._set_solver_chip(self.chip)
            warnings.warn("The gate set solves on the full product space; no cutoff converged.", UserWarning,
                          stacklevel=3)
            return
        self._set_solver_chip(self.chip.with_space(ExcitationCutoff(max_total=cutoff)))
        warnings.warn(
            f"The gate set solves with ExcitationCutoff(max_total={cutoff}) of {prod(int(d) for d in self.chip.dims)} "
            f"product states; the native templates change by {difference:.1e} at max_total={cutoff + 1}. "
            "Pass space= to choose the space.", UserWarning, stacklevel=3)

    def _check_cutoff_after(self, keys: list[tuple[str, tuple[str, ...]]]) -> list[tuple[str, tuple[str, ...]]]:
        """Compare calibrated gates with the next cutoff, and on a change raise the cutoff and return the gates.

        Only an automatic cutoff is raised. The caller recalibrates in the
        larger space.
        """
        if self.cutoff is None or self._space_request != "auto" or self.chip.space is not None:
            return []
        from quchip.cutoff import ExcitationCutoff

        larger = self.chip.with_space(ExcitationCutoff(max_total=self.cutoff + 1))
        failing = []
        worst = 0.0
        for key in keys:
            native = self._natives[key]
            calibration = self._calibrations[key]
            block_qubits = calibration.block_qubits or native.qubits
            sequence, duration = calibration.sequence, calibration._nominal_duration
            difference = _cutoff_change(self._cutoff_blocks(sequence, block_qubits, duration, None),
                                        self._cutoff_blocks(sequence, block_qubits, duration, larger),
                                        calibration.ideal)
            calibration.cutoff_difference = difference
            if difference > self.cutoff_tolerance:
                failing.append(key)
                worst = max(worst, difference)
        if failing:
            maximum = sum(int(d) - 1 for d in self.chip.dims)
            names = ", ".join(f"{name} on {','.join(qubits)}" for name, qubits in failing)
            if self.cutoff + 1 >= maximum:
                self._set_solver_chip(self.chip)
                where = "the full product space"
            else:
                self._set_solver_chip(larger)
                where = f"max_total={self.cutoff}"
            warnings.warn(f"{names} changed by {worst:.1e} at the next excitation cutoff; recalibrating in {where}.",
                          UserWarning, stacklevel=3)
        return failing

    def _cutoff_blocks(self, sequence: "QuantumSequence", block_qubits: Sequence[str], duration: float,
                       chip: "Chip | None") -> list[Any]:
        """Return the blocks of a sequence on ``chip``, with the other gate-set qubits in level 0 and then in level 1.

        The second context holds the most excitations of any register
        state, so it comes closest to the cutoff.
        """
        others = [q for q in self.qubits if q not in block_qubits]
        return [self._block(sequence, block_qubits, duration, background=background, chip=chip)[0]
                for background in (({}, dict.fromkeys(others, 1)) if others else ({},))]

    # ------------------------------------------------------------------- cache

    def _idle_of(self) -> Idle:
        if self._idle is None:
            self._idle = self._eager(Idle, self._lab_problem())
        return self._idle

    def _entry(self, key: tuple[str, tuple[str, ...]],
               staged: dict[tuple[str, tuple[str, ...]], GatePropagator] | None = None) -> GatePropagator:
        """Return the propagator of a calibrated native, cached unless it is traced.

        Fixed pulses are solved once, also inside ``jax.jit``. A propagator of
        traced pulses stays out of the cache, and ``staged`` keeps it for the
        rest of one call.
        """
        if key in self._entries:
            return self._entries[key]
        if staged is not None and key in staged:
            return staged[key]
        if contains_tracer(dict(self._calibrations[key].sequence.parameters)):
            entry, traced = self._gate_propagator(key)
        else:
            entry, traced = outside_trace(self._gate_propagator, key)
        if traced:
            if staged is not None:
                staged[key] = entry
            return entry
        self._entries[key] = entry
        return entry

    def _gate_propagator(self, key: tuple[str, tuple[str, ...]]) -> tuple[GatePropagator, bool]:
        """Return the piecewise propagator of a calibrated native, and whether it is traced.

        The pieces and their reuse come from the pulse structure of the calibrated gate set, and the solves from
        this gate set's pulses and chip.
        """
        structure = self._structure
        template = list(structure._on_solver(structure._calibrations[key].sequence).scheduled_ops)
        calibration = self._calibrations[key]
        sequence = self._on_solver(calibration.sequence)
        supports = self._program_supports(sequence, list(sequence.scheduled_ops), [(key, 0, len(template))])
        joint = signal_check(self.chip)
        if not joint:
            delivered = [structure._delivered_of(op) for op in template]
            self._check_bound(key)
        else:
            delivered = []
        if supports is None:
            supports = [item.support for item in delivered]
        duration = structure._span(template, calibration._nominal_duration, supports=supports)
        pieces = []
        defect = 0.0
        traced = False
        for start, stop, indices in split_pieces(supports):
            if not joint:
                covariant, reason, carrier, frame = covariance(template, delivered, indices, structure._model())
            else:
                covariant, reason, carrier, frame = False, joint, None, None
            if key in self._carrier_bound:
                covariant, reason = False, "a with_params() binding moves the carrier of one of its pulses"
            elif self._traced_chip:
                covariant, reason = False, "with_params() traces chip values, and reuse cannot be checked then"
            propagator = sequence.propagator(tlist=[start, stop], frame=self.frame, options=self.options,
                                             dissipation=False, backend=self.backend)
            matrix = propagator.matrix
            if contains_tracer(matrix):
                # A traced propagator has no unitarity defect to report.
                traced, defect = True, float("nan")
            else:
                matrix = np.asarray(matrix)
                defect = max(defect, _defect(propagator))
            pieces.append(Piece(start, stop, carrier, frame, covariant, reason, matrix))
        entry = GatePropagator(duration, pieces, defect)
        # A switch can suppress every field of the template and transmit a later placement.
        if template and (joint or any(item.own_signal for item in delivered)):
            entry._can_shift = False
        return entry, traced

    def entry(self, name: str, qubits: Any) -> GatePropagator:
        """Return the cached propagator of a calibrated native.

        Parameters
        ----------
        name : str
            Gate name or alias.
        qubits : str, device, or sequence of them
            Gate qubits in gate order.
        """
        key = self._key(name, qubits)
        self._sync_chip()
        self._seed_missing([key])
        return self._entry(key)

    # ---------------------------------------------------------------- circuits

    def _circuit(self, circuit: Any) -> list[Any]:
        """Return the instructions of a circuit, and a qutip-qip circuit goes through ``from_qutip_qip``."""
        module = sys.modules.get("qutip_qip.circuit")
        qubit_circuit = getattr(module, "QubitCircuit", None)
        if qubit_circuit is not None and isinstance(circuit, qubit_circuit):
            from quchip.interop.qutip_qip import from_qutip_qip

            return from_qutip_qip(circuit, self)
        return list(circuit)

    def _normalize(self, instruction: Any) -> tuple[str, tuple[Any, ...], tuple[float, ...]]:
        if not isinstance(instruction, (tuple, list)) or not instruction:
            raise TypeError(f"An instruction is (name, qubits) or (name, qubits, params); got {instruction!r}.")
        name = canonical_name(instruction[0])
        qubits: Any = instruction[1] if len(instruction) > 1 else ()
        params: Any = instruction[2] if len(instruction) > 2 else ()
        if len(instruction) > 3:
            raise TypeError(f"An instruction has at most three parts; got {instruction!r}.")
        if isinstance(qubits, (str, int)) or not isinstance(qubits, Iterable):
            qubits = (qubits,)
        labels = tuple(q if isinstance(q, int) else resolve_label(q) for q in qubits)
        if isinstance(params, (int, float, np.floating, np.integer)) or getattr(params, "ndim", None) == 0:
            params = (params,)
        return name, labels, tuple(_value(p) for p in params)

    def _expand(self, circuit: Iterable[Any], depth: int = 0,
                stack: tuple[tuple[str, tuple[str, ...]], ...] = ()) -> list[tuple[Any, ...]]:
        """Expand a circuit into natives and virtual instructions.

        ``stack`` holds the gates whose rules are being expanded, so a rule
        that leads back to one of them does not resolve it.
        """
        if depth > 32:
            raise RecursionError("Decomposition rules nest more than 32 levels.")
        rules = rule_table(self._user_rules)
        out: list[tuple[Any, ...]] = []
        for instruction in circuit:
            name, qubits, params = self._normalize(instruction)
            unknown = [q for q in qubits if q not in self.qubits]
            if unknown:
                raise ValueError(f"{name} acts on {unknown}, which are not gate-set qubits {list(self.qubits)}.")
            if name == "RZ":
                out.append(("RZ", qubits[0], params[0]))
            elif name == "IDLE":
                if contains_tracer(params[0]):
                    raise ValueError("An IDLE duration sets the schedule's timing, so it cannot be traced.")
                if qubits:
                    out.append(("IDLE", qubits, params[0]))
            elif name == "GLOBALPHASE":
                out.append(("GLOBALPHASE", params[0] if params else 0.0))
            elif (name, qubits) in self._natives:
                out.append(("native", (name, qubits)))
            elif (name, qubits) in stack:
                raise _Unresolved(f"The rules for {name} on {qubits} lead back to it.")
            else:
                for count, expansion in rules.get(name, []):
                    if count != len(qubits):
                        continue
                    body = []
                    for item in expansion(*params):
                        slots = item[1]
                        mapped = tuple(qubits[s] for s in slots) if isinstance(slots, tuple) else qubits[slots]
                        body.append((item[0], mapped, *item[2:]))
                    try:
                        out.extend(self._expand(body, depth + 1, (*stack, (name, qubits))))
                    except _Unresolved:
                        continue
                    break
                else:
                    hint = ""
                    if len(qubits) == 2 and not any(len(key[1]) == 2 and set(key[1]) == set(qubits)
                                                    for key in self._natives):
                        hint = (f" The gate set has no two-qubit native on {qubits}; "
                                "PulseGateSet.standard(..., pairs=[(control, target)]) adds a ZX90.")
                    raise _Unresolved(f"No native or rule gives {name} on {qubits}.{hint}")
        return out

    def schedule(self, circuit: Iterable[Any], *, policy: str = "asap") -> "QuantumSequence":
        """Return the pulse schedule of a circuit.

        Parameters
        ----------
        circuit : iterable of instructions, or qutip_qip.circuit.QubitCircuit
            ``(name, qubits)`` or ``(name, qubits, params)``. RZ compiles to
            ``vz(q, -λ)``, IDLE(T) to a delay, and other names to natives
            through the decomposition rules. A qutip-qip circuit converts
            with :func:`~quchip.interop.qutip_qip.from_qutip_qip`. Its qubit
            ``i`` is the gate set's ``qubits[i]``.
        policy : {"asap", "serial"}, default "asap"
            ``"asap"`` overlaps gates on disjoint qubits, and ``"serial"`` runs
            one gate at a time. Each native reserves its qubits for its
            full duration, including any trailing idle. A delay on a line
            can carry the field into the next gate. Under ``"serial"``, one
            IDLE on several qubits advances them together.
        """
        return self._compile(self._circuit(circuit), policy)[0]

    def _compile(self, circuit: Iterable[Any], policy: str,
                 concrete: bool = False) -> tuple[Any, list[tuple[Any, int, int]], float]:
        """Return a circuit's schedule, its native placements, and its global phase.

        ``concrete=True`` sets traced RZ angles to zero after the expansion,
        so the schedule has the same placements and holds no traced value.
        """
        from quchip.control.sequence import QuantumSequence, PulseEntry

        if policy not in ("asap", "serial"):
            raise ValueError(f"policy must be 'asap' or 'serial'; got {policy!r}.")
        items = self._expand(circuit)
        if concrete:
            items = [(item[0], item[1], 0.0) if item[0] == "RZ" and contains_tracer(item[2]) else item
                     for item in items]
        if not self._calibrating:
            self._sync_chip()
            self._seed_missing(item[1] for item in items if item[0] == "native")
        sequence = QuantumSequence(self.chip)
        placements: list[tuple[Any, int, int]] = []
        global_phase = 0.0
        count = 0
        for item in items:
            kind = item[0]
            if kind == "RZ":
                sequence.vz(item[1], -item[2])
            elif kind == "IDLE":
                if item[2] != 0:
                    if policy == "serial":
                        sequence.barrier()
                    for qubit in item[1]:
                        sequence.delay(qubit, item[2])
            elif kind == "GLOBALPHASE":
                global_phase += item[1]
            else:
                key = item[1]
                calibration = self._calibrated(key)
                if policy == "serial":
                    sequence.barrier()
                sequence._extend(calibration.sequence, qubits=key[1], padding=calibration._padding)
                pulses = sum(isinstance(entry, PulseEntry) for entry in calibration.sequence._entries)
                placements.append((key, count, pulses))
                count += pulses
                if self._used:
                    self._used[-1].add(key)
        return sequence, placements, global_phase

    def _calibrated(self, key: tuple[str, tuple[str, ...]]) -> GateCalibration:
        stale = key in self._calibrations and self._calibrations[key].status == "stale"
        if self._calibrating and (key not in self._calibrations or stale):
            max_nfev, explore, target, progress = self._settings[-1]
            self._calibrate(key, max_nfev=max_nfev, explore=explore, target=target, progress=progress)
        if key not in self._calibrations:
            raise KeyError(f"{key[0]} on {key[1]} is not calibrated; run calibrate() first.")
        calibration = self._calibrations[key]
        if calibration.status == "stale":
            warnings.warn(f"{key[0]} on {key[1]} {self._stale.get(key, 'is stale.')}", UserWarning,
                          stacklevel=user_stacklevel())
        return calibration

    def _seed_missing(self, keys: Iterable[tuple[str, tuple[str, ...]]]) -> None:
        """Calibrate uncalibrated natives at their seeds, as ``calibrate(max_nfev=0)`` does, and say so."""
        missing = [key for key in dict.fromkeys(keys) if key not in self._calibrations]
        if not missing or self._calibrating:
            return
        names = ", ".join(f"{name} on {','.join(qubits)}" for name, qubits in missing)
        warnings.warn(f"Not calibrated: {names}. quchip calibrates them at their seeds and fits only the virtual-Z "
                      "phases, as calibrate(max_nfev=0) does. Run calibrate() to fit the knobs.", AutoChoiceWarning,
                      stacklevel=user_stacklevel())
        self.calibrate(*missing, max_nfev=0, progress=False)

    def _sync_chip(self) -> None:
        """Follow an in-place change of the chip: reset what the gate set derived from it, and mark older gates."""
        if self._source is not None:
            # A gate set from with_params() holds its own chip copy and evaluates it as bound.
            return
        fingerprint = _chip_fingerprint(self.chip)
        if fingerprint == self._fingerprint:
            return
        previous, self._fingerprint = self._fingerprint, fingerprint
        if previous is None:
            return
        try:
            # The built-in natives take their carriers and seeds from the chip, so declare them again from the
            # changed one. Nothing changes until every declaration succeeds.
            declared = dict(self._natives)
            for key, native in self._natives.items():
                if native._declare is not None:
                    updated = native._declare(self.chip)
                    if native._duration is not None:
                        updated._duration = native._duration
                    if updated.is_composite:
                        # A stale echo still runs its earlier pulses. Keep their timing and knob bindings
                        # until calibration calls the new builder and replaces both.
                        updated.sequence, updated.knobs = native.sequence, dict(native.knobs)
                    else:
                        self._check_template(updated)
                    declared[key] = updated
        except BaseException:
            # The gate set keeps the natives and the fingerprint of the old chip, so the next call declares again.
            self._fingerprint = previous
            raise
        self._natives.update(declared)
        if self._solver_chip is not None:
            space = self._solver_chip.space
            self._set_solver_chip(self.chip if space is None or self.chip.space is not None
                                  else self.chip.with_space(space))
        self._cutoff_checked = False
        stale = [key for key in self._calibrations if self._calibrated_on.get(key) != fingerprint]
        for key in stale:
            self._calibrations[key].status = "stale"
            self._stale[key] = ("was calibrated before the chip changed; its pulses keep that calibration. "
                                "Calibrate it again for the changed chip.")
        if stale:
            names = ", ".join(f"{name} on {','.join(qubits)}" for name, qubits in stale)
            warnings.warn(f"The chip changed after calibration; stale: {names}. Calibrate them again.",
                          UserWarning, stacklevel=user_stacklevel())

    def _offsets(self, sequence: Any) -> dict[str, float]:
        from quchip.control.sequence import FrameShiftEntry

        offsets = dict.fromkeys(self.qubits, 0.0)
        for entry in sequence._entries:
            if isinstance(entry, FrameShiftEntry):
                offsets[entry.device_label] = offsets.get(entry.device_label, 0.0) + _value(entry.angle)
        return offsets

    def ideal(self, circuit: Iterable[Any], *, qubits: Sequence[Any] | None = None) -> np.ndarray:
        """Return the ideal unitary of a circuit.

        Parameters
        ----------
        circuit : iterable of instructions
            As for :meth:`schedule`.
        qubits : sequence of str or device, optional
            Qubit order of the matrix, first most significant. The default is
            every gate-set qubit.
        """
        order = self.qubits if qubits is None else tuple(resolve_label(q) for q in qubits)
        result = np.eye(2 ** len(order), dtype=complex)
        for instruction in self._circuit(circuit):
            for matrix, positions in self._ideal_parts(instruction, order):
                result = embed(matrix, positions, len(order)) @ result if positions else matrix[0, 0] * result
        return result

    def _ideal_parts(self, instruction: Any, order: Sequence[str]) -> list[tuple[np.ndarray, list[int]]]:
        """Return the ideal of an instruction as gates on positions in ``order``, and a global phase has none."""
        name, qubits, params = self._normalize(instruction)
        if name == "GLOBALPHASE":
            return [(_phase_factor(params[0] if params else 0.0) * np.ones((1, 1)), [])]
        if name == "IDLE":
            return []
        outside = [q for q in qubits if q not in order]
        if outside:
            raise ValueError(f"{name} acts on {outside}, outside the qubits {list(order)}.")
        positions = [order.index(q) for q in qubits]
        # A native's own ideal comes first, as when the gate set runs it.
        if (name, qubits) in self._natives:
            return [(self._natives[(name, qubits)].ideal_matrix(), positions)]
        if name in IDEALS:
            return [(ideal_unitary(name, params), positions)]
        rules = rule_table(self._user_rules)
        for count, expansion in rules.get(name, []):
            if count == len(qubits):
                parts = []
                for item in expansion(*params):
                    slots = item[1]
                    mapped = tuple(qubits[s] for s in slots) if isinstance(slots, tuple) else qubits[slots]
                    parts.extend(self._ideal_parts((item[0], mapped, *item[2:]), order))
                return parts
        raise _Unresolved(f"No ideal for {name} on {qubits}.")

    def unitary(self, circuit: Iterable[Any], *, qubits: Sequence[Any] | None = None,
                policy: str = "asap") -> CircuitUnitary:
        """Compute a circuit's propagator.

        Gates whose pieces are covariant reuse their cached propagator at any
        start time and frame. Overlapping gates and non-covariant gates run
        one solve per placement. A signal chain without declared linearity
        and time invariance requires a whole-circuit solve because a pulse
        can depend on other gates. Under an automatic cutoff, a circuit with
        ``m`` gates at once is solved in one piece with ``m - 1`` more
        excitations, as in :meth:`run`. Idle intervals use the static
        lab Hamiltonian's eigensystem.

        Parameters
        ----------
        circuit : iterable of instructions
            As for :meth:`schedule`.
        qubits : sequence of str or device, optional
            Computational qubits of the result. Other devices stay in dressed
            level 0. The default is every gate-set qubit.
        policy : {"asap", "serial"}, default "asap"
            Scheduling policy.
        """
        circuit = self._circuit(circuit)
        order = self.qubits if qubits is None else tuple(resolve_label(q) for q in qubits)
        sequence, placements, global_phase = self._compile(circuit, policy)
        solver_sequence = self._on_solver(sequence)
        ops = list(solver_sequence.scheduled_ops)
        total = solver_levels(self._lab_problem().engine_result).sum(axis=1)
        idle = self._idle_of()
        staged: dict[tuple[str, tuple[str, ...]], GatePropagator] = {}
        # A schedule without traced phases is fixed, so its solves run once, also inside jax.jit, and are cached.
        fixed = not self._traced and not contains_tracer([getattr(op, "phase_offset", None) for op in ops])

        def solve(target: "QuantumSequence", tlist: list[float], **kwargs: Any) -> Any:
            def matrix() -> Any:
                return target.propagator(tlist=tlist, frame=self.frame, options=self.options, dissipation=False,
                                         backend=self.backend, **kwargs).matrix

            return outside_trace(matrix) if fixed else matrix()

        shadow: list[Any] = []

        def concrete_sequence() -> Any:
            """The schedule with its traced RZ angles at zero: the same pulses where no traced angle reaches them."""
            if not shadow:
                shadow.append(self._on_solver(self._compile(circuit, policy, concrete=True)[0]))
            return shadow[0]

        supports = self._program_supports(solver_sequence, ops, placements)
        instances = []
        for key, first, count in placements:
            if not count:
                continue
            placed = ops[first:first + count]
            fields = None if supports is None else supports[first:first + count]
            start, stop, template = self._window(key, placed, fields)
            offsets: dict[str, float] = {}
            for op, reference in zip(placed, template):
                if op.frame is not None:
                    offsets[op.frame] = _value(op.phase_offset) - _value(reference.phase_offset)
            instances.append((start, stop, key, offsets))
        instances.sort(key=lambda item: item[0])
        segments: list[list[Any]] = []
        for instance in instances:
            if segments and instance[0] < max(item[1] for item in segments[-1]) - 1e-12:
                segments[-1].append(instance)
            else:
                segments.append([instance])
        duration = max([float(sequence.total_duration), *(item[1] for item in instances)])
        chip, embedding = self._overlap_space(_most_at_once([item[:2] for item in instances]))
        if embedding is not None:
            # Gates at once need more excitations than the cached gates. Composed on the K space, each window would
            # drop the population above K at its end, and the dropped amplitudes add up over later windows.
            columns, energies = self._states(order, chip=chip)
            xp = concrete_array_module(embedding, columns)
            matrix = solve(self._on_solver(sequence, chip), [0.0, duration], columns=xp.hstack([embedding, columns]))
            matrix = concrete_array_module(matrix).asarray(matrix)
            result = embedding.conj().T @ matrix[:, :embedding.shape[1]]
            block = project_computational(matrix[:, embedding.shape[1]:], columns, energies, 0.0, duration, order)
            solves = 1
        elif supports is not None and signal_check(self.chip):
            # A later gate can change an earlier field, even with no overlap. No segment key
            # captures this dependence on the entire circuit.
            result = solve(solver_sequence, [0.0, duration])
            columns, energies = self._states(order)
            block = project_computational(result @ columns, columns, energies, 0.0, duration, order)
            solves = 1
        else:
            result = np.eye(total.size, dtype=complex)
            cursor = 0.0
            solves = 0
            for segment in segments:
                start = segment[0][0]
                stop = max(item[1] for item in segment)
                if start > cursor:
                    result = idle(start - cursor) @ result
                # Traced chip values make every gate solve at its placement, so its entry would go unused.
                entry = self._entry(segment[0][2], staged) if len(segment) == 1 and not self._traced_chip else None
                if entry is not None and entry.covariant:
                    matrix = entry.placed(start, segment[0][3], total, idle)
                elif contains_tracer([item[3] for item in segment]):
                    # A traced angle keys no cache, so each trace solves this placement again.
                    matrix = solver_sequence.propagator(tlist=[start, stop], frame=self.frame, options=self.options,
                                                        dissipation=False, backend=self.backend).matrix
                    solves += 1
                else:
                    cache_key = tuple((round(item[0], 9), item[2], tuple(sorted((k, round(v, 12))
                                                                                 for k, v in item[3].items())))
                                      for item in segment)
                    matrix = self._placed.get(cache_key)
                    if matrix is None:
                        if fixed or self._traced:
                            matrix = solve(solver_sequence, [start, stop])
                        else:
                            # Only RZ angles are traced, and none reaches these gates, so the schedule with the
                            # angles at zero gives their propagator, solved once and cached.
                            matrix = outside_trace(lambda: concrete_sequence().propagator(
                                tlist=[start, stop], frame=self.frame, options=self.options, dissipation=False,
                                backend=self.backend).matrix)
                        solves += 1
                        if not contains_tracer(matrix):
                            matrix = self._placed[cache_key] = np.asarray(matrix)
                result = matrix @ result
                cursor = stop
            if duration > cursor:
                result = idle(duration - cursor) @ result
            columns, energies = self._states(order)
            block = project_computational(result @ columns, columns, energies, 0.0, duration, order)
        frame_offsets = self._offsets(sequence)
        correction = self._frame_correction(order, frame_offsets) * _phase_factor(global_phase)
        xp = concrete_array_module(block.matrix, correction)
        return CircuitUnitary(full=result, computational=correction[:, None] * xp.asarray(block.matrix),
                              leakage=xp.asarray(block.leakage), frame_offsets=frame_offsets, duration=duration,
                              qubits=order, ideal=self.ideal(circuit, qubits=order), solves=solves)

    @staticmethod
    def _frame_correction(order: Sequence[str], offsets: Mapping[str, float]) -> np.ndarray:
        """Diagonal of ``Π_q RZ_q(-F_q)`` on computational states, first qubit most significant."""
        xp = concrete_array_module(offsets)
        diagonal = xp.ones(1, dtype=complex)
        for qubit in order:
            angle = -offsets.get(qubit, 0.0)
            diagonal = xp.kron(diagonal, xp.array([xp.exp(-0.5j * angle), xp.exp(0.5j * angle)]))
        return diagonal

    def initial_state(self, bits: Any) -> Any:
        """Return the chip state of a dressed computational bit string, in the gauge of ``chip.state()``.

        Parameters
        ----------
        bits : str or sequence of int
            One bit per gate-set qubit, first qubit first.
        """
        mapping = self._bits(bits, self.qubits)
        return self.chip.state(mapping)

    @staticmethod
    def _bits(bits: Any, order: Sequence[str]) -> dict[Any, int]:
        values = [int(b) for b in (bits if not isinstance(bits, str) else list(bits))]
        if len(values) != len(order) or any(b not in (0, 1) for b in values):
            raise ValueError(f"Expected {len(order)} bits for {list(order)}; got {bits!r}.")
        return dict(zip(order, values))

    def run(
        self,
        circuit: Iterable[Any],
        initial: Any = None,
        *,
        qubits: Sequence[Any] | None = None,
        policy: str = "asap",
        dissipation: bool = True,
    ) -> CircuitRun:
        """Run a circuit's pulse schedule on the chip and return the computational state.

        ``chip.run(circuit)`` calls this method of ``chip.pulse_gateset``.

        The schedule runs with the gate-set solver settings. Under an
        automatic cutoff, a schedule with up to ``m`` gates at once solves
        with ``m - 1`` more excitations. As in :meth:`unitary`, a gate lasts
        until its last delivered field. The final state is mapped into the
        computational frame with the virtual-Z correction.

        Parameters
        ----------
        circuit : iterable of instructions
            As for :meth:`schedule`.
        initial : str, tuple of bits, array_like, or qutip.Qobj, optional
            Bit string, unit-norm ket or positive semidefinite density matrix
            of trace one in the dressed computational basis of dimension
            ``2^n``. The default is all zeros.
        qubits : sequence of str or device, optional
            Computational qubits. Other devices start and are read in dressed
            level 0. The default is every gate-set qubit. This sets the order of
            the result only: a qutip-qip circuit's qubit ``i`` is still the gate
            set's ``qubits[i]``.
        policy : {"asap", "serial"}, default "asap"
            Scheduling policy.
        dissipation : bool, default True
            Include the chip's collapse channels. The solve then evolves the
            start density matrix.
        """
        order = self.qubits if qubits is None else tuple(resolve_label(q) for q in qubits)
        circuit = self._circuit(circuit)
        sequence, placements, global_phase = self._compile(circuit, policy)
        solver_sequence, duration, columns, mapping, _ = self._readout(sequence, placements, global_phase, order)
        initial = _register_state("0" * len(order) if initial is None else initial, len(order))
        ideal = self._ideal_output(circuit, order, initial)
        if duration <= 0.0:
            # Only virtual gates: no time passes, so the frame correction is the whole circuit.
            if initial.ndim == 1:
                state = mapping @ (columns @ initial)
            else:
                step = mapping @ columns
                state = step @ initial @ step.conj().T
            xp = concrete_array_module(state)
            populations = squared_magnitude(state) if initial.ndim == 1 else xp.real(xp.diag(state))
            return CircuitRun(state=state, probabilities=self._probabilities(populations, order),
                              leakage=_value(1.0 - populations.sum()), ideal=ideal)
        open_system = dissipation and bool(_static_problem(solver_sequence._chip, dissipation=True)
                                           .engine_result.collapse_terms)
        if initial.ndim == 1 and not open_system:
            propagator = solver_sequence.propagator(tlist=[0.0, duration], columns=columns @ initial[:, None],
                                                    frame=self.frame, options=self.options, dissipation=False,
                                                    backend=self.backend)
            xp = concrete_array_module(propagator.matrix, mapping)
            state = mapping @ xp.asarray(propagator.matrix)[:, 0]
            populations = squared_magnitude(state)
            return CircuitRun(state=state, probabilities=self._probabilities(populations, order),
                              leakage=_value(1.0 - populations.sum()), result=propagator, ideal=ideal)
        rho = initial if initial.ndim == 2 else np.outer(initial, initial.conj())
        start = columns @ rho @ columns.conj().T
        if open_system:
            # Only the start density matrix evolves, a d² vector instead of the d² × d² superoperator.
            result = solver_sequence.propagator(tlist=[0.0, duration], columns=start.reshape(-1, 1, order="F"),
                                                frame=self.frame, options=self.options, dissipation=True,
                                                backend=self.backend)
            xp = concrete_array_module(result.matrix, mapping)
            d = start.shape[0]
            final = xp.asarray(result.matrix)[:, 0].reshape(d, d, order="F")
        else:
            result = solver_sequence.propagator(tlist=[0.0, duration], frame=self.frame, options=self.options,
                                                dissipation=False, backend=self.backend)
            xp = concrete_array_module(result.matrix, mapping)
            unitary = xp.asarray(result.matrix)
            final = unitary @ start @ unitary.conj().T
        state = mapping @ final @ mapping.conj().T
        populations = xp.real(xp.diag(state))
        return CircuitRun(state=state, probabilities=self._probabilities(populations, order),
                          leakage=_value(1.0 - populations.sum()), result=result, ideal=ideal)

    def _ideal_output(self, circuit: list[Any], order: Sequence[str], initial: np.ndarray) -> np.ndarray | None:
        """Return the normalized ideal output on the qubits in ``order``, or None when it has no weight.

        The other qubits that the circuit's gates act on start in |0>, and the
        output keeps the part with them in |0>, as :meth:`run` reads them.
        """
        read = len(order)
        parts = [part for instruction in circuit
                 for part in self._ideal_parts(instruction, (*order, *(q for q in self.qubits if q not in order)))]
        # Unread qubits that no gate acts on stay in |0>, so they are left out.
        active = sorted({position for _, positions in parts for position in positions if position >= read})
        place = {position: read + index for index, position in enumerate(active)}
        parts = [(matrix, [place.get(position, position) for position in positions]) for matrix, positions in parts]
        count = read + len(active)

        def evolve(vector: np.ndarray) -> np.ndarray:
            # Each gate acts on its own qubit axes, so the cost follows one ket, not a full unitary.
            tensor = np.zeros(2 ** count, dtype=complex)
            tensor[::2 ** len(active)] = vector
            tensor = tensor.reshape((2,) * count)
            for matrix, positions in parts:
                tensor = _apply_gate(tensor, matrix, positions)
            return tensor.reshape(len(vector), -1)[:, 0]

        xp = concrete_array_module([matrix for matrix, _ in parts])
        if initial.ndim == 1:
            kept = evolve(initial)
            weight = xp.real(xp.vdot(kept, kept))
            if xp is not np:
                # A traced weight has no value to test, so the kept part is normalized as it stands.
                return kept / xp.sqrt(weight)
            return kept / np.sqrt(weight) if weight > 1e-12 else None
        # A density matrix evolves as the sum of its eigenvectors, weighted by their populations. Every positive
        # population counts, since the kept part can be a small fraction of the input; negative ones are roundoff.
        values, vectors = np.linalg.eigh((initial + initial.conj().T) / 2)
        output = np.zeros(initial.shape, dtype=complex)
        for value, vector in zip(values, vectors.T):
            if value > 0:
                branch = evolve(np.sqrt(value) * vector)
                output = output + xp.outer(branch, branch.conj())
        weight = xp.real(xp.trace(output))
        if xp is not np:
            return output / weight
        return output / weight if weight > 1e-12 else None

    def _readout(self, sequence: "QuantumSequence", placements: Sequence[tuple[Any, int, int]], global_phase: float,
                 order: Sequence[str]) -> tuple["QuantumSequence", float, np.ndarray, np.ndarray, np.ndarray | None]:
        """Return the solver sequence, its duration, the computational columns, the readout map, and the embedding.

        The sequence runs on the solver chip, or on a larger space when gates
        run at the same time (see :meth:`_overlap_space`). The embedding then
        puts the solver coordinates into it. The readout map takes the final
        lab-frame state to computational amplitudes, with the dressed phases
        and the virtual-Z correction removed.
        """
        solver_sequence = self._on_solver(sequence)
        ops = list(solver_sequence.scheduled_ops)
        # Every pulse belongs to a gate, so the gates' windows reach the last delivered field.
        supports = self._program_supports(solver_sequence, ops, placements)
        windows = [self._window(key, ops[first:first + count],
                                None if supports is None else supports[first:first + count])[:2]
                   for key, first, count in placements if count]
        duration = max([float(sequence.total_duration), *(stop for _, stop in windows)])
        chip, embedding = self._overlap_space(_most_at_once(windows), stacklevel=4)
        if embedding is not None:
            solver_sequence = self._on_solver(sequence, chip)
        columns, energies = self._states(order, chip=None if embedding is None else chip)
        correction = self._frame_correction(order, self._offsets(sequence)) * _phase_factor(global_phase)
        mapping = correction[:, None] * np.exp(2j * np.pi * energies * duration)[:, None] * columns.conj().T
        return solver_sequence, duration, columns, mapping, embedding

    @staticmethod
    def _probabilities(populations: np.ndarray, order: Sequence[str]) -> dict[str, float]:
        return {"".join(map(str, bits)): _value(populations[i])
                for i, bits in enumerate(itertools.product((0, 1), repeat=len(order)))}

    # ----------------------------------------------------------------- report

    def describe(self) -> str:
        """Return one line per native: name, qubits, duration, infidelity, leakage, and status."""
        self._sync_chip()
        lines = [f"PulseGateSet on {', '.join(self.qubits)}; solver {self.frame} frame, "
                 f"{'product space' if self.cutoff is None else f'ExcitationCutoff({self.cutoff})'}"]
        lines.append(f"{'gate':>8s} {'qubits':>12s} {'ns':>7s} {'1 - F_avg':>10s} {'leakage':>9s}  status")
        for key, native in self._natives.items():
            calibration = self._calibrations.get(key)
            if calibration is None:
                lines.append(f"{native.name:>8s} {','.join(native.qubits):>12s} {'':>7s} {'-':>10s} {'-':>9s}  "
                             "uncalibrated")
                continue
            status = calibration.status
            lines.append(f"{native.name:>8s} {','.join(native.qubits):>12s} {calibration._nominal_duration:7.1f} "
                         f"{calibration.infidelity:10.2e} {calibration.leakage:9.1e}  {status}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"PulseGateSet(qubits={self.qubits}, natives={[f'{n}{q}' for n, q in self._natives]})"


def _keeps_windows(chip: "Chip", kind: str, index: int, name: str) -> bool:
    """Whether a chip parameter leaves the time windows of delivered fields fixed by its structure.

    Device, coupling and port values set the Hamiltonian and the loss, and the
    built-in gains and crosstalks scale and turn copies of a signal. A drive
    that builds its own signal and other transforms can move it in time.
    """
    from quchip.control.drive import BaseDrive
    from quchip.control.equipment import CrosstalkMatrix
    from quchip.control.signal import Crosstalk, Gain

    if kind in ("device", "coupling", "port"):
        return True
    equipment = chip.control_equipment
    assert equipment is not None
    if kind == "drive":
        return type(equipment.lines[index]).signal is BaseDrive.signal
    transform = equipment.signal_chain[index]
    return (type(transform) is Gain and name == "factor") or (
        type(transform) in (Crosstalk, CrosstalkMatrix) and name in ("beta", "theta"))


def _native_path(key: tuple[str, tuple[str, ...]]) -> str:
    """Return the ``NAME[q0,q1]`` prefix of a native's paths."""
    return f"{key[0]}[{','.join(key[1])}]"


def _parse_native_path(path: str) -> tuple[tuple[str, tuple[str, ...]], str]:
    """Split ``NAME[q0,q1].field`` into the native's key and the field."""
    name, _, rest = path.partition("[")
    qubits, _, field = rest.partition("].")
    return (name, tuple(qubits.split(","))), field


class _ChipWithoutEquipment:
    """The chip as its serialization reads it, without the control equipment."""

    control_equipment = None

    def __init__(self, chip: "Chip") -> None:
        self._chip = chip

    def __getattr__(self, name: str) -> Any:
        return getattr(self._chip, name)


def _transform_field(value: Any) -> str:
    """Key array fields by shape, dtype and bytes, independent of NumPy's display settings."""
    from quchip.utils.values import value_fingerprint

    try:
        return repr(value_fingerprint(value))
    except ValueError:
        # An object array stores pointers. Follow the entries, including in a mixed container.
        if isinstance(value, np.ndarray) and value.dtype.hasobject:
            return repr((value.shape, value.dtype.str, _transform_field(value.tolist())))
        if isinstance(value, (list, tuple)):
            return repr((type(value), tuple(map(_transform_field, value))))
        if isinstance(value, dict):
            return repr({k: _transform_field(v) for k, v in value.items()})
        return repr(value)


def _chip_fingerprint(chip: "Chip") -> str:
    """Return a digest of the chip's definition, so that an in-place change can be noticed.

    A signal transform without a saved form enters as its type and its field values, since the digest only has to
    change when the chip does.
    """
    equipment = chip.control_equipment
    if equipment is None or all(transform._serializable for transform in equipment.signal_chain):
        data = chip.to_dict()
    else:
        from quchip.chip.serialization import serialize_chip
        from quchip.declarative.parameters import authored_component_values

        data = serialize_chip(_ChipWithoutEquipment(chip))  # type: ignore[arg-type]
        # Even a field excluded from serialization can affect the delivered pulse.
        chain = [
            transform.to_dict() if transform._serializable else {
                "type": type(transform)._type_key(),
                "fields": {k: _transform_field(v) for k, v in authored_component_values(transform).items()},
            }
            for transform in equipment.signal_chain
        ]
        data["control_equipment"] = {"lines": [line.to_dict() for line in equipment.lines], "signal_chain": chain}
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=repr).encode()).hexdigest()
