"""Calibration experiments of a single-qubit DRAG gate.

Every experiment is a ladder of circuits in pairs whose ideal outcomes are
symmetric about 1/2, so the difference of a pair is first-order free of state
preparation and measurement offsets. The scale of a pair signal, the readout
contrast times the polarization of the prepared state, is measured by a
reference pair: the zero-delay Ramsey pair for the gate qubit, and a doubled
preparation pulse for each victim. Circuits of a ladder share their prefix
and run in one pass.

=============  ==========================================================  =====================================
Experiment     Circuits                                                    Pair signal, first order
=============  ==========================================================  =====================================
amplitude      ``SX^(4n+1)`` and ``SX^(4n+3)``                             ``sin(N pi eps / 2)``, rotation error
drag           ``SX [SX Z(pi) SX Z(-pi)]^n Z(+-pi/2) SX``                   grows with ``n`` for a phase error
ramsey         ``SX, idle tau, Z(k pi/2), SX``, tau = 0 and the delays     quadratures of ``2 pi (f - f_frame) tau``
victim         ``Z_v(phi) SX_v, [SX_q Z_q(a)]^N``, measure ``v``           ``sin(N theta)`` along the leaked axis
               reference ``SX_v Z_v(k pi) SX_v``                           scale of the victim's signals
leakage        ``SX^(4n)``, three-state readout                            population of level 2
=============  ==========================================================  =====================================

``Z(theta)`` is a virtual Z rotation of the gate qubit's frame by ``theta``.
The Ramsey circuits run on the gate qubit and its coupling neighbours; the
others run on the gate's patch, which also holds the devices the gate reaches.

The victim experiment prepares the neighbour ``v`` on the equator at the
azimuth ``phi`` in ``0, pi/2, pi, 3pi/2`` and plays the gate ``N`` times. The
gate's tones reach ``v`` at the carrier, whose phase in the frame of ``v``
advances by ``a = 2 pi (f_frame - f_v) T`` over each gate of duration ``T``.
A virtual Z by ``a`` on the gate qubit's frame after every gate keeps the
leaked rotation axis fixed, so the leaked angle ``theta`` adds up to
``N theta`` and the shot noise of its estimate falls as ``1/N``. Trains longer
than a few gates lose this coherence to the static ZZ between the qubit and
``v``, which shifts ``v`` while the qubit is excited. The shortest train
must keep ``N |theta|`` below ``pi / 2``, where ``sin`` is single valued; a
first train of one gate does so for any leak below 90 degrees.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from quchip.rl._engine import Evolution, Idle, Pulse, VirtualZ

__all__ = ["ExperimentPlan", "run_experiments"]


@dataclass(frozen=True)
class ExperimentPlan:
    """Circuits that a calibration step runs for each qubit.

    Parameters
    ----------
    amplitude : tuple of int, default=(0, 1, 2, 4, 8, 16)
        Values of ``n`` of the amplitude ladder ``SX^(4n+1)``, ``SX^(4n+3)``.
    drag : tuple of int, default=(0, 1, 2, 4, 8, 16)
        Values of ``n`` of the DRAG ladder.
    ramsey : tuple of float, default=(250.0, 1000.0, 4000.0, 16000.0)
        Ramsey delays in ns. A zero delay is always added as the phase
        reference, and each delay is read in both quadratures.
    victims : bool, default=False
        Run the victim experiment on the gate qubit's neighbours. An
        environment runs it for tasks with cancellation knobs only.
    victim_gates : tuple of int, default=(1, 4)
        Numbers ``N`` of phase-aligned gates in the victim experiment. Longer
        trains, such as ``(1, 4, 16)``, suit chips whose static ZZ is well
        below ``1 / (2 pi N T)``, such as chips with parked tunable couplers.
        The shortest train sets the largest leak that the estimate resolves,
        ``|theta| < pi / (2 N)``.
    leakage : tuple of int, default=()
        Values of ``n`` of the leakage ladder ``SX^(4n)``; empty skips it.
    shots : int, default=256
        Repetitions of every circuit. ``0`` records exact probabilities.
    """

    amplitude: tuple[int, ...] = (0, 1, 2, 4, 8, 16)
    drag: tuple[int, ...] = (0, 1, 2, 4, 8, 16)
    ramsey: tuple[float, ...] = (250.0, 1000.0, 4000.0, 16000.0)
    victims: bool = False
    victim_gates: tuple[int, ...] = (1, 4)
    leakage: tuple[int, ...] = ()
    shots: int = 256

    def __post_init__(self) -> None:
        for name in ("amplitude", "drag", "leakage"):
            values = tuple(int(v) for v in getattr(self, name))
            if any(v < 0 for v in values) or len(set(values)) != len(values):
                raise ValueError(f"{name} needs distinct nonnegative integers.")
            object.__setattr__(self, name, tuple(sorted(values)))
        gates = tuple(int(v) for v in self.victim_gates)
        if not gates or any(v < 1 for v in gates) or len(set(gates)) != len(gates):
            raise ValueError("victim_gates needs distinct positive integers.")
        object.__setattr__(self, "victim_gates", tuple(sorted(gates)))
        delays = tuple(sorted(float(v) for v in self.ramsey))
        if any(v <= 0 for v in delays):
            raise ValueError("Ramsey delays must be positive (ns).")
        object.__setattr__(self, "ramsey", delays)
        if isinstance(self.shots, bool) or int(self.shots) != self.shots or self.shots < 0:
            raise ValueError("shots must be a nonnegative integer.")

    def signal_count(self, victims: int = 0) -> int:
        """Number of pair signals per qubit.

        Parameters
        ----------
        victims : int, default=0
            Number of victim slots of the qubit.
        """
        ramsey = 2 * (len(self.ramsey) + 1) if self.ramsey else 0
        return (len(self.amplitude) + len(self.drag) + ramsey + len(self.leakage)
                + ((2 * len(self.victim_gates) + 1) * victims if self.victims else 0))

    def circuit_count(self, victims: int = 0) -> int:
        """Number of circuits per qubit, each run ``shots`` times.

        Parameters
        ----------
        victims : int, default=0
            Number of victims of the qubit.
        """
        ramsey = 4 * (len(self.ramsey) + 1) if self.ramsey else 0
        return (2 * len(self.amplitude) + 2 * len(self.drag) + ramsey + len(self.leakage)
                + ((4 * len(self.victim_gates) + 2) * victims if self.victims else 0))


class _Recorder:
    """Turns final states into recorded outcome frequencies."""

    def __init__(self, processor: Any, shots: int, rng: np.random.Generator) -> None:
        self.processor = processor
        self.shots = int(shots)
        self.rng = rng

    def __call__(self, evolution: Evolution, device: str, outcome: int = 1) -> float:
        probabilities = evolution.patch.populations(evolution.rho, [device])
        counts = self.processor.readout.sample(probabilities, [device], self.shots, self.rng)
        total = float(np.sum(counts))
        return float(counts[outcome] / total) if total > 0 else 0.0


SX = Pulse("sx")
PREP = Pulse("prep")


def _amplitude(start: Evolution, record: _Recorder, qubit: str, ladder: Sequence[int]) -> np.ndarray:
    wanted = {4 * n + 1 for n in ladder} | {4 * n + 3 for n in ladder}
    values: dict[int, float] = {}
    evolution = start.branch()
    for count in range(1, max(wanted) + 1):
        evolution.apply(SX)
        if count in wanted:
            values[count] = record(evolution, qubit)
    return np.array([values[4 * n + 1] - values[4 * n + 3] for n in ladder])


def _drag(start: Evolution, record: _Recorder, qubit: str, ladder: Sequence[int]) -> np.ndarray:
    out = {}
    evolution = start.branch().apply(SX)
    for block in range(max(ladder) + 1):
        if block in ladder:
            plus = record(evolution.branch().apply(VirtualZ(qubit, math.pi / 2), SX), qubit)
            minus = record(evolution.branch().apply(VirtualZ(qubit, -math.pi / 2), SX), qubit)
            out[block] = plus - minus
        if block < max(ladder):
            evolution.apply(SX, VirtualZ(qubit, math.pi), SX, VirtualZ(qubit, -math.pi))
    return np.array([out[n] for n in ladder])


def _ramsey(start: Evolution, record: _Recorder, qubit: str, delays: Sequence[float]) -> np.ndarray:
    sines, cosines = [], []
    evolution = start.branch().apply(SX)
    elapsed = 0.0
    for delay in (0.0, *delays):
        evolution.apply(Idle(delay - elapsed))
        elapsed = delay
        quarter = [record(evolution.branch().apply(VirtualZ(qubit, k * math.pi / 2), SX), qubit) for k in range(4)]
        sines.append(quarter[1] - quarter[3])
        cosines.append(quarter[0] - quarter[2])
    return np.array(sines + cosines)


def _victim(start: Evolution, record: _Recorder, qubit: str, victim: str, gates: Sequence[int],
            step: float) -> np.ndarray:
    """Return the reference pair, then the two quadrature pairs of each train."""
    reference = (record(start.branch().apply(PREP, PREP), victim)
                 - record(start.branch().apply(PREP, VirtualZ(victim, math.pi), PREP), victim))
    values = np.zeros((len(gates), 4))
    for quarter in range(4):
        evolution = start.branch().apply(VirtualZ(victim, quarter * math.pi / 2), PREP)
        for count in range(1, max(gates) + 1):
            evolution.apply(SX)
            if count in gates:
                values[gates.index(count), quarter] = record(evolution, victim)
            if count < max(gates):
                evolution.apply(VirtualZ(qubit, step))
    pairs = np.stack([values[:, 0] - values[:, 2], values[:, 1] - values[:, 3]], axis=1)
    return np.concatenate([[reference], pairs.ravel()])


def _leakage(start: Evolution, record: _Recorder, qubit: str, ladder: Sequence[int]) -> np.ndarray:
    wanted = {4 * n for n in ladder}
    values: dict[int, float] = {}
    evolution = start.branch()
    for count in range(0, max(wanted) + 1):
        if count:
            evolution.apply(SX)
        if count in wanted:
            values[count] = record(evolution, qubit, outcome=2)
    return np.array([values[4 * n] for n in ladder])


def run_experiments(processor: Any, qubit: str, knobs: Any, plan: ExperimentPlan, rng: np.random.Generator, *,
                    victims: Sequence[str] = (), victim_knobs: Mapping[str, Any] | None = None,
                    shots: int | None = None) -> dict[str, np.ndarray]:
    """Run the plan's circuits for one qubit and return the pair signals.

    Parameters
    ----------
    processor : Processor
        Simulated processor.
    qubit : str
        Gate qubit.
    knobs : GateKnobs
        Settings of the qubit's SX gate.
    plan : ExperimentPlan
        Circuits to run.
    rng : numpy.random.Generator
        Random generator of the shot stream.
    victims : sequence of str, optional
        Neighbours probed by the victim experiment.
    victim_knobs : mapping, optional
        Settings of each victim's preparation gate, required for every
        victim when ``plan.victims`` is set.
    shots : int or None, default=None
        Repetitions per circuit; ``None`` uses ``plan.shots``.

    Returns
    -------
    dict
        Pair signals of each experiment. ``"victim:<label>"`` holds the
        reference pair, then the two quadrature pairs of each train.
    """
    victim_knobs = dict(victim_knobs or {})
    missing = [v for v in victims if v not in victim_knobs] if plan.victims else []
    if missing:
        raise ValueError(f"victim_knobs needs the preparation settings of {missing}.")
    record = _Recorder(processor, plan.shots if shots is None else shots, rng)
    gates = {"sx": (qubit, knobs)}
    devices = processor.patch_devices(qubit, [(qubit, knobs)])
    start = processor.evolution(devices, gates)
    out: dict[str, np.ndarray] = {}
    if plan.amplitude:
        out["amplitude"] = _amplitude(start, record, qubit, plan.amplitude)
    if plan.drag:
        out["drag"] = _drag(start, record, qubit, plan.drag)
    if plan.ramsey:
        # Idles run on the coupling neighbourhood only: exact idles cost the cube of the patch's block size.
        local = processor.evolution(processor.patch_devices(qubit), gates)
        out["ramsey"] = _ramsey(local, record, qubit, plan.ramsey)
    if plan.leakage:
        out["leakage"] = _leakage(start, record, qubit, plan.leakage)
    if plan.victims:
        for victim in victims:
            prep = victim_knobs[victim]
            # The victim's preparation runs on the gate's patch; its leaks onto other devices are dropped.
            patch_devices = devices if victim in devices else (*devices, victim)
            evolution = processor.evolution(patch_devices, {"sx": (qubit, knobs), "prep": (victim, prep)})
            step = 2.0 * math.pi * (knobs.frequency - prep.frequency) * processor.duration
            out[f"victim:{victim}"] = _victim(evolution, record, qubit, victim, plan.victim_gates, step)
    return out
