"""Random transmon chips with fabrication disorder, crosstalk and noise.

Priors are stated as measured quantities and converted to quchip parameters.
In quchip's ladder model a qubit with mean bath occupation ``n`` relaxes at
``(2 n + 1) / T1_param`` and loses coherence at
``(2 n + 1) / (2 T1_param) + gamma_phi``. A measured relaxation time
``T1``, coherence time ``T2`` (with ``T2 <= 2 T1``) and excited-state
population ``p`` therefore give ``n = p / (1 - 2 p)``,
``T1_param = T1 (2 n + 1)`` and ``gamma_phi = 1/T2 - 1/(2 T1)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from quchip.rl.readout import ReadoutModel, assignment_matrix

__all__ = ["DevicePriors", "Nominal", "random_chip"]


@dataclass(frozen=True)
class DevicePriors:
    """Distributions of the parameters of a random chip.

    Ranges are ``(low, high)`` pairs; times are in ns, frequencies in GHz.

    Parameters
    ----------
    frequencies : tuple of float, default=(5.0, 5.11, 5.22)
        Design frequencies, repeated along the lattice.
    frequency_spread : float, default=0.01
        Standard deviation of the fabrication disorder of each frequency.
    neighbour_detuning : tuple of float or None, default=None
        If set, every coupling neighbour of a centre qubit sits at a detuning
        whose magnitude is drawn from this range, with a random sign. This
        replaces the design plan for those neighbours. Adjacent centres are
        placed one after the other; only a pair whose qubits were both placed
        before, such as the last pair of a ring of centres, can fall outside
        the range.
    anharmonicity : float, default=-0.3
        Design anharmonicity.
    anharmonicity_spread : float, default=0.005
        Standard deviation of the anharmonicity disorder.
    coupling : tuple of float, default=(0.002, 0.004)
        Range of the exchange coupling ``g``.
    crosstalk : tuple of float or None, default=(-50.0, -25.0)
        Range of the line-to-line crosstalk amplitude in dB between
        neighbouring qubits, drawn uniformly in dB, with a uniform phase.
        ``None`` disables crosstalk.
    crosstalk_decay : float, default=10.0
        Further attenuation in dB per extra coupling hop. Lines more than
        three hops apart do not couple.
    t1 : tuple of float or None, default=(50e3, 300e3)
        Range of the measured T1, drawn log-uniformly. ``None`` disables
        decoherence.
    t2_ratio : tuple of float, default=(0.5, 1.5)
        Range of the measured ``T2 / T1``; values are capped at 1.95.
    excited_population : tuple of float, default=(0.001, 0.05)
        Range of the measured thermal excited-state population, drawn
        log-uniformly.
    readout : bool, default=True
        Draw readout errors: ``P(1|0)`` in 0.5-2 %, ``P(0|1)`` in 1-5 %,
        ``P(1|2)`` in 5-15 % and ``P(0|2)`` of 1 %.
    gain_spread : float, default=0.03
        Relative standard deviation of each line's gain.
    spectroscopy : float, default=2e-4
        Standard deviation of the coarse frequency estimate that seeds the
        calibration (200 kHz).
    levels : int, default=3
        Transmon levels kept.

    Notes
    -----
    The defaults follow published transmon processors: frequencies near
    5 GHz with about 300 MHz anharmonicity and a few MHz of coupling;
    microwave crosstalk between -50 and -25 dB;
    T1 of 50-300 us; readout errors of a few percent with ``P(0|1) > P(1|0)``.
    Crosstalk matters only near frequency collisions, which the
    ``neighbour_detuning`` range controls. With fixed couplings of a few MHz,
    a neighbour near collision hybridizes with the qubit, and the gate then
    rotates the neighbour by an amount that depends on the qubit's state,
    which no cancellation tone removes. Chips with tunable couplers park them
    at a residual exchange of a fraction of a MHz, such as
    ``coupling=(0.0001, 0.0005)``; microwave crosstalk then dominates the
    neighbour errors of single-qubit gates.
    """

    frequencies: tuple[float, ...] = (5.0, 5.11, 5.22)
    frequency_spread: float = 0.01
    neighbour_detuning: tuple[float, float] | None = None
    anharmonicity: float = -0.3
    anharmonicity_spread: float = 0.005
    coupling: tuple[float, float] = (0.002, 0.004)
    crosstalk: tuple[float, float] | None = (-50.0, -25.0)
    crosstalk_decay: float = 10.0
    t1: tuple[float, float] | None = (50e3, 300e3)
    t2_ratio: tuple[float, float] = (0.5, 1.5)
    excited_population: tuple[float, float] = (0.001, 0.05)
    readout: bool = True
    gain_spread: float = 0.03
    spectroscopy: float = 2e-4
    levels: int = 3


@dataclass(frozen=True)
class Nominal:
    """What an experimentalist knows about a chip before calibrating its gates.

    Parameters
    ----------
    frequencies : dict
        Coarse 0-1 frequency estimate of each qubit in GHz.
    anharmonicity : float
        Design anharmonicity in GHz.
    t1, t2 : dict
        Measured relaxation and coherence times in ns, or ``None``.
    readout : ReadoutModel
        Measured readout assignment.
    edges : tuple of (str, str)
        Coupled qubit pairs.
    coupling : float
        Design exchange coupling in GHz.
    levels : int
        Transmon levels.
    """

    frequencies: dict[str, float]
    anharmonicity: float
    t1: dict[str, float | None] = field(default_factory=dict)
    t2: dict[str, float | None] = field(default_factory=dict)
    readout: ReadoutModel = field(default_factory=ReadoutModel)
    edges: tuple[tuple[str, str], ...] = ()
    coupling: float = 0.0
    levels: int = 3

    def contrast(self, qubit: str) -> float:
        """Return the readout contrast ``1 - P(1|0) - P(0|1)`` of a qubit.

        Parameters
        ----------
        qubit : str
            Qubit label.
        """
        matrix = self.readout.matrix(qubit)
        return 1.0 - float(matrix[1, 0] + matrix[0, 1])

    def decay(self, qubit: str, duration: float) -> float:
        """Return the decay per gate of a qubit's pair signals, from its measured ``T1`` and ``T2``.

        Parameters
        ----------
        qubit : str
            Qubit label.
        duration : float
            Gate duration in ns.
        """
        from quchip.rl.estimators import signal_decay

        return signal_decay(self.t1.get(qubit), self.t2.get(qubit), duration)

    def chip(self) -> Any:
        """Return the nominal chip.

        The chip has the design anharmonicity and coupling, unit line gains,
        no crosstalk and no decoherence. Its bare frequencies are set so that
        each qubit's 0-1 frequency, with the others in 0, equals the coarse
        estimate.
        """
        from quchip import Capacitive, ChargeDrive, Chip, DuffingTransmon
        from quchip.rl.processor import _match_frequencies

        devices: list[Any] = [DuffingTransmon(freq=f, anharmonicity=self.anharmonicity, levels=self.levels,
                                              label=label) for label, f in self.frequencies.items()]
        index = {d.label: d for d in devices}
        couplings: list[Any] = [Capacitive(index[a], index[b], g=self.coupling, label=f"c{a[1:]}_{b[1:]}")
                     for a, b in self.edges]
        chip = Chip(devices, couplings or None, frame="rotating")
        chip.wire(*[ChargeDrive(d, label=f"xy{d.label[1:]}") for d in devices])
        return _match_frequencies(chip, self.frequencies)


def lattice_edges(topology: str, size: int) -> list[tuple[int, int]]:
    """Return the coupled index pairs of a line or ring of ``size`` qubits.

    Parameters
    ----------
    topology : {"line", "ring"}
        Lattice shape.
    size : int
        Number of qubits.
    """
    if topology not in ("line", "ring"):
        raise ValueError(f"topology must be 'line' or 'ring', got {topology!r}.")
    edges = [(i, i + 1) for i in range(size - 1)]
    if topology == "ring" and size > 2:
        edges.append((size - 1, 0))
    return edges


def _distances(size: int, edges: Sequence[tuple[int, int]]) -> np.ndarray:
    distance = np.full((size, size), np.inf)
    np.fill_diagonal(distance, 0)
    for a, b in edges:
        distance[a, b] = distance[b, a] = 1
    for k in range(size):
        distance = np.minimum(distance, distance[:, [k]] + distance[[k], :])
    return distance


def _log_uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    low, high = bounds
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def random_chip(topology: str = "line", size: int = 3, *, priors: DevicePriors | None = None,
                centres: Sequence[int] = (), rng: np.random.Generator | int | None = None) -> tuple[Any, Nominal]:
    """Draw a chip of ``DuffingTransmon`` qubits with one drive line each.

    Parameters
    ----------
    topology : {"line", "ring"}, default="line"
        Lattice shape.
    size : int, default=3
        Number of qubits, labelled ``q0, q1, ...`` with lines ``xy0, ...``.
    priors : DevicePriors or None, default=None
        Parameter distributions; ``None`` uses the defaults.
    centres : sequence of int, optional
        Qubits whose neighbours get the ``neighbour_detuning`` range.
    rng : numpy.random.Generator, int or None, default=None
        Random generator or seed.

    Returns
    -------
    chip : Chip
        True chip with readout-free physics: devices, couplings, noise and
        the signal chain (one ``Gain`` per line, then one ``CrosstalkMatrix``).
    nominal : Nominal
        Public knowledge of the chip, including its readout assignment.
    """
    from quchip import Capacitive, ChargeDrive, Chip, CrosstalkMatrix, DuffingTransmon, ExcitationCutoff
    from quchip.control.signal import Gain

    priors = priors or DevicePriors()
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    edges = lattice_edges(topology, size)
    labels = [f"q{i}" for i in range(size)]
    plan = np.array([priors.frequencies[i % len(priors.frequencies)] for i in range(size)], dtype=float)
    plan = plan + rng.normal(0.0, priors.frequency_spread, size)
    if priors.neighbour_detuning is not None:
        low, high = priors.neighbour_detuning

        def offset() -> float:
            return float(rng.choice([-1.0, 1.0]) * rng.uniform(low, high))

        placed: set[int] = set()
        for centre in centres:
            adjacent = [b if a == centre else a for a, b in edges if centre in (a, b)]
            if centre not in placed:
                anchors = [n for n in adjacent if n in placed]
                if anchors:
                    plan[centre] = plan[anchors[0]] + offset()
                placed.add(centre)
            for other in adjacent:
                if other not in placed:
                    plan[other] = plan[centre] + offset()
                    placed.add(other)
    anharmonicity = priors.anharmonicity + rng.normal(0.0, priors.anharmonicity_spread, size)

    devices: list[Any] = []
    t1_meas: dict[str, float | None] = {}
    t2_meas: dict[str, float | None] = {}
    for i, label in enumerate(labels):
        kwargs: dict[str, Any] = {}
        if priors.t1 is not None:
            t1 = _log_uniform(rng, priors.t1)
            t2 = min(rng.uniform(*priors.t2_ratio), 1.95) * t1
            p = _log_uniform(rng, priors.excited_population)
            n = p / (1.0 - 2.0 * p)
            t1_param = t1 * (2.0 * n + 1.0)
            gamma_phi = max(1.0 / t2 - 1.0 / (2.0 * t1), 0.0)
            kwargs.update(T1=t1_param, T2=1.0 / (1.0 / (2.0 * t1_param) + gamma_phi), thermal_occupation=n)
            t1_meas[label], t2_meas[label] = t1, t2
        else:
            t1_meas[label] = t2_meas[label] = None
        devices.append(DuffingTransmon(freq=float(plan[i]), anharmonicity=float(anharmonicity[i]),
                                       levels=priors.levels, label=label, **kwargs))
    couplings: list[Any] = [Capacitive(devices[a], devices[b], g=float(rng.uniform(*priors.coupling)),
                                       label=f"c{a}_{b}") for a, b in edges]
    chip = Chip(devices, couplings or None, frame="rotating")
    lines = tuple(f"xy{i}" for i in range(size))
    chain: list[Any] = [Gain(line, float(1.0 + rng.normal(0.0, priors.gain_spread))) for line in lines]
    if priors.crosstalk is not None and size > 1:
        distance = _distances(size, edges)
        beta = np.eye(size)
        theta = np.zeros((size, size))
        for victim in range(size):
            for source in range(size):
                hops = distance[victim, source]
                if victim == source or not np.isfinite(hops) or hops > 3:
                    continue
                db = rng.uniform(*priors.crosstalk) - priors.crosstalk_decay * (hops - 1)
                beta[victim, source] = 10.0 ** (db / 20.0)
                theta[victim, source] = rng.uniform(-math.pi, math.pi)
        chain.append(CrosstalkMatrix(lines, beta, theta, np.zeros((size, size))))
    chip.wire(*[ChargeDrive(device, label=line) for device, line in zip(devices, lines)], signal_chain=chain)

    assignment = {}
    if priors.readout:
        for label in labels:
            p12 = rng.uniform(0.05, 0.15)
            assignment[label] = assignment_matrix(p10=rng.uniform(0.005, 0.02), p01=rng.uniform(0.01, 0.05),
                                                  p12=p12, p22=1.0 - p12 - 0.01)
    readout = ReadoutModel(assignment)
    single = chip.with_space(ExcitationCutoff(1))
    estimates = {label: float(single.freq(label)) + float(rng.normal(0.0, priors.spectroscopy))
                 for label in labels}
    nominal = Nominal(frequencies=estimates, anharmonicity=priors.anharmonicity, t1=t1_meas, t2=t2_meas,
                      readout=readout, edges=tuple((labels[a], labels[b]) for a, b in edges),
                      coupling=float(np.mean(priors.coupling)), levels=priors.levels)
    return chip, nominal


def without_crosstalk(priors: DevicePriors) -> DevicePriors:
    """Return the priors with crosstalk and gain disorder removed.

    Parameters
    ----------
    priors : DevicePriors
        Priors to copy.
    """
    return replace(priors, crosstalk=None, gain_spread=0.0)
