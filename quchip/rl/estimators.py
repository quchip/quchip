"""Estimates of gate errors from the recorded experiment signals.

The estimators use only the recorded pair signals, the public nominal model
and two-level models of the experiments, never the true chip. They are the
measured reward of the ``-Measured`` tasks and the inputs of the
conventional calibration baseline.

The gate is modelled as ``G = D R_x(pi/2 (1 + eps)) D`` with
``D = diag(1, exp(-i delta / 2))``: ``eps`` is the relative rotation error and
``delta`` the phase error that a frame conjugation cannot remove. An idle of
``tau`` in a frame off by ``df`` adds ``diag(1, exp(-2 pi i df tau))``.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize_scalar

from quchip.rl._oracle import frame_error

if TYPE_CHECKING:
    from quchip.rl.experiments import ExperimentPlan

__all__ = ["Estimate", "estimate", "estimated_error", "spectator_charge"]

_EPS_GRID = np.linspace(-0.25, 0.25, 10001)
_DELTA_GRID = np.linspace(-0.5, 0.5, 4001)


@dataclass(frozen=True)
class Estimate:
    """Gate errors estimated from recorded signals.

    Parameters
    ----------
    epsilon : float
        Relative rotation-angle error of the gate.
    phase : float
        Phase error ``delta`` per gate in rad.
    detuning : float
        Qubit frequency minus frame frequency, in GHz.
    victims : dict
        Neighbour label to the complex leaked rotation per gate, in rad.
    """

    epsilon: float = 0.0
    phase: float = 0.0
    detuning: float = 0.0
    victims: dict[str, complex] = field(default_factory=dict)


def _fit_linear(signal: np.ndarray, models: np.ndarray, contrast: tuple[float, float]) -> np.ndarray:
    """Return the residual of the best contrast-scaled fit of each model row."""
    norms = np.einsum("gk,gk->g", models, models)
    overlap = models @ signal
    scale = np.where(norms > 0, overlap / np.where(norms > 0, norms, 1.0), contrast[1])
    scale = np.clip(scale, *contrast)
    return np.sum((signal[None, :] - scale[:, None] * models) ** 2, axis=1)


def _refine(objective, grid: np.ndarray, residuals: np.ndarray) -> float:
    best = int(np.argmin(residuals))
    low = grid[max(best - 1, 0)]
    high = grid[min(best + 1, len(grid) - 1)]
    result = minimize_scalar(objective, bounds=(low, high), method="bounded", options={"xatol": 1e-12})
    return float(result.x) if result.fun <= residuals[best] else float(grid[best])


def _amplitude_models(eps: np.ndarray, ladder: Sequence[int]) -> np.ndarray:
    x = math.pi * np.asarray(eps)[:, None] / 2
    first = 4 * np.asarray(ladder)[None, :] + 1
    return 0.5 * (np.sin(first * x) + np.sin((first + 2) * x))


def fit_amplitude(signal: np.ndarray, ladder: Sequence[int], contrast: float = 1.0) -> float:
    """Return the rotation error ``eps`` from the amplitude ladder.

    Parameters
    ----------
    signal : numpy.ndarray
        ``P(SX^(4n+1)) - P(SX^(4n+3))`` per ladder entry.
    ladder : sequence of int
        Values of ``n``.
    contrast : float, default=1.0
        Largest expected readout contrast.
    """
    bounds = (0.3 * contrast, contrast)
    residuals = _fit_linear(signal, _amplitude_models(_EPS_GRID, ladder), bounds)
    return _refine(lambda e: float(_fit_linear(signal, _amplitude_models(np.array([e]), ladder), bounds)[0]),
                   _EPS_GRID, residuals)


def _rotation(epsilon: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Return ``D R_x D`` for arrays of errors, shape (n, 2, 2)."""
    angle = math.pi / 2 * (1 + np.asarray(epsilon, dtype=float))
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    phase = np.exp(-0.5j * np.asarray(delta, dtype=float))
    g = np.empty(np.broadcast(c, phase).shape + (2, 2), dtype=complex)
    g[..., 0, 0] = c
    g[..., 0, 1] = -1j * s * phase
    g[..., 1, 0] = -1j * s * phase
    g[..., 1, 1] = c * phase * phase
    return g


def _framed(g: np.ndarray, theta: float) -> np.ndarray:
    z = np.array([1.0, np.exp(1j * theta)])
    return z[:, None] * g * z.conj()[None, :]


def _drag_models(delta: np.ndarray, ladder: Sequence[int], epsilon: float = 0.0) -> np.ndarray:
    g = _rotation(np.full_like(delta, epsilon), delta)
    state = np.zeros((len(delta), 2), dtype=complex)
    state[:, 0] = 1.0
    state = np.einsum("nij,nj->ni", g, state)
    flipped = _framed(g, math.pi)
    plus = _framed(g, math.pi / 2)
    minus = _framed(g, -math.pi / 2)
    out = {}
    for block in range(max(ladder) + 1):
        if block in ladder:
            p_plus = np.abs(np.einsum("nij,nj->ni", plus, state)[:, 1]) ** 2
            p_minus = np.abs(np.einsum("nij,nj->ni", minus, state)[:, 1]) ** 2
            out[block] = p_plus - p_minus
        state = np.einsum("nij,nj->ni", flipped, np.einsum("nij,nj->ni", g, state))
    return np.stack([out[n] for n in ladder], axis=1)


def fit_phase(signal: np.ndarray, ladder: Sequence[int], contrast: float = 1.0, epsilon: float = 0.0) -> float:
    """Return the phase error ``delta`` from the DRAG ladder.

    Parameters
    ----------
    signal : numpy.ndarray
        ``P(+pi/2) - P(-pi/2)`` per ladder entry.
    ladder : sequence of int
        Values of ``n``.
    contrast : float, default=1.0
        Largest expected readout contrast.
    epsilon : float, default=0.0
        Rotation error to assume.
    """
    bounds = (0.3 * contrast, contrast)
    residuals = _fit_linear(signal, _drag_models(_DELTA_GRID, ladder, epsilon), bounds)
    return _refine(lambda d: float(_fit_linear(signal, _drag_models(np.array([d]), ladder, epsilon), bounds)[0]),
                   _DELTA_GRID, residuals)


def fit_detuning(signal: np.ndarray, delays: Sequence[float]) -> float:
    """Return the qubit-minus-frame frequency in GHz from the Ramsey quadratures.

    The phase ``phi(tau) = 2 pi df tau + phi0`` at each delay is read from
    the two quadratures, ``-sin(phi)`` and ``cos(phi)``, relative to the
    zero-delay reference ``phi0``. Each longer delay picks the branch nearest
    the estimate of the shorter ones, as in robust phase estimation (Kimmel
    et al., Phys. Rev. A 92, 062315 (2015)); the shortest delay sets the
    unambiguous range ``|df| < 1 / (2 tau_min)``.

    Parameters
    ----------
    signal : numpy.ndarray
        Sine pairs for the zero delay and each delay, then the cosine pairs.
    delays : sequence of float
        Delays in ns, without the zero delay.
    """
    signal = np.asarray(signal, dtype=float)
    count = len(delays) + 1
    phases = np.arctan2(-signal[:count], signal[count:])
    detuning = 0.0
    for tau, phase in zip(delays, phases[1:] - phases[0]):
        predicted = 2 * math.pi * detuning * tau
        turns = np.round((predicted - phase) / (2 * math.pi))
        detuning = float((phase + 2 * math.pi * turns) / (2 * math.pi * tau))
    return detuning


def fit_victim(signal: np.ndarray, gates: Sequence[int], contrast: float = 1.0) -> complex:
    """Estimate the leaked rotation per gate on a neighbour from the victim experiment.

    Each row of ``signal`` holds the two quadrature pair signals after ``N``
    phase-aligned gates, ``sin(N |theta|)`` times the cosine and sine of the
    leaked axis, scaled by the readout contrast. Longer trains refine the
    estimate while ``N |theta|`` stays below 1.2 rad, where ``arcsin`` is single
    valued and its noise gain is below 3.

    Parameters
    ----------
    signal : numpy.ndarray
        Pair signals of shape ``(len(gates), 2)``.
    gates : sequence of int
        Numbers of gates ``N`` in increasing order.
    contrast : float, default=1.0
        Readout contrast of the neighbour.

    Returns
    -------
    complex
        Leaked rotation per gate: angle in rad as magnitude, axis as phase.
    """
    rows = np.asarray(signal, dtype=float).reshape(len(gates), 2) / max(contrast, 1e-3)
    theta = 0j
    for index, (count, row) in enumerate(zip(gates, rows)):
        if index and count * abs(theta) >= 1.2:
            break
        z = complex(row[0], row[1])
        theta = z / abs(z) * math.asin(min(abs(z), 1.0)) / count if abs(z) > 0 else 0j
    return theta


def estimate(signals: Mapping[str, np.ndarray], plan: ExperimentPlan, *, contrast: float = 1.0, t2: float | None = None,
             victim_contrast: Mapping[str, float] | None = None) -> Estimate:
    """Estimate the gate errors of one qubit from its recorded signals.

    Parameters
    ----------
    signals : mapping
        Output of :func:`~quchip.rl.experiments.run_experiments`.
    plan : ExperimentPlan
        Plan that produced the signals.
    contrast : float, default=1.0
        Readout contrast ``1 - P(1|0) - P(0|1)`` of the qubit.
    t2 : float or None, default=None
        Measured coherence time in ns.
    victim_contrast : mapping or None, default=None
        Readout contrast of each victim.
    """
    epsilon = fit_amplitude(np.asarray(signals["amplitude"]), plan.amplitude, contrast) if "amplitude" in signals \
        else 0.0
    detuning = fit_detuning(np.asarray(signals["ramsey"]), plan.ramsey) if "ramsey" in signals else 0.0
    phase = fit_phase(np.asarray(signals["drag"]), plan.drag, contrast, epsilon) if "drag" in signals else 0.0
    victims = {}
    for key, value in signals.items():
        if key.startswith("victim:"):
            label = key.split(":", 1)[1]
            scale = (victim_contrast or {}).get(label, 1.0)
            victims[label] = fit_victim(np.asarray(value), plan.victim_gates, scale)
    return Estimate(epsilon, phase, detuning, victims)


@functools.lru_cache(maxsize=4096)
def _process_infidelity(epsilon: float, phase: float) -> float:
    """``1 - F_pro`` of the two-level gate model, minimized over a frame conjugation."""
    g = _rotation(np.array(epsilon), np.array(phase))
    ideal = _rotation(np.array(0.0), np.array(0.0))
    angles = np.linspace(0, 2 * math.pi, 721)
    trace = max(abs(np.trace(_framed(ideal, a).conj().T @ g)) for a in angles)
    return max(0.0, 1.0 - trace ** 2 / 4.0)


def spectator_charge(spectators: int) -> float:
    """Return the average-infidelity cost per ``sin^2(theta / 2)`` of a neighbour rotation.

    On the code space of the oracle, the target in 0 or 1 and ``spectators``
    neighbours with at most one excitation (dimension ``d = 2 (n + 1)``), a
    rotation by ``theta`` of one neighbour gives
    ``1 - F_avg = (4 (n + 1)^2 + 2 n - 2) / (d (d + 1)) sin^2(theta / 2)``.

    Parameters
    ----------
    spectators : int
        Number of code-space neighbours ``n``.
    """
    n = int(spectators)
    d = 2 * (n + 1)
    return (4 * (n + 1) ** 2 + 2 * n - 2) / (d * (d + 1))


def estimated_error(est: Estimate, *, reference_time: float = 1000.0, spectators: int | None = None) -> float:
    """Convert an estimate into an average gate infidelity comparable with the oracle error.

    The rotation and phase errors are charged on the code space of the
    oracle (dimension ``d = 2 (n + 1)``) as ``d (1 - F_pro) / (d + 1)``, each
    neighbour rotation with :func:`spectator_charge`, and the frame detuning
    with the oracle's frame term.

    Parameters
    ----------
    est : Estimate
        Estimated errors.
    reference_time : float, default=1000.0
        Idle time in ns over which the frame error is charged.
    spectators : int or None, default=None
        Number of code-space neighbours ``n``; ``None`` uses the number of
        estimated neighbour rotations.
    """
    n = len(est.victims) if spectators is None else int(spectators)
    d = 2 * (n + 1)
    gate = d * _process_infidelity(round(est.epsilon, 7), round(est.phase, 6)) / (d + 1)
    victims = sum(spectator_charge(n) * math.sin(abs(v) / 2) ** 2 for v in est.victims.values())
    return gate + frame_error(est.detuning, reference_time) + victims
