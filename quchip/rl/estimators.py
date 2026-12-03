"""Estimates of gate errors from the recorded experiment signals.

The estimators use only the recorded pair signals, the public nominal model
and two-level models of the experiments, never the true chip. They give the
reward of the ``quchip/<task>-v0`` environments and the inputs of the
conventional calibration baseline.

The gate is modelled as ``G = D R_x(pi/2 (1 + eps)) D`` with
``D = diag(1, exp(-i delta / 2))``: ``eps`` is the relative rotation error and
``delta`` the phase error that a frame conjugation cannot remove. An idle of
``tau`` in a frame off by ``df`` adds ``diag(1, exp(-2 pi i df tau))``.

A pair signal of a circuit of ``N`` gates is ``s exp(-gamma N)`` times its
two-level model. The scale ``s`` is the readout contrast times the
polarization of the thermal state, and ``gamma`` is the decay per gate. The
scale is not fitted freely: for small errors every ladder entry is linear in
the error, so only the product of scale and error would be identified. The
fits bound ``s`` between the measured scale of a two-gate reference circuit
and the readout contrast.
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

__all__ = ["Estimate", "estimate", "estimated_error", "signal_decay", "spectator_charge"]

_EPS_SPAN, _EPS_WIDTH = 0.5, 0.25
_DELTA_SPAN, _DELTA_WIDTH = 0.5, 0.5
_GRID_POINTS = 2001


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


def signal_decay(t1: float | None, t2: float | None, duration: float) -> float:
    """Return the decay per gate of a pair signal, ``duration (1/T1 + 1/T2) / 2``.

    The ladder circuits alternate the qubit between the poles and the
    equator, where the pair signal decays at ``1/T1`` and ``1/T2``.

    Parameters
    ----------
    t1, t2 : float or None
        Relaxation and coherence times in ns; ``None`` means no decay.
    duration : float
        Gate duration in ns.
    """
    rates = [1.0 / t for t in (t1, t2) if t]
    return float(duration) * sum(rates) / 2.0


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


def _scale(contrast: float, reference: float | None, decay: float) -> tuple[float, float]:
    """Return the bounds of the zero-gate scale of the pair signals."""
    if reference is None:
        return contrast, contrast
    return min(abs(reference) * math.exp(2.0 * decay), contrast), contrast


def _fit_ladder(signal: np.ndarray, ladder: Sequence[int], gates: Sequence[int], models, span: float, width: float,
                scale: tuple[float, float], decay: float) -> float:
    """Fit one error parameter to a ladder by successive refinement.

    The first entry is fitted on ``[-span, span]``. Each further entry joins
    the fit on a window of half-width ``width / (2 n + 1)`` around the
    previous estimate, so that the faster oscillation of a longer circuit
    cannot alias, as in robust phase estimation (Kimmel et al., Phys. Rev. A
    92, 062315 (2015)).
    """
    if not len(ladder):
        return 0.0
    signal = np.asarray(signal, dtype=float)
    weights = np.exp(-decay * np.asarray(gates, dtype=float))
    value = 0.0
    grid = residuals = np.zeros(0)

    def residual(values: np.ndarray, used: int) -> np.ndarray:
        return _fit_linear(signal[:used], models(values, ladder[:used]) * weights[None, :used], scale)

    for used, n in enumerate(ladder, start=1):
        half = span if used == 1 else width / (2 * n + 1)
        grid = np.linspace(max(value - half, -span), min(value + half, span), _GRID_POINTS)
        residuals = residual(grid, used)
        value = float(grid[int(np.argmin(residuals))])
    return _refine(lambda x: float(residual(np.array([x]), len(ladder))[0]), grid, residuals)


def fit_amplitude(signal: np.ndarray, ladder: Sequence[int], contrast: float = 1.0, *, reference: float | None = None,
                  decay: float = 0.0) -> float:
    """Return the rotation error ``eps`` from the amplitude ladder.

    Estimates cover ``|eps| <= 0.5``; a ladder that starts at ``n = 0`` is
    unambiguous for ``|eps| < 0.39``.

    Parameters
    ----------
    signal : numpy.ndarray
        ``P(SX^(4n+1)) - P(SX^(4n+3))`` per ladder entry.
    ladder : sequence of int
        Values of ``n`` in increasing order.
    contrast : float, default=1.0
        Readout contrast, the largest scale of the pair signals.
    reference : float or None, default=None
        Measured pair signal of a two-gate circuit whose ideal value is one,
        the smallest scale; ``None`` fixes the scale at ``contrast``.
    decay : float, default=0.0
        Decay of the pair signals per gate, from :func:`signal_decay`.
    """
    return _fit_ladder(signal, list(ladder), [4 * n + 2 for n in ladder], _amplitude_models, _EPS_SPAN, _EPS_WIDTH,
                       _scale(contrast, reference, decay), decay)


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


def fit_phase(signal: np.ndarray, ladder: Sequence[int], contrast: float = 1.0, epsilon: float = 0.0, *,
              reference: float | None = None, decay: float = 0.0) -> float:
    """Return the phase error ``delta`` from the DRAG ladder.

    Estimates cover ``|delta| <= 0.5`` rad.

    Parameters
    ----------
    signal : numpy.ndarray
        ``P(+pi/2) - P(-pi/2)`` per ladder entry.
    ladder : sequence of int
        Values of ``n`` in increasing order.
    contrast : float, default=1.0
        Readout contrast, the largest scale of the pair signals.
    epsilon : float, default=0.0
        Rotation error to assume.
    reference : float or None, default=None
        Measured pair signal of a two-gate circuit whose ideal value is one,
        the smallest scale; ``None`` fixes the scale at ``contrast``.
    decay : float, default=0.0
        Decay of the pair signals per gate, from :func:`signal_decay`.
    """
    return _fit_ladder(signal, list(ladder), [2 * n + 2 for n in ladder],
                       lambda delta, entries: _drag_models(delta, entries, epsilon), _DELTA_SPAN, _DELTA_WIDTH,
                       _scale(contrast, reference, decay), decay)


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


def ramsey_reference(signal: np.ndarray, delays: Sequence[float]) -> float:
    """Return the magnitude of the zero-delay Ramsey pair, the measured scale of a two-gate circuit.

    Parameters
    ----------
    signal : numpy.ndarray
        Ramsey signal, as :func:`fit_detuning` takes it.
    delays : sequence of float
        Delays in ns, without the zero delay.
    """
    signal = np.asarray(signal, dtype=float)
    return float(math.hypot(signal[0], signal[len(delays) + 1]))


def fit_victim(signal: np.ndarray, gates: Sequence[int], contrast: float = 1.0, decay: float = 0.0) -> complex:
    """Estimate the leaked rotation per gate on a neighbour from the victim experiment.

    The first value of ``signal`` is the reference pair, the measured scale
    of the neighbour's signals, which holds its readout contrast and thermal
    polarization. Each following pair of values holds the two quadrature
    pair signals after ``N`` phase-aligned gates, that scale times
    ``sin(N |theta|)`` times the cosine and sine of the leaked axis. Longer
    trains refine the estimate while ``N |theta|`` stays below 1.2 rad, where
    ``arcsin`` is single valued and its noise gain is below 3. The shortest
    train must keep ``N |theta|`` below ``pi / 2``.

    Parameters
    ----------
    signal : numpy.ndarray
        Reference pair, then the pairs of each train: ``1 + 2 len(gates)``
        values.
    gates : sequence of int
        Numbers of gates ``N`` in increasing order.
    contrast : float, default=1.0
        Readout contrast of the neighbour, the largest scale. The reference
        is kept between half of it and it.
    decay : float, default=0.0
        Decay of the neighbour's signal per gate, from :func:`signal_decay`.

    Returns
    -------
    complex
        Leaked rotation per gate as ``theta exp(i (a - pi / 2))``: the angle
        ``theta`` in rad as magnitude, for a rotation about the equator axis
        ``cos(a) X + sin(a) Y`` of the neighbour in its aligned frame. Its
        phase is that of the prepared equator state that the rotation raises
        most towards ``|1>``.
    """
    values = np.asarray(signal, dtype=float).ravel()
    scale = min(max(float(values[0]), 0.5 * contrast), contrast)
    rows = values[1:].reshape(len(gates), 2) / max(scale, 1e-3)
    theta = 0j
    for index, (count, row) in enumerate(zip(gates, rows)):
        if index and count * abs(theta) >= 1.2:
            break
        z = complex(row[0], row[1]) * math.exp(decay * count)
        theta = z / abs(z) * math.asin(min(abs(z), 1.0)) / count if abs(z) > 0 else 0j
    return theta


def estimate(signals: Mapping[str, np.ndarray], plan: ExperimentPlan, *, contrast: float = 1.0, decay: float = 0.0,
             victim_contrast: Mapping[str, float] | None = None,
             victim_decay: Mapping[str, float] | None = None) -> Estimate:
    """Estimate the gate errors of one qubit from its recorded signals.

    Parameters
    ----------
    signals : mapping
        Output of :func:`~quchip.rl.experiments.run_experiments`.
    plan : ExperimentPlan
        Plan that produced the signals.
    contrast : float, default=1.0
        Readout contrast ``1 - P(1|0) - P(0|1)`` of the qubit.
    decay : float, default=0.0
        Decay of the qubit's pair signals per gate, from
        :func:`signal_decay`.
    victim_contrast : mapping or None, default=None
        Readout contrast of each victim; missing victims use one.
    victim_decay : mapping or None, default=None
        Decay per gate of each victim's signal; missing victims use zero.
    """
    reference = ramsey_reference(signals["ramsey"], plan.ramsey) if "ramsey" in signals else None
    epsilon = fit_amplitude(np.asarray(signals["amplitude"]), plan.amplitude, contrast, reference=reference,
                            decay=decay) if "amplitude" in signals else 0.0
    detuning = fit_detuning(np.asarray(signals["ramsey"]), plan.ramsey) if "ramsey" in signals else 0.0
    phase = fit_phase(np.asarray(signals["drag"]), plan.drag, contrast, epsilon, reference=reference,
                      decay=decay) if "drag" in signals else 0.0
    victims = {}
    for key, value in signals.items():
        if key.startswith("victim:"):
            label = key.split(":", 1)[1]
            victims[label] = fit_victim(np.asarray(value), plan.victim_gates, (victim_contrast or {}).get(label, 1.0),
                                        (victim_decay or {}).get(label, 0.0))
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
