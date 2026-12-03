"""Privileged gate metrics on a patch code space.

The code space ``C`` holds the target in 0 or 1 and its spectators either all
in 0 or with exactly one of them in 1, in the dressed basis. Coefficients are
taken in a logical frame that rotates each device at its own frequency: the
calibrated frame frequency for the target, the true dressed 0-1 frequency for
spectators. The ideal is ``D^(1/2) (G (x) I) D^(1/2)``, where ``D`` holds the
phase that the static Hamiltonian adds to each code state over the gate
duration beyond the single-device frequencies: the static ZZ between the
target and an excited spectator. That phase accrues whether or not the gate
plays, so the gate is not charged for it.

Two freedoms are removed before comparison. A conjugation ``Z(a) G Z(-a)`` of
the target is a change of frame that no circuit of the gate, virtual Z
rotations and Z-basis measurements can observe. Constant Z phases of the
spectators are free because a calibration tracks them with virtual Z
rotations. For each conjugation angle the spectator phases are optimal in
closed form; a grid of 721 angles refined by a bounded scalar search finds the
angle.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from quchip.rl._engine import Patch, SolvedSegment


def rotation(angle: float) -> np.ndarray:
    """Return the ideal X rotation by ``angle`` on levels (0, 1)."""
    c, s = math.cos(angle / 2), math.sin(angle / 2)
    return np.array([[c, -1j * s], [-1j * s, c]])


def code_space(patch: Patch, target: str, spectators: Sequence[str]) -> list[tuple[int, int]]:
    """Return ``(target level, spectator slot)`` for each code state, slot 0 meaning all spectators in 0."""
    del patch, target
    return [(t, slot) for slot in range(len(spectators) + 1) for t in (0, 1)]


def _code_indices(patch: Patch, target: str, spectators: Sequence[str]) -> list[int]:
    indices = []
    for t, slot in code_space(patch, target, spectators):
        label = {target: t}
        if slot:
            label[spectators[slot - 1]] = 1
        indices.append(patch.label_index(label))
    return indices


def _phases(patch: Patch, indices: Sequence[int], frequencies: dict[str, float], duration: float) -> np.ndarray:
    nu = np.array([sum(frequencies[d] * int(patch.levels[i, k]) for k, d in enumerate(patch.devices))
                   for i in indices])
    return np.exp(2j * math.pi * nu * duration)


def _static_phases(patch: Patch, indices: Sequence[int], frequencies: dict[str, float],
                   duration: float) -> np.ndarray:
    """Return ``D``: the static phase of each code state over ``duration`` beyond its device frequencies."""
    ground = patch.energies[patch.label_index({})]
    nu = np.array([patch.energies[i] - ground - sum(frequencies[d] * int(patch.levels[i, k])
                                                    for k, d in enumerate(patch.devices)) for i in indices])
    return np.exp(-2j * math.pi * nu * duration)


def _slot_ideals(ideal: np.ndarray, static: np.ndarray) -> list[np.ndarray]:
    """Return ``D^(1/2) G D^(1/2)`` for each spectator slot."""
    out = []
    for sigma in range(len(static) // 2):
        half = np.sqrt(static[2 * sigma:2 * sigma + 2])
        out.append(half[:, None] * ideal * half[None, :])
    return out


def _gauge(m: np.ndarray, ideals: Sequence[np.ndarray]) -> tuple[float, np.ndarray, float, float]:
    """Return the best target conjugation, spectator phases and |Tr| with and without free spectator phases."""
    def coefficients(sigma: int) -> tuple[complex, complex, complex]:
        block = m[2 * sigma:2 * sigma + 2, 2 * sigma:2 * sigma + 2]
        ideal = ideals[sigma]
        c0 = np.conj(ideal[0, 0]) * block[0, 0] + np.conj(ideal[1, 1]) * block[1, 1]
        cp = np.conj(ideal[1, 0]) * block[1, 0]
        cm = np.conj(ideal[0, 1]) * block[0, 1]
        return complex(c0), complex(cp), complex(cm)

    coeffs = [coefficients(sigma) for sigma in range(len(ideals))]

    def parts(a: float) -> np.ndarray:
        return np.array([c0 + cp * np.exp(-1j * a) + cm * np.exp(1j * a) for c0, cp, cm in coeffs])

    def best(objective: Any) -> float:
        grid = np.linspace(0.0, 2 * math.pi, 721)
        values = [objective(a) for a in grid]
        start = float(grid[int(np.argmax(values))])
        step = grid[1] - grid[0]
        result = minimize_scalar(lambda a: -objective(a), bounds=(start - step, start + step), method="bounded",
                                 options={"xatol": 1e-12})
        return float(result.x) if -result.fun >= max(values) else start

    def free(a: float) -> float:
        return float(np.sum(np.abs(parts(a))))

    def fixed(a: float) -> float:
        return float(abs(np.sum(parts(a))))

    a_free = best(free)
    a_fixed = best(fixed)
    values = parts(a_free)
    reference = np.angle(values[0]) if abs(values[0]) > 0 else 0.0
    phases = np.array([reference - np.angle(v) if abs(v) > 0 else 0.0 for v in values])
    phases[0] = 0.0
    return a_free, phases, free(a_free), fixed(a_fixed)


def _ideal_full(ideals: Sequence[np.ndarray], a: float) -> np.ndarray:
    z = np.array([1.0, np.exp(1j * a)])
    out = np.zeros((2 * len(ideals), 2 * len(ideals)), dtype=complex)
    for sigma, ideal in enumerate(ideals):
        out[2 * sigma:2 * sigma + 2, 2 * sigma:2 * sigma + 2] = z[:, None] * ideal * z.conj()[None, :]
    return out


def gate_metrics(patch: Patch, solved: SolvedSegment, target: str, spectators: Sequence[str],
                 frequencies: dict[str, float], *, true_frequencies: dict[str, float] | None = None,
                 angle: float = math.pi / 2, total: bool = True) -> dict[str, Any]:
    """Return privileged errors of a single-qubit gate on its patch.

    Parameters
    ----------
    patch : Patch
        Patch of the gate.
    solved : SolvedSegment
        Gate segment, placed at ``t = 0`` with phase zero.
    target : str
        Gate qubit.
    spectators : sequence of str
        Spectator devices of the code space.
    frequencies : dict
        Logical frame frequency of each patch device in GHz.
    true_frequencies : dict or None, default=None
        Dressed 0-1 frequency of each patch device in GHz, which defines the
        static ZZ phases; ``None`` uses ``frequencies``.
    angle : float, default=pi/2
        Ideal rotation angle.
    total : bool, default=True
        Also compute the open-system channel errors.
    """
    indices = _code_indices(patch, target, spectators)
    d = len(indices)
    duration = solved.segment.duration
    vectors = patch.vectors[:, indices]
    unitary = np.eye(patch.size, dtype=complex)
    for step in solved.steps:
        unitary = step @ unitary
    frame = _phases(patch, indices, frequencies, duration)
    image = unitary @ vectors
    m = frame[:, None] * (vectors.conj().T @ image)
    static = _static_phases(patch, indices, true_frequencies or frequencies, duration)
    ideals = _slot_ideals(rotation(angle), static)
    a, phases, trace_free, trace_fixed = _gauge(m, ideals)
    norm = float(np.real(np.vdot(m, m)))
    coherent = 1.0 - (trace_free ** 2 + norm) / (d * (d + 1))
    fixed = 1.0 - (trace_fixed ** 2 + norm) / (d * (d + 1))
    dressed = patch.vectors.conj().T @ image
    leaked = np.max(patch.levels, axis=1) >= 2
    leakage = float(np.mean(np.sum(np.abs(dressed[leaked]) ** 2, axis=0)))
    out: dict[str, Any] = {
        "coherent": max(coherent, 0.0),
        "spectator_phase_gain": max(fixed - coherent, 0.0),
        "leakage": leakage,
        "code_exit": max(1.0 - norm / d, 0.0),
        "gauge_angle": a,
        "spectator_phases": phases[1:].copy(),
        "dimension": d,
    }
    if total:
        g = _ideal_full(ideals, a)
        spectator_phase = np.repeat(np.exp(1j * phases), 2)
        out["total"] = _channel_error(patch, indices, frame, g, spectator_phase,
                                      lambda rho: patch.pulse(rho, solved, 0.0, 0.0, dissipation=True))
        # The floor compares an idle with the static evolution in the true frame, so no setting changes it.
        true_frame = _phases(patch, indices, true_frequencies or frequencies, duration)
        out["coherence_floor"] = _channel_error(patch, indices, true_frame, np.diag(static), np.ones(d),
                                                lambda rho: patch.idle(rho, duration))
    return out


def _channel_error(patch: Patch, indices: Sequence[int], frame: np.ndarray, ideal: np.ndarray,
                   spectator_phase: np.ndarray, channel: Any) -> float:
    """Return 1 - F_avg of a channel on the code space (Pedersen et al., Phys. Lett. A 367, 47 (2007))."""
    d = len(indices)
    vectors = patch.vectors[:, indices]
    inputs = np.einsum("ic,jk->ckij", vectors, vectors.conj()).reshape(d * d, patch.size, patch.size)
    outputs = channel(inputs)
    correction = spectator_phase * frame
    blocks = np.einsum("ia,nij,jb->nab", vectors.conj(), outputs, vectors)
    blocks = correction[None, :, None] * blocks * correction.conj()[None, None, :]
    n = blocks.reshape(d, d, d, d)
    f_pro = float(np.real(np.einsum("kc,cpkl,lp->", ideal.conj(), n, ideal))) / d ** 2
    kept = float(np.real(np.einsum("cckk->", n))) / d
    return max(1.0 - (d * f_pro + kept) / (d + 1), 0.0)


def frame_error(detuning: float, reference_time: float) -> float:
    """Return the frame error of a frame off by ``detuning`` GHz.

    Up to ``|detuning| = 1 / (2 reference_time)`` this is the average
    infidelity of an idle of ``reference_time`` ns, ``(2/3) sin^2(pi df T)``;
    beyond it the error stays at its maximum ``2/3``, so it grows
    monotonically with ``|detuning|``.
    """
    return (2.0 / 3.0) * math.sin(math.pi * min(abs(detuning) * reference_time, 0.5)) ** 2
