"""Readout errors and finite-shot sampling for calibration experiments."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["ReadoutModel", "assignment_matrix"]


def assignment_matrix(p10: float = 0.0, p01: float = 0.0, p12: float = 0.0, p22: float = 1.0) -> np.ndarray:
    """Build a three-level assignment matrix from error probabilities.

    The matrix is column-stochastic, with rows for recorded outcomes and
    columns for physical levels: ``A[r, s]`` is the probability of recording
    ``r`` when the qubit is in level ``s``.

    Parameters
    ----------
    p10 : float, default=0.0
        Probability of recording 1 when the qubit is in 0.
    p01 : float, default=0.0
        Probability of recording 0 when the qubit is in 1. Relaxation during
        the measurement makes this larger than ``p10`` on real devices.
    p12 : float, default=0.0
        Probability of recording 1 when the qubit is in 2.
    p22 : float, default=1.0
        Probability of recording 2 when the qubit is in 2. What remains after
        ``p12`` and ``p22`` is recorded as 0.
    """
    values = (p10, p01, p12, p22)
    if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in values):
        raise ValueError("Assignment probabilities must lie in [0, 1].")
    if p12 + p22 > 1.0:
        raise ValueError("p12 + p22 must not exceed 1.")
    return np.array([
        [1.0 - p10, p01, 1.0 - p12 - p22],
        [p10, 1.0 - p01, p12],
        [0.0, 0.0, p22],
    ])


def _check_assignment(matrix: Any, name: object) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != 3 or matrix.shape[0] not in (2, 3):
        raise ValueError(f"The assignment matrix of {name!r} must have shape (2, 3) or (3, 3), got {matrix.shape}.")
    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError(f"The assignment matrix of {name!r} must be finite and nonnegative.")
    if not np.allclose(matrix.sum(axis=0), 1.0, atol=1e-9):
        raise ValueError(f"The assignment matrix of {name!r} must be column-stochastic.")
    if matrix.shape[0] == 2:
        matrix = np.vstack([matrix, np.zeros((1, 3))])
    return matrix


@dataclass(frozen=True)
class ReadoutModel:
    """Independent per-qubit readout errors.

    Each qubit is read out on its own line, and its recorded outcome depends
    only on its own level. A qubit without an entry is read without error.

    Parameters
    ----------
    assignment : mapping, optional
        Qubit label to a column-stochastic assignment matrix of shape
        ``(3, 3)`` or ``(2, 3)``, with rows for recorded outcomes and columns
        for the physical levels 0, 1 and 2. A ``(2, 3)`` matrix records every
        level as 0 or 1. :func:`assignment_matrix` builds one from error
        probabilities.

    Notes
    -----
    Readout errors act after the circuit, on the populations of the dressed
    states, which is the usual dispersive-readout model. Correlated readout
    errors (crosstalk between resonators) are not modelled.
    """

    assignment: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        checked = {str(label): _check_assignment(matrix, label) for label, matrix in dict(self.assignment).items()}
        object.__setattr__(self, "assignment", checked)

    def matrix(self, qubit: str) -> np.ndarray:
        """Return the ``(3, 3)`` assignment matrix of a qubit.

        Parameters
        ----------
        qubit : str
            Qubit label.
        """
        return self.assignment.get(str(qubit), np.eye(3))

    def recorded(self, probabilities: np.ndarray, qubits: Sequence[str]) -> np.ndarray:
        """Apply the readout errors to joint level probabilities.

        Parameters
        ----------
        probabilities : numpy.ndarray
            Joint probabilities with one axis of length 3 per qubit, in the
            order of ``qubits``.
        qubits : sequence of str
            Measured qubit labels.
        """
        out = np.asarray(probabilities, dtype=float)
        if out.shape != (3,) * len(qubits):
            raise ValueError(f"Expected probabilities of shape {(3,) * len(qubits)}, got {out.shape}.")
        for axis, qubit in enumerate(qubits):
            out = np.moveaxis(np.tensordot(self.matrix(qubit), out, axes=([1], [axis])), 0, axis)
        return out

    def sample(self, probabilities: np.ndarray, qubits: Sequence[str], shots: int,
               rng: np.random.Generator) -> np.ndarray:
        """Draw recorded counts of joint outcomes.

        Parameters
        ----------
        probabilities : numpy.ndarray
            Joint level probabilities with one axis of length 3 per qubit.
        qubits : sequence of str
            Measured qubit labels.
        shots : int
            Number of repetitions; ``0`` returns the exact recorded
            probabilities instead of counts.
        rng : numpy.random.Generator
            Random generator.
        """
        recorded = self.recorded(probabilities, qubits)
        if shots == 0:
            return recorded
        if isinstance(shots, bool) or int(shots) != shots or shots < 0:
            raise ValueError("shots must be a nonnegative integer.")
        flat = np.clip(recorded.reshape(-1), 0.0, None)
        flat = flat / flat.sum()
        return rng.multinomial(int(shots), flat).reshape(recorded.shape).astype(float)
