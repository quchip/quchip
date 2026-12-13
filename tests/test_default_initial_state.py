"""A solve without an initial state starts in the ground state of the Hamiltonian it simulates."""

import numpy as np
import pytest

from quchip import Capacitive, Chip, CrossKerr, DuffingTransmon, Exact, QuantumSequence, Resonator

# Start-state overlaps are read at tlist[0], before any integration step.
_ROUNDOFF = 1e-12
# Bare transmon and resonator frequencies (GHz); the vacuum couples to |11> across their sum.
_QUBIT, _ANHARMONICITY, _RESONATOR = 5.0, -0.25, 7.0


def _pair(g, *, approximation=Exact(), frame="lab", backend=None, coupling=Capacitive):
    q = DuffingTransmon(freq=_QUBIT, anharmonicity=_ANHARMONICITY, levels=3, label="q")
    r = Resonator(freq=_RESONATOR, levels=3, label="r")
    link = Capacitive(q, r, g=g, label="c") if coupling is Capacitive else CrossKerr(q, r, chi=g, label="c")
    chip = Chip([q, r], couplings=[link], frame=frame, approximation=approximation, backend=backend)
    return chip, q, r


def _ket(chip, state):
    return chip.backend.to_array(state).reshape(-1)


def _start_fidelity(result, target):
    return float(np.real(np.asarray(result.overlap(target))[0]))


def test_parameter_batch_redresses_default_start_per_point():
    """Each point of a coupling sweep starts in the dressed ground of its own chip."""
    chip, q, r = _pair(0.05)
    sequence = QuantumSequence(chip)
    couplings = [0.05, 0.3]
    results = sequence.simulate_batch(sequence.vary("c.g", couplings), tlist=np.array([0.0, 1.0]), progress=False)
    for g, result in zip(couplings, results, strict=True):
        ground = chip.with_params({"c.g": g}).state({q: 0, r: 0})
        assert _start_fidelity(result, ground) == pytest.approx(1.0, abs=_ROUNDOFF)


@pytest.mark.validation
def test_default_ground_matches_independent_diagonalization_in_rotating_frame():
    """The default start equals U(t0)† applied to an independently diagonalized lab-frame ground."""
    q = DuffingTransmon(freq=_QUBIT, anharmonicity=_ANHARMONICITY, levels=4, label="q")
    r = Resonator(freq=_RESONATOR, levels=5, label="r")
    g = 0.3
    chip = Chip([q, r], couplings=[Capacitive(q, r, g=g)], frame="rotating", approximation=Exact())
    start_time = 7.3
    problem = QuantumSequence(chip).build_problem(tlist=np.array([start_time, start_time + 1.0]))

    nq, nr = np.arange(4), np.arange(5)
    a, b = np.diag(np.sqrt(nq[1:]), 1), np.diag(np.sqrt(nr[1:]), 1)
    hamiltonian = (
        np.kron(np.diag(_QUBIT * nq + 0.5 * _ANHARMONICITY * nq * (nq - 1)), np.eye(5))
        + np.kron(np.eye(4), np.diag(_RESONATOR * nr))
        + g * np.kron(1j * (a.T - a), 1j * (b.T - b))
    )
    _, vectors = np.linalg.eigh(hamiltonian)
    ground = vectors[:, 0]  # every bare energy is nonnegative and g << Σ, so |00>'s partner is lowest
    frequencies = problem.resolved_frame.frequencies
    phases = np.exp(2j * np.pi * start_time * np.add.outer(frequencies["q"] * nq, frequencies["r"] * nr))
    expected = phases.reshape(-1) * ground
    # Both eigenvectors are accurate to about ε‖H‖/gap ≈ 2e-15 (‖H‖ ≈ 40 GHz, gap ≈ 5 GHz),
    # and the phase arguments (up to about 1.3e3 rad) to about 3e-13 rad.
    assert abs(np.vdot(expected, _ket(chip, problem.initial_state))) ** 2 == pytest.approx(1.0, abs=1e-12)
