"""Lab-frame propagators of scheduled sequences and sequence composition with extend()."""

from __future__ import annotations

import numpy as np
import pytest
import qutip
from scipy.linalg import expm
from scipy.special import erf

from quchip import (
    Capacitive,
    ChargeDrive,
    Chip,
    CollapseChannel,
    DuffingTransmon,
    Exact,
    Gaussian,
    GaussianDRAG,
    QuantumSequence,
    Qubit,
)
from quchip.declarative import DeviceModel
from quchip.gateset.blocks import computational_states, project_computational

TIGHT = {"atol": 1e-12, "rtol": 1e-10, "nsteps": 10**7}


def two_transmons(**noise):
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q0", **noise)
    q1 = DuffingTransmon(freq=5.1, anharmonicity=-0.33, levels=3, label="q1", **noise)
    chip = Chip([q0, q1], couplings=[Capacitive(q0, q1, g=0.003, label="J")])
    chip.wire(ChargeDrive(q0, label="xy0"), ChargeDrive(q1, label="xy1"))
    return chip


def drag_pulse(seq, chip, line="xy0", qubit="q0", detuning=0.001):
    m = chip.drive_matrix_elements(qubit)[line]
    return seq.schedule(line, envelope=GaussianDRAG(duration=20.0, sigmas=4.0, amplitude=0.04, beta=0.24),
                        freq=chip.freq(qubit), phase=-np.angle(m), detuning=detuning)


def ket(state):
    return np.asarray(state.full() if hasattr(state, "full") else state).reshape(-1)


def computational_block(propagator, qubits):
    """Project a full propagator on dressed computational states, as the gate set does."""
    columns, energies = computational_states(propagator._problem, tuple(qubits), propagator.levels)
    image = np.asarray(propagator.matrix) @ np.asarray(columns)
    return project_computational(image, np.asarray(columns), np.asarray(energies), propagator.t0, propagator.t1,
                                 tuple(qubits))


@pytest.mark.parametrize("backend", ["qutip", pytest.param("dynamiqs", marks=pytest.mark.optional_backend)])
@pytest.mark.parametrize("open_system", [False, True])
def test_native_propagator_rotates_both_endpoints(backend, open_system):
    """A complex local eigenbasis fixes the signs and conjugations of both endpoint rotations."""
    class Atom(DeviceModel):
        def local_hamiltonian(self, op, p):
            return .134 * op.sigma_x + .18 * op.sigma_y + .23 * op.n

        def dissipation(self, op, p):
            return (CollapseChannel(op.a, .19, "loss"), CollapseChannel(op.adag, .19, "gain"),
                    CollapseChannel(op.n, .38, "dephasing"))

    options = dict(TIGHT, method="dop853")
    if backend == "dynamiqs":
        dq = pytest.importorskip("dynamiqs")
        options = {"method": dq.method.Expm()}
    t0, t1, frequency = .113, .392, -.752
    chip = Chip([Atom(label="q", levels=2)], basis="native", frame={"q": frequency},
                backend=backend, approximation=Exact())
    seq = QuantumSequence(chip)
    h = np.array([[0., .134 - .18j], [.134 + .18j, .23]])
    lab = expm(-2j * np.pi * (t1 - t0) * h)
    upper = np.linalg.eigh(h)[1][:, 1]
    generator = frequency * np.outer(upper, upper.conj())
    start, end = (expm(-2j * np.pi * t * generator) for t in (t0, t1))
    columns = np.array([[1., 0.], [1j, np.sqrt(2)]]) / np.sqrt(2)
    if open_system:
        # Isotropic noise contracts the traceless part by exp(−2κ Δt) in every frame.
        factor = np.exp(-2 * .19 * (t1 - t0))
        vec = np.eye(2).reshape(-1)
        lab = factor * np.kron(lab.conj(), lab) + (1 - factor) * np.outer(vec, vec) / 2
        start, end = (np.kron(u.conj(), u) for u in (start, end))
        columns = np.stack([np.kron(v.conj(), v) for v in columns.T], axis=1)
    for inputs in (None, columns):
        prop = seq.propagator([t0, t1], options=options, columns=inputs, dissipation=open_system)
        expected = lab if inputs is None else lab @ inputs
        solver = end.conj().T @ (lab @ start if inputs is None else expected)
        # The QuTiP integration uses rtol=1e−10. Expm needs only roundoff on these small matrices.
        atol = 1e-10 if backend == "qutip" else 2e-14
        np.testing.assert_allclose(prop.matrix, expected, rtol=0, atol=atol)
        np.testing.assert_allclose(prop.solver_frame(), solver, rtol=0, atol=atol)


def test_superoperator_matches_a_density_matrix_solve():
    """With T1 and T2, the propagator acts on column-stacked density matrices like mesolve, and columns evolve alone."""
    chip = two_transmons(T1=20000.0, T2=15000.0)
    seq = QuantumSequence(chip)
    drag_pulse(seq, chip)
    channel = seq.propagator(frame="rotating", options=TIGHT)
    assert channel.kind == "superoperator" and channel.matrix.shape == (81, 81)
    assert channel.unitarity_defect is None
    state = ket(chip.state({"q0": 1})) + ket(chip.state({}))
    rho = np.outer(state, state.conj()) / 2
    result = seq.simulate(initial_state=qutip.Qobj(rho, dims=[[3, 3], [3, 3]]), options=TIGHT, frame="lab",
                          states="final")
    final = (np.asarray(channel.matrix) @ rho.reshape(-1, order="F")).reshape(9, 9, order="F")
    assert np.abs(final - np.asarray(result.final_state.full())).max() < 1e-6
    excited = ket(chip.state({"q0": 1}))
    inputs = np.stack([rho.reshape(-1, order="F"), np.outer(excited, excited).reshape(-1, order="F")], axis=1)
    block = seq.propagator(frame="rotating", options=TIGHT, columns=inputs)
    assert block.matrix.shape == (81, 2)
    assert np.abs(np.asarray(block.matrix) - np.asarray(channel.matrix) @ inputs).max() < 1e-8
    with pytest.raises(ValueError, match="column-stacked density matrices"):
        seq.propagator(columns=np.eye(9)[:, :2])


@pytest.mark.validation
def test_two_level_rotation_matches_the_pulse_area():
    """A resonant Gaussian on an ideal qubit gives exp(-iθX/2) with θ = 2π|m|A∫E dt."""
    q = Qubit(freq=5.0, label="q")
    chip = Chip([q])
    chip.wire(ChargeDrive(q, label="xy"))
    m = chip.drive_matrix_elements("q")["xy"]
    envelope = Gaussian(duration=40.0, sigmas=4.0, amplitude=0.01)
    seq = QuantumSequence(chip)
    seq.schedule("xy", envelope=envelope, freq=chip.freq("q"), phase=-np.angle(m))
    block = computational_block(
        seq.propagator(frame="rotating", options={"atol": 1e-13, "rtol": 1e-11, "nsteps": 10**7}), ["q"])
    sigma = 40.0 / 8.0
    area = 0.01 * sigma * np.sqrt(2 * np.pi) * erf(20.0 / (np.sqrt(2) * sigma))
    theta = 2 * np.pi * abs(m) * area
    ideal = expm(-0.5j * theta * np.array([[0, 1], [1, 0]]))
    assert block.fidelity(ideal) > 1 - 1e-9
