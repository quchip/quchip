"""The isolated charge sign [φ, n] = +i agrees with the handedness of a pulsed virtual Z."""


import numpy as np
import pytest

from quchip import (
    RWA,
    ChargeBasisTransmon,
    ChargeDrive,
    Chip,
    DuffingTransmon,
    FluxTunableTransmon,
    Fluxonium,
    KerrCavity,
    QuantumSequence,
    Qubit,
    Resonator,
    Square,
)

DEVICES = {
    "duffing": lambda: DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q"),
    "resonator": lambda: Resonator(freq=6.0, levels=3, label="q"),
    "kerr_cavity": lambda: KerrCavity(freq=6.0, kerr=0.001, levels=3, label="q"),
    "qubit": lambda: Qubit(freq=5.0, label="q"),
    "flux_tunable": lambda: FluxTunableTransmon(freq=5.0, anharmonicity=-0.25, flux_bias=0.2, asymmetry=0.3,
                                                levels=3, label="q"),
    "charge_basis": lambda: ChargeBasisTransmon(E_C=0.25, E_J=12.5, num_basis=21, levels=3, basis="eigen",
                                                label="q"),
    "charge_basis_offset": lambda: ChargeBasisTransmon(E_C=1.0, E_J=1.0, n_g=0.25, num_basis=21, levels=3,
                                                       basis="eigen", label="q"),
    "fluxonium": lambda: Fluxonium(E_C=1.0, E_J=4.0, E_L=1.0, phi_ext=0.5, levels=3, num_basis=100,
                                   basis="eigen", label="q"),
}


def _matrix(operator):
    return np.asarray(operator.matrix() if hasattr(operator, "matrix") else operator)


def _upward_elements(device):
    """Return ``(<1|Q|0>, <1|P|0>)`` in the isolated energy basis."""
    vectors = np.asarray(Chip([device]).resolve().bases[device.label].energy_vectors)
    charge, phase = _matrix(device.charge_coupling_operator()), _matrix(device.phase_coupling_operator())
    return vectors[:, 1].conj() @ charge @ vectors[:, 0], vectors[:, 1].conj() @ phase @ vectors[:, 0]


@pytest.mark.unit
@pytest.mark.parametrize("name", [name for name in DEVICES if name != "qubit"])
def test_charge_over_phase_element_is_positive_imaginary(name):
    """<1|Q|0>/<1|P|0> is +i times a positive number, the sign of [φ, n] = +i, whatever the eigenvector phases."""
    charge, phase = _upward_elements(DEVICES[name]())
    ratio = charge / phase
    # Energy eigenvectors of these real Hamiltonians are real up to one phase each, which cancels in the ratio.
    assert abs(ratio.real) < 1e-10 * abs(ratio)
    assert ratio.imag > 0


@pytest.mark.unit
@pytest.mark.parametrize("n_g", [0.0, 0.25])
def test_charge_basis_sine_obeys_the_commutator_of_the_textbook_sign(n_g):
    """With e^{iφ} raising n, [H, n] = i E_J sin φ, so (E_u − E_l) <u|n|l> = i E_J <u|sin φ|l> on every pair."""
    device = ChargeBasisTransmon(E_C=1.0, E_J=1.0, n_g=n_g, num_basis=21, levels=4, label="q")
    space = device.local_space()
    energies, vectors = np.linalg.eigh(np.asarray(device.unresolved_hamiltonian().matrix()))
    charge = vectors.conj().T @ np.asarray(space.matrix("n")) @ vectors
    sine = vectors.conj().T @ np.asarray(space.matrix("sin_phi")) @ vectors
    # The relation is an exact matrix identity in the truncated charge basis, up to diagonalization roundoff.
    np.testing.assert_allclose((energies[:, None] - energies[None, :]) * charge, 1j * 1.0 * sine, atol=1e-10)


def test_virtual_z_between_two_half_pi_pulses_sets_the_handedness():
    """Two real π/2 charge pulses with vz(π/4) between them take |0⟩ to the Bloch vector (1/2, −1/2, −1/√2)."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=2, label="q")
    chip = Chip([q], frame="rotating", approximation=RWA())
    chip.wire(ChargeDrive(q, label="xy"))
    envelope = Square(duration=20.0)
    amplitude = float(chip.rotation_amplitude(q, "xy", envelope, angle=np.pi / 2))
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=envelope.with_params({"amplitude": amplitude}), freq=chip.freq(q))
    sequence.vz(q, np.pi / 4)
    sequence.schedule("xy", envelope=envelope.with_params({"amplitude": amplitude}), freq=chip.freq(q))
    result = sequence.simulate(tlist=[0.0, 40.0], states="final", options={"atol": 1e-12, "rtol": 1e-10})
    ground, excited = np.asarray(result.final_state.full()).ravel()
    bloch = [2 * np.real(np.conj(ground) * excited), 2 * np.imag(np.conj(ground) * excited),
             abs(ground) ** 2 - abs(excited) ** 2]
    # m = i: a real pulse turns about +y, and vz(θ) turns later pulse axes by +θ about z.
    np.testing.assert_allclose(bloch, [0.5, -0.5, -1 / np.sqrt(2)], atol=1e-8)
