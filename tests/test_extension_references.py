"""Physics checks for the reference classes of the extension guide."""

from __future__ import annotations

from quchip.approximations import RWA


import jax
import jax.numpy as jnp
import numpy as np
import pytest

import quchip
from quchip import ChargeDrive, Chip, QuantumSequence, Square
from tests.extension_guide import LossyKerrCavity, SpinHalf


def test_spin_half_traverses_projection_drive_serialization_and_jax_paths(jax_arrays):
    """A custom spin retains its drive bands and gives the analytical slope of its upper energy."""
    spin = SpinHalf(freq=4.0, basis="eigen", label="spin")
    drive = ChargeDrive(spin, label="xy")
    chip = Chip([spin], frame="rotating", approximation=RWA())
    chip.wire(drive)
    sequence = QuantumSequence(chip)
    sequence.schedule(drive, envelope=Square(duration=5.0, amplitude=0.02), freq=4.0)

    assert len(sequence.resolve().dynamic_terms) == 2
    restored = Chip.from_dict(chip.to_dict())["spin"]
    assert isinstance(restored, SpinHalf)
    assert restored.freq == pytest.approx(4.0)

    gradient = jax.grad(
        lambda freq: jnp.real(SpinHalf(freq=freq).unresolved_hamiltonian().matrix(backend=jax_arrays)[1, 1])
    )(4.0)
    assert gradient == pytest.approx(0.5)


def test_lossy_kerr_two_photon_fock_state_follows_exact_decay_law():
    """A two-photon jump removes the second Fock level at twice the specified rate."""
    rate = 0.004
    cavity = LossyKerrCavity(freq=5., kerr=.02, two_photon_loss_rate=rate, levels=4, label="cat")
    chip = Chip([cavity])
    channel = next(c for c in cavity.collapse_channels() if c.name == "two_photon_loss")
    lowering = np.diag(np.sqrt(np.arange(1, 4)), k=1)
    np.testing.assert_allclose(channel.operator.matrix(), lowering @ lowering)
    times = np.linspace(0., 80., 5)
    result = quchip.simulate(chip, [], times, initial_state=chip.bare_state({cavity: 2}),
                             e_ops={cavity: cavity.number_operator()})
    np.testing.assert_allclose(result.expect(cavity), 2 * np.exp(-2 * rate * times), rtol=2e-5, atol=2e-7)
