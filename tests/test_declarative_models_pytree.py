from __future__ import annotations

import jax.tree_util as jtu

from quchip.declarative import DeviceModel, Scalar, parameter

import pytest


pytestmark = pytest.mark.unit


class _Oscillator(DeviceModel):
    freq: Scalar = parameter(positive=True, unit="GHz")

    def local_hamiltonian(self, op, p):
        return p.freq * op.n


class _ProjectedOscillator(_Oscillator):
    structural_setting_names = ("basis",)
    requires_projection_levels = True


def test_a_device_with_structural_basis_still_saves_the_projection():
    """A custom pytree setting does not supply the device's saved form."""
    from quchip import Chip

    device = _ProjectedOscillator(freq=5.0, levels=5, label="p")
    device.projection_levels = 3
    device.basis = "eigen"
    saved = Chip([device]).to_dict()
    assert Chip.from_dict(saved).resolve().dims == (3,)


def test_device_model_pytree_round_trip_preserves_declared_noise_and_reference_freq():
    """DeviceModel pytree round-trip preserves declared params, noise params, and a reference-frequency override."""
    device = _Oscillator(freq=5.0, levels=3, T1=30_000.0)
    device.reference_freq = 4.9
    leaves, treedef = jtu.tree_flatten(device)
    restored = jtu.tree_unflatten(treedef, leaves)
    assert restored.freq == device.freq
    assert restored.T1 == device.T1
    assert restored.reference_freq == device.reference_freq


def test_basis_written_on_a_fock_device_survives_saving_and_the_pytree():
    """A basis and projection_levels written on a Resonator survive to_dict, Chip.from_dict and the pytree."""
    from quchip import Chip, Resonator

    plain = Resonator(freq=5.0, levels=5, label="p")
    assert "basis" not in plain.to_dict() and "projection_levels" not in plain.to_dict()

    r = Resonator(freq=5.0, levels=5, label="r")
    r.basis = "eigen"
    r.projection_levels = 3
    chip = Chip([r])
    assert Chip.from_dict(chip.to_dict()).resolve().dims == (3,)

    restored = jtu.tree_unflatten(*reversed(jtu.tree_flatten(r)))
    assert (restored.basis, restored.projection_levels, restored.resolved_dimension()) == ("eigen", 3, 3)
