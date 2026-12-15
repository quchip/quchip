"""Drive classes dispatch to physical operators via Protocols when available."""

from __future__ import annotations

import numpy as np
import pytest

from quchip.control.drive import ChargeDrive
from quchip.control.signal import AnalyticSignal
from quchip.declarative import DeviceModel, LocalOps, Scalar, parameter
from quchip.declarative.signals import Constant


pytestmark = pytest.mark.unit


_UNIT_SIGNAL = AnalyticSignal(Constant(1.0 + 0.0j))


class _CapabilityFreeDevice(DeviceModel):
    freq: Scalar = parameter(positive=True, unit="GHz")

    def local_hamiltonian(self, op: LocalOps, p: object):
        return self.freq * op.n


def test_drive_rejects_device_without_requested_capability():
    """A drive never invents a physical operator absent from its target device."""
    device = _CapabilityFreeDevice(freq=5.0, levels=3, label="plain")

    with np.testing.assert_raises_regex(TypeError, "charge_coupling_operator"):
        ChargeDrive(target=device).hamiltonian(device, _UNIT_SIGNAL)


def test_phase_drive_uses_the_supplied_phase_operator():
    """Unit drive strength couples directly to the declared phase matrix."""
    from quchip import PhaseDrive
    from quchip.interop.eigenbasis import EigenbasisDevice

    phase = np.array([[0., .3j], [-.3j, 0.]])
    atom = EigenbasisDevice(np.array([0., 5.]), phase_operator=phase, label="atom")
    np.testing.assert_allclose(PhaseDrive().hamiltonian(atom, _UNIT_SIGNAL).matrix(t=0.), phase)
