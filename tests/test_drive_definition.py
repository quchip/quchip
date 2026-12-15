"""Declarative drive extension contract."""

from __future__ import annotations

from quchip.approximations import Exact

import quchip
import numpy as np
import pytest
from quchip import DeviceDrive, DuffingTransmon


pytestmark = pytest.mark.unit


def test_custom_drive_compiles_from_physical_iq_quadratures() -> None:
    class QuadratureDrive(DeviceDrive):
        def hamiltonian(self, target, signal):
            return signal.i * target.charge_coupling_operator() - signal.q * target.phase_coupling_operator()

    mode = DuffingTransmon(5.0, -0.25, levels=3, label="q")
    drive = QuadratureDrive(mode, label="quadrature")
    chip = quchip.Chip([mode], control_equipment=quchip.ControlEquipment([drive]))
    sequence = quchip.QuantumSequence(chip)
    sequence.schedule(drive, envelope=quchip.Square(duration=2.0, amplitude=0.01))

    result = sequence.resolve()

    assert any(term.origin == "drive" for term in result.dynamic_terms)
    values = [
        term.time_dependence.signal.evaluate(0.25, xp=np) for term in result.dynamic_terms if term.origin == "drive"
    ]
    assert any(abs(value) > 0.0 for value in values)


def test_drive_hamiltonian_accepts_nonlinear_signal_algebra() -> None:
    class QuadraticFlux(DeviceDrive):
        def hamiltonian(self, target, signal):
            return (signal.i * signal.i) * target.flux_coupling_operator()

    mode = DuffingTransmon(5.0, -0.25, levels=3, label="q")
    drive = QuadraticFlux(mode, label="quadratic")
    chip = quchip.Chip([mode], approximation=Exact(), control_equipment=quchip.ControlEquipment([drive]))
    sequence = quchip.QuantumSequence(chip)
    sequence.schedule(drive, envelope=quchip.Square(duration=2.0, amplitude=0.2))

    terms = [term for term in sequence.resolve().dynamic_terms if term.origin == "drive"]

    assert len(terms) == 1
    assert terms[0].time_dependence.signal.evaluate(1.0, xp=np) == pytest.approx(0.04)
