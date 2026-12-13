from __future__ import annotations

import numpy as np

from quchip import ChargeBasisTransmon, ChargeDrive, Chip, Capacitive, ControlEquipment, Resonator, Square
from quchip.dynamics.solve import build_problem
from quchip.declarative import CollapseChannel, CouplingModel, Scalar, parameter
from quchip.control.ops import DriveOp


def test_attached_physics_uses_one_resolved_local_basis() -> None:
    class SharedChargeLoss(CouplingModel):
        g: Scalar = parameter(unit="GHz")
        rate: Scalar = parameter(unit="1/ns")

        def interaction(self, a, b, p):
            return p.g * (a.charge * b.charge)

        def dissipation(self, a, b, p):
            return (CollapseChannel(a.charge * b.I + a.I * b.charge, p.rate, "shared_charge"),)

    device = ChargeBasisTransmon(
        E_C=0.25,
        E_J=12.0,
        num_basis=9,
        basis="eigen",
        levels=3,
        label="q",
        T1=30_000.0,
        coupling_channel="charge",
    )
    drive = ChargeDrive(device, label="xy")
    resonator = Resonator(freq=7.0, levels=2, label="r")
    coupling = Capacitive(device, resonator, g=0.02)
    chip = Chip(
        [device, resonator],
        couplings=[coupling, SharedChargeLoss(device, resonator, g=0.0, rate=1e-4)],
        control_equipment=ControlEquipment([drive]),
    )
    pulse = DriveOp(
        target_label="q",
        drive_label="xy",
        envelope=Square(duration=10.0, amplitude=0.01),
        freq=5.0,
        start_time=0.0,
    )

    problem = build_problem(
        chip,
        [pulse],
        np.linspace(0.0, 10.0, 11),
        initial_state={device: 1, resonator: 0},
        e_ops=chip.e_ops(q=["n", "charge"]),
    )

    assert problem.engine_result.dims == (3, 2)
    assert all(term.operator.shape == (6, 6) for term in problem.engine_result.dynamic_terms)
    assert all(term.operator.shape == (6, 6) for term in problem.engine_result.collapse_terms)
    assert any(term.channel == "shared_charge" for term in problem.engine_result.collapse_terms)
    assert all(np.asarray(chip.backend.to_array(op)).shape == (6, 6) for op in problem.e_ops)
    assert np.asarray(chip.backend.to_array(problem.initial_state)).shape == (6, 1)
    matrix = np.asarray(problem.engine_result.hamiltonian().matrix(t=0.0))
    np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-10)
