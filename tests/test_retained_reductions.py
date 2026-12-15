"""Returned reductions retain matrices and channels beyond first-transition summaries."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quchip import Capacitive, Chip, DuffingTransmon, Resonator, RWA, eliminate


@pytest.mark.validation
@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_sw_bus_keeps_collective_dark_and_bright_decay(backend):
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=2, label="a")
    b = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=2, label="b")
    bus = Resonator(freq=7.0, levels=3, T1=100.0, label="bus")
    full = Chip(
        [a, b, bus], [Capacitive(a, bus, g=0.05), Capacitive(b, bus, g=0.05)], backend=backend, approximation=RWA()
    )
    reduced = eliminate(full, "bus").chip
    jumps = [
        np.asarray(reduced.backend.to_array(op))
        for op in reduced.backend._collapse_operators(reduced.resolve(frame="lab"))
    ]
    dark = np.array([0, 1, -1, 0]) / np.sqrt(2)
    bright = np.array([0, 1, 1, 0]) / np.sqrt(2)
    assert sum(np.linalg.norm(op @ dark) ** 2 for op in jumps) == pytest.approx(0.0, abs=1e-20)
    expected_bright_rate = np.sin(np.sqrt(2) * 0.05 / 2.0) ** 2 / 100.0
    assert sum(np.linalg.norm(op @ bright) ** 2 for op in jumps) == pytest.approx(expected_bright_rate)


def test_traced_reduced_chip_keeps_the_concrete_drive_bands():
    """Tracing a survivor coupling of an exactly reduced chip reproduces the concrete drive terms."""
    from quchip import ChargeDrive, ControlEquipment, Gaussian, QuantumSequence

    a = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3, label="a")
    b = DuffingTransmon(freq=5.2, anharmonicity=-0.3, levels=3, label="b")
    bus = Resonator(freq=7.0, levels=3, label="bus")
    couplings = [Capacitive(a, bus, g=0.05), Capacitive(b, bus, g=0.05), Capacitive(a, b, g=0.002, label="ab")]
    full = Chip([a, b, bus], couplings, control_equipment=ControlEquipment([ChargeDrive(a, label="da")]),
                frame=5.1, approximation=RWA(), backend="dynamiqs")
    reduced = eliminate(full, "bus", method="exact").chip

    def drive_operators(g):
        sequence = QuantumSequence(reduced.with_params({"ab.g": g}))
        sequence.schedule("da", envelope=Gaussian(duration=20.0, amplitude=0.02), freq=5.0)
        result = sequence.build_problem(tlist=np.array([0.0, 20.0]), dissipation=False).engine_result
        return jnp.stack([jnp.asarray(term.operator.to_dense()) for term in result.dynamic_terms])

    concrete = np.asarray(drive_operators(0.002))
    traced = np.asarray(jax.jit(drive_operators)(0.002))
    assert traced.shape == concrete.shape
    np.testing.assert_allclose(traced, concrete, atol=1e-12)
