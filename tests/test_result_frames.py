"""Results record their integration frame and map states and targets between it and the lab frame."""

import numpy as np
import pytest
from scipy.linalg import expm

from quchip import (
    RWA,
    Capacitive,
    ChargeDrive,
    Chip,
    DuffingTransmon,
    ExcitationCutoff,
    QuantumSequence,
    Resonator,
    Square,
)
from quchip.declarative import DeviceModel, parameter
from quchip.declarative.parameters import Scalar
from quchip.engine.frames import FrameMap


class TiltedMode(DeviceModel):
    """A mode whose native basis is not its energy basis."""

    freq: Scalar = parameter(default=4.0)
    mixing: Scalar = parameter(default=0.3)

    def local_hamiltonian(self, op, p):
        return p.freq * op.n + p.mixing * op.sigma_x + 0.2 * op.sigma_y


def tight(backend):
    """Solver tolerances far below the checked differences."""
    if backend == "dynamiqs":
        dq = pytest.importorskip("dynamiqs")
        return {"method": dq.method.Tsit5(rtol=1e-10, atol=1e-12)}
    return {"atol": 1e-12, "rtol": 1e-10}


def array(chip, state):
    return np.asarray(chip.backend.to_array(state))


def test_dressed_label_targets_on_cutoff_and_batch_results():
    """Compact results read their dressed targets, and batch finals equal the last point of each history."""
    q0 = DuffingTransmon(freq=5.00, anharmonicity=-0.25, levels=3, label="q0", T1=1e4)
    q1 = DuffingTransmon(freq=5.05, anharmonicity=-0.25, levels=3, label="q1", T1=1e4)
    r = Resonator(freq=6.5, levels=4, label="r")
    chip = Chip([q0, q1, r], [Capacitive(q0, q1, g=0.01), Capacitive(q1, r, g=0.05)], approximation=RWA(),
                frame="rotating").with_space(ExcitationCutoff(2))
    label = {"q0": 0, "q1": 1}
    times = np.linspace(0.0, 20.0, 101)
    start = chip.compact_state(label)
    closed = QuantumSequence(chip).simulate(times, initial_state=start, dissipation=False, options=tight("qutip"))
    assert closed.stats["excitation_reduction"]["exact"]
    np.testing.assert_allclose(closed.overlap(label), 1.0, atol=1e-8)

    qa = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="qa")
    qb = DuffingTransmon(freq=5.3, anharmonicity=-0.25, levels=3, label="qb")
    chip = Chip([qa, qb], [Capacitive(qa, qb, g=0.02)], frame="rotating")
    xy = ChargeDrive(qa, label="xy")
    chip.wire(xy)
    sequence = QuantumSequence(chip)
    pulse = sequence.schedule(xy, envelope=Square(duration=20.0, amplitude=0.01), freq=chip.freq(qa))
    batch = sequence.simulate_batch(pulse.vary("amplitude", np.linspace(0.005, 0.03, 4)), duration=20.0,
                                    progress=False, options=tight("qutip"))
    ket = chip.state(qa=1)
    finals = batch.final_overlap_magnitudes([{"qa": 1}] * 4)
    amplitudes = batch.final_amplitudes([ket] * 4, frame="lab")

    for point, final, amplitude in zip(batch.results, finals, amplitudes):
        assert final == pytest.approx(point.overlap({"qa": 1})[-1], abs=1e-12)
        assert amplitude == pytest.approx(point.amplitude_array(ket, frame="lab")[-1], abs=1e-12)
    np.testing.assert_allclose(finals, np.abs(amplitudes) ** 2, atol=1e-12)
    assert np.ptp(finals) > 0.5


def test_every_result_reports_its_frame():
    """Pulse, trajectory, batch, steady-state and partitioned results name their integration frame."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q", T1=1e4)
    p = DuffingTransmon(freq=5.4, anharmonicity=-0.25, levels=3, label="p", T1=1e4)
    chip = Chip([q, p], frame={"q": 4.9, "p": 5.3})
    xy = ChargeDrive(q, label="xy")
    chip.wire(xy)
    sequence = QuantumSequence(chip)
    pulse = sequence.schedule(xy, envelope=Square(duration=5.0, amplitude=0.01), freq=5.0)
    times = np.linspace(0.0, 5.0, 11)
    results = {
        "pulse": sequence.simulate(times, partition=False),
        "trajectories": sequence.simulate(times, solver="mcsolve", partition=False,
                                          run_args={"ntraj": 2, "seeds": 1}, initial_state={"q": 1}),
        "steady state": chip.steadystate(),
        "batch point": sequence.simulate_batch(pulse.vary("amplitude", [0.01, 0.02]), tlist=times,
                                               progress=False).results[0],
    }
    results["trajectory average"] = results["trajectories"].average()
    for name, result in results.items():
        assert result.frame.frequencies == {"q": 4.9, "p": 5.3}, name
        assert result.frame.mode == "dict", name

    partitioned = sequence.simulate(times, partition=True)
    assert len(partitioned.components) == 2
    assert partitioned.frame.frequencies == {"q": 4.9, "p": 5.3}
    joint = partitioned.state_at(5.0, frame="lab")
    np.testing.assert_allclose(array(chip, joint), array(chip, results["pulse"].state_at(5.0, frame="lab")),
                               atol=1e-6)


@pytest.mark.parametrize(
    "namespace", [pytest.param("numpy", marks=pytest.mark.unit), pytest.param("jax", marks=pytest.mark.e2e)]
)
def test_frame_map_with_two_native_bases_matches_the_exponential_of_the_frame_generator(namespace):
    """Two devices whose native bases are not their energy bases: U(t)† X U(t) and its inverse for any X."""
    xp = np if namespace == "numpy" else pytest.importorskip("jax.numpy")
    a = TiltedMode(levels=3, label="a")
    b = TiltedMode(freq=4.3, mixing=0.2, levels=4, label="b")
    chip = Chip([a, b], [Capacitive(a, b, g=0.02)], basis="native", frame={"a": 3.7, "b": 4.4})
    resolution = chip.resolve()
    frame_map = FrameMap.create(resolution.resolved_frame, ("a", "b"), resolution.bases, xp)
    assert all(transform is not None for transform in frame_map.transforms)
    levels = [record.energy_vectors @ np.diag(np.arange(size)) @ record.energy_vectors.conj().T
              for record, size in ((resolution.bases["a"], 3), (resolution.bases["b"], 4))]
    generator = 3.7 * np.kron(levels[0], np.eye(4)) + 4.4 * np.kron(np.eye(3), levels[1])
    rotation = expm(2j * np.pi * 1.7 * generator)
    rng = np.random.default_rng(5)
    psi = rng.normal(size=12) + 1j * rng.normal(size=12)
    stack = rng.normal(size=(2, 12, 12)) + 1j * rng.normal(size=(2, 12, 12))

    np.testing.assert_allclose(frame_map.kets(xp.asarray(psi), 1.7), rotation @ psi, atol=1e-12)
    in_frame = frame_map.operators(xp.asarray(stack), 1.7)
    np.testing.assert_allclose(in_frame, rotation @ stack @ rotation.conj().T, atol=1e-12)
    np.testing.assert_allclose(frame_map.operators(in_frame, 1.7, to_lab=True), stack, atol=1e-12)
