"""Independent components preserve state order, correlations and observable indexing."""

from __future__ import annotations

from quchip.approximations import RWA

import numpy as np
import pytest

from quchip import Capacitive, ChargeDrive, Chip, DuffingTransmon, Gaussian
from quchip.dynamics.partition_split import split_e_ops
from quchip.control.sequence import QuantumSequence


def _four_qubits():
    return [DuffingTransmon(freq=5.0 + 0.1 * i, anharmonicity=-0.25, levels=3, label=f"q{i}") for i in range(4)]


def _disconnected_chip(*, lossy=False, interleaved=False):
    q0, q1, q2, q3 = _four_qubits()
    if lossy:
        q0.T1 = q1.T1 = 50.0
    devices = [q0, q2, q1, q3] if interleaved else [q0, q1, q2, q3]
    couplings = [Capacitive(q0, q1, g=.005, label="c01"), Capacitive(q2, q3, g=.005, label="c23")]
    return Chip(devices, couplings, frame="rotating", approximation=RWA())


def test_split_e_ops_hub_three_correlators_all_get_correct_indices():
    """Every correlator sharing a hub label gets its index re-pointed to the factor's final position, not the last."""
    q0, q1, q2, q3 = _four_qubits()
    chip = Chip([q0, q1, q2, q3])  # no couplings: four singleton components
    part = chip.partition()
    comp_q2 = part.owner_of("q2")
    e_ops = {
        ("q0", "q2"): ("A0", "B0"),
        ("q1", "q2"): ("A1", "B1"),
        ("q3", "q2"): ("A3", "B3"),
    }
    per, plan = split_e_ops(part, e_ops)
    assert per[comp_q2]["q2"] == ["B0", "B1", "B3"]
    for key, expected_index in (
        (("q0", "q2"), 0),
        (("q1", "q2"), 1),
        (("q3", "q2"), 2),
    ):
        cross = plan[key]
        assert cross.b.component == comp_q2 and cross.b.key == "q2"
        assert cross.b.index == expected_index


def test_final_state_mixed_ket_and_dm_components_promotes_to_joint_dm():
    """When components disagree on trajectory kind, final_state promotes each to a density matrix before tensoring."""
    from quchip.dynamics.solve import simulate
    from quchip.results.partitioned import PartitionedSimulationResult

    chip = _disconnected_chip(lossy=True)
    tlist = np.linspace(0.0, 5.0, 6)
    result = simulate(chip, [], tlist, solver=None)
    assert isinstance(result, PartitionedSimulationResult)

    # Pin the premise: components disagree on trajectory kind.
    backend = result.components[0]._backend
    assert backend.is_ket(result.components[1].final_state)
    assert not backend.is_ket(result.components[0].final_state)

    final = result.final_state

    assert not backend.is_ket(final)
    arr = np.asarray(backend.to_array(final), dtype=complex)
    assert arr.ndim == 2 and arr.shape[0] == arr.shape[1]
    assert np.isclose(np.trace(arr).real, 1.0, atol=1e-6)


def test_sequence_simulate_partitions_by_default():
    """QuantumSequence.simulate() partitions by default, matching an explicit joint (partition=False) solve."""
    from quchip.results.partitioned import PartitionedSimulationResult

    chip = _disconnected_chip()
    drives = [ChargeDrive(target=chip[label], label="d" + label[-1]) for label in ("q0", "q2")]
    chip.wire(*drives)
    seq = QuantumSequence(chip)
    for line, label in zip(drives, ("q0", "q2"), strict=True):
        seq.schedule(line, envelope=Gaussian(duration=20., sigmas=3., amplitude=.02), freq=chip.freq(label))
    e_ops = chip.e_ops(q0="Z", q2="Z")
    result = seq.simulate(e_ops=e_ops)
    assert isinstance(result, PartitionedSimulationResult)

    joint = seq.simulate(tlist=result.times, e_ops=e_ops, partition=False)
    assert np.allclose(np.asarray(result.expect("q0")), np.asarray(joint.expect("q0")), atol=1e-8)


def test_partitioned_final_state_matches_joint_in_interleaved_device_order():
    """final_state matches the joint solve even when the chip's device order interleaves components differently."""
    # The partition order q0,q1,q2,q3 differs from the input order. Excite q2 to detect a swap.
    from quchip.dynamics.solve import simulate
    chip = _disconnected_chip(interleaved=True)
    tlist = np.linspace(0.0, 5.0, 6)

    joint = simulate(chip, [], tlist, initial_state={"q2": 1}, partition=False)
    split = simulate(chip, [], tlist, initial_state={"q2": 1})

    assert split.device_order == ("q0", "q2", "q1", "q3")
    assert len(split.states) == len(tlist)
    for left, right in zip(joint.states, split.states, strict=True):
        np.testing.assert_allclose(joint._backend.to_array(left), joint._backend.to_array(right), atol=1e-5)
    np.testing.assert_allclose(joint._backend.to_array(joint.final_state),
                               joint._backend.to_array(split.final_state), atol=1e-5)


def test_partitioned_list_observable_keeps_its_length_beside_a_correlator():
    """A list observable keeps its two traces when a correlator's factor shares its device."""
    from quchip import Resonator

    q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=2, label="q", T1=50.0)
    r = Resonator(freq=6.0, levels=2, label="r", T1=50.0)
    chip = Chip([q, r], backend="qutip", frame="rotating")
    n = q.number_operator()
    result = QuantumSequence(chip).simulate(
        [0.0, 0.1], initial_state={"q": 1, "r": 1}, states="none",
        e_ops={"q": [n, 2 * n], ("q", "r"): (n, r.number_operator())},
    )

    with pytest.raises(ValueError, match="contains 2 traces"):
        result.expect(q)
    with pytest.raises(IndexError):
        result.expect(q, index=2)
    decay = np.exp(-0.1 / 50.0)
    np.testing.assert_allclose(result.expect(q, index=0), [1.0, decay], rtol=1e-6)
    np.testing.assert_allclose(result.expect(q, index=1), [2.0, 2.0 * decay], rtol=1e-6)
    np.testing.assert_allclose(result.expect(("q", "r")), [1.0, decay**2], rtol=1e-6)
    np.testing.assert_allclose(result.expect_final(("q", "r")), decay**2, rtol=1e-6)
