"""Dense crosstalk matrix view on ``ControlEquipment``: extract/perturb/rehydrate/simulate."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import quchip

from quchip.chip.chip import Chip
from quchip.control import ChargeDrive, ControlEquipment, Crosstalk, Gain
from quchip.control.envelopes import Square
from quchip.devices.transmon.duffing import DuffingTransmon
from quchip.dynamics.solve import simulate
from quchip.declarative.signals import Carrier, Constant, Multiply
from quchip.control.ops import DriveOp
from quchip.utils.constants import TWO_PI


def _build_two_drive_chip(beta_xt: float = 0.1):
    q1 = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=3, label="q1")
    q2 = DuffingTransmon(freq=5.5, anharmonicity=-0.2, levels=3, label="q2")
    d1 = ChargeDrive(target=q1, label="d1")
    d2 = ChargeDrive(target=q2, label="d2")
    equip = ControlEquipment(
        lines=[d1, d2],
        signal_chain=[Crosstalk(source=d1.label, victim=d2.label, beta=beta_xt)],
    )
    chip = Chip([q1, q2])
    chip.set_frame("lab")
    chip.connect(equip)
    return chip, equip, d1, d2


def test_crosstalk_matrix_extract_shape_and_labels() -> None:
    """Matrix view reports wiring-order labels and populates the right cell."""
    _, equip, d1, d2 = _build_two_drive_chip(beta_xt=0.1)

    m = equip.crosstalk_matrix()

    assert m.labels == (d1.label, d2.label)
    assert m.beta.shape == (2, 2)
    assert m.theta.shape == (2, 2)
    assert m.delay.shape == (2, 2)
    # Diagonal convention: beta=1, theta=0, delay=0.
    assert m.beta[0, 0] == pytest.approx(1.0)
    assert m.beta[1, 1] == pytest.approx(1.0)
    # Off-diagonal: Crosstalk(source=d1, victim=d2) -> beta[victim=1, source=0]
    assert m.beta[1, 0] == pytest.approx(0.1)
    assert m.beta[0, 1] == pytest.approx(0.0)


def test_crosstalk_delay_transforms_the_complete_carrier_signal() -> None:
    source = quchip.control.AnalyticSignal(
        program=Multiply((Constant(0.3 + 0.2j), Carrier(TWO_PI * 4.7, sign=-1))),
        carrier=4.7,
    )
    transform = Crosstalk(
        source="source",
        victim="victim",
        beta=0.12,
        theta=0.31,
        delay=0.08,
    )

    delivered = transform.apply({("source", 0): source})[("victim", 0)]
    time = 0.43

    expected = 0.12 * np.exp(1j * 0.31) * source.evaluate(time - 0.08, xp=np)
    assert delivered.evaluate(time, xp=np) == pytest.approx(expected)


def test_set_crosstalk_matrix_roundtrip_changes_simulation() -> None:
    """Perturbing a matrix entry and re-injecting it changes simulate() output."""
    chip, equip, d1, d2 = _build_two_drive_chip(beta_xt=0.1)

    envelope = Square(duration=40.0, amplitude=0.1)
    drive_op = DriveOp(
        target_label="q1",
        envelope=envelope,
        freq=5.0,
        start_time=0.0,
        drive_label=d1.label,
    )
    tlist = np.linspace(0.0, 40.0, 201)

    baseline = simulate(chip, [drive_op], tlist)
    p_q2_baseline = baseline.population("q2", 1)

    matrix = equip.crosstalk_matrix()
    perturbed_beta = np.array(matrix.beta, dtype=float, copy=True)
    perturbed_beta[1, 0] = 0.35  # was 0.1

    equip.set_crosstalk_matrix(perturbed_beta)

    perturbed = simulate(chip, [drive_op], tlist)
    p_q2_perturbed = perturbed.population("q2", 1)

    assert np.max(np.abs(p_q2_perturbed - p_q2_baseline)) > 1e-3, (
        "Perturbing the off-diagonal crosstalk amplitude should change "
        "the victim population trajectory."
    )
    edges = equip.crosstalks
    beta_12 = next(
        e.beta for e in edges if e.source == d1.label and e.victim == d2.label
    )
    assert float(beta_12) == pytest.approx(0.35)


def test_unwire_restricts_matrix_to_remaining_lines() -> None:
    """Removing one line preserves the matrix entries among surviving lines."""
    qubits = [
        DuffingTransmon(freq=5.0 + 0.2 * i, anharmonicity=-0.2, levels=2, label=f"q{i}")
        for i in range(3)
    ]
    drives = [ChargeDrive(target=qubit, label=f"d{i}") for i, qubit in enumerate(qubits)]
    equipment = ControlEquipment(drives)
    equipment.set_crosstalk_matrix(np.array([
        [1.0, 0.1, 0.2],
        [0.3, 1.0, 0.4],
        [0.5, 0.6, 1.0],
    ]))
    chip = Chip(qubits, control_equipment=equipment)

    chip.unwire(drives[1])

    reduced = chip.control_equipment.crosstalk_matrix()
    assert reduced.labels == ("d0", "d2")
    np.testing.assert_allclose(reduced.beta, [[1.0, 0.2], [0.5, 1.0]])


def test_crosstalk_matrix_rejects_wrong_shape() -> None:
    """Construction and rebinding reject incompatible crosstalk dimensions."""
    _, equip, *_ = _build_two_drive_chip()
    with pytest.raises(ValueError):
        equip.set_crosstalk_matrix(np.zeros((3, 3)))
    equip.set_crosstalk_matrix(np.zeros((2, 2)))
    for name in ("beta", "theta", "delay"):
        with pytest.raises(ValueError, match="shape"):
            equip.signal_chain[0].with_parameter_value(name, np.zeros((1, 1)))


def test_set_crosstalk_matrix_list_with_traced_entry_is_differentiable():
    import jax
    import jax.numpy as jnp
    from quchip import ChargeDrive, DuffingTransmon
    from quchip.control.equipment import ControlEquipment

    q1 = DuffingTransmon(freq=5.3, anharmonicity=-0.26, levels=3)
    q2 = DuffingTransmon(freq=5.2, anharmonicity=-0.26, levels=3)

    def leak(b):
        eq = ControlEquipment([ChargeDrive(target=q1), ChargeDrive(target=q2)])
        eq.set_crosstalk_matrix([[1.0, b], [0.16, 1.0]])
        (matrix,) = eq.signal_chain
        return jnp.sum(matrix.beta)

    assert float(jax.grad(leak)(jnp.asarray(0.14))) == 1.0


def _two_line_equipment(chain):
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3, label="a")
    b = DuffingTransmon(freq=5.3, anharmonicity=-0.3, levels=3, label="b")
    chip = Chip([a, b])
    chip.wire(ChargeDrive(a, label="da"), ChargeDrive(b, label="db"), signal_chain=chain)
    return chip.control_equipment


def test_crosstalk_matrix_adds_repeated_edges_and_rejects_chains() -> None:
    """Repeated edges on one pair add; chained edges and a transform between crosstalks raise."""
    repeated = _two_line_equipment([Crosstalk("da", "db", beta=0.1), Crosstalk("da", "db", beta=0.2)])
    assert repeated.crosstalk_matrix().beta[1, 0] == pytest.approx(0.3)
    assert complex(repeated.tone_transfer("da", 5.0)["db"]) == pytest.approx(0.3)

    chained = _two_line_equipment([Crosstalk("da", "db", beta=0.1), Crosstalk("db", "da", beta=0.5)])
    with pytest.raises(ValueError, match="db -> da reads line 'db' after the crosstalk da -> db"):
        chained.crosstalk_matrix()

    split = _two_line_equipment([Crosstalk("da", "db", beta=0.1), Gain("db", 2.0), Crosstalk("da", "db", beta=0.1)])
    with pytest.raises(ValueError, match=r"Gain on \['db'\] sits between two crosstalk transforms"):
        split.crosstalk_matrix()


def test_set_crosstalk_matrix_keeps_the_place_of_the_crosstalk() -> None:
    """Writing back the reported matrix keeps the crosstalk before a later Gain and the transfer."""
    equipment = _two_line_equipment([Crosstalk("da", "db", beta=0.1), Gain("db", 2.0)])
    assert complex(equipment.tone_transfer("da", 5.0)["db"]) == pytest.approx(0.2)

    equipment.set_crosstalk_matrix(equipment.crosstalk_matrix().beta)

    assert [type(t).__name__ for t in equipment.signal_chain] == ["CrosstalkMatrix", "Gain"]
    assert complex(equipment.tone_transfer("da", 5.0)["db"]) == pytest.approx(0.2)


def test_crosstalk_matrix_refuses_a_path_back_to_its_own_source() -> None:
    """A self-edge changes the source transfer, while a crosstalk matrix has unit diagonal."""
    equipment = _two_line_equipment([Crosstalk("da", "da", 0.26)])
    with pytest.raises(ValueError, match="da -> da.*unit diagonal"):
        equipment.crosstalk_matrix()
    assert complex(equipment.tone_transfer("da", 5.0)["da"]) == pytest.approx(1.26)
    zero = _two_line_equipment([Crosstalk("da", "da", 0.0)])
    np.testing.assert_array_equal(zero.crosstalk_matrix().beta, np.eye(2))


@pytest.mark.parametrize("matrix", [False, True])
def test_an_identity_stage_cannot_move_the_leakage_across_a_gain(matrix) -> None:
    """Only the second stage leaks. It reads the amplified source and writes after the victim gain."""
    identity = _two_line_equipment([]).crosstalk_matrix() if matrix else Crosstalk("da", "db", 0.0)
    chain = [identity, Gain("da", 1.5), Gain("db", 2.0), Crosstalk("da", "db", 0.1, 0.37, 0.12)]
    equipment = _two_line_equipment(chain)
    m = equipment.crosstalk_matrix()
    equipment.set_crosstalk_matrix(m.beta, m.theta, m.delay)
    assert equipment.signal_chain[:2] == chain[1:3]
    expected = 1.5 * 0.1 * np.exp(1j * (0.37 + TWO_PI * 4.9 * 0.12))
    assert complex(equipment.tone_transfer("da", 4.9)["db"]) == pytest.approx(expected, rel=1e-12)


def test_crosstalk_matrix_follows_a_traced_edge_through_zero() -> None:
    """The zero edge before the gain is concrete. The one after it carries a nonzero slope."""
    import jax
    import jax.numpy as jnp

    def transfer(beta):
        equipment = _two_line_equipment([
            Crosstalk("da", "db", 0.0), Gain("db", 2.0),
            Crosstalk("da", "db", beta, 0.37, 0.12), Crosstalk("da", "db", -0.017, 0.46, 0.12),
        ])
        m = equipment.crosstalk_matrix()
        equipment.set_crosstalk_matrix(m.beta, m.theta, m.delay)
        return jnp.imag(equipment.tone_transfer("da", 4.9)["db"])

    slope = jax.jit(jax.grad(transfer))(0.0)
    assert float(slope) == pytest.approx(np.sin(0.37 + TWO_PI * 4.9 * 0.12), rel=1e-12)


@pytest.mark.unit
def test_crosstalk_axes_are_distinct_wired_lines_and_rejection_keeps_the_chain():
    from quchip import CrosstalkMatrix

    beta = np.array([[1., 0., 0.], [0., 1., 0.], [.31, .11, 1.]])
    zeros = np.zeros_like(beta)
    with pytest.raises(ValueError, match="distinct"):
        CrosstalkMatrix(("da", "da", "db"), beta, zeros, zeros)
    equipment = _two_line_equipment([Crosstalk("da", "db", .19), Gain("db", 2.)])
    original = equipment.signal_chain
    for labels, reason in ((["da", "da", "db"], "distinct"), (["da", "absent", "db"], "absent")):
        with pytest.raises(ValueError, match=reason):
            equipment.set_crosstalk_matrix(beta, labels=labels)
        assert equipment.signal_chain == original
        assert complex(equipment.tone_transfer("da", 5.)["db"]) == pytest.approx(.38)


@pytest.mark.unit
@pytest.mark.parametrize("labels", [("dc", "da", "db"), ("dc", "da")])
def test_reordered_crosstalk_axes_can_cover_all_lines_or_a_subset(labels):
    lines = [ChargeDrive(DuffingTransmon(freq=5., anharmonicity=-.3, label=name), label="d" + name)
             for name in "abc"]
    equipment = ControlEquipment(lines)
    beta = np.eye(len(labels))
    beta[1, 0] = .11
    equipment.set_crosstalk_matrix(beta, labels=labels)
    m = equipment.crosstalk_matrix()
    assert m.labels == ("da", "db", "dc")
    np.testing.assert_array_equal(m.beta, [[1., 0., .11], [0., 1., 0.], [0., 0., 1.]])
    assert complex(equipment.tone_transfer("dc", 5.)["da"]) == pytest.approx(.11)


@pytest.mark.parametrize("dense", [False, True])
def test_intermediate_signals_survive_connect_clone_and_save_but_require_the_chain(dense):
    a, b = [quchip.Qubit(freq=f, label=name) for f, name in ((5., "a"), (5.2, "b"))]
    labels = ("da", "db", "aux")

    def edge(source, victim, beta):
        if not dense:
            return Crosstalk(source, victim, beta)
        gains = np.eye(3)
        gains[labels.index(victim), labels.index(source)] = beta
        return quchip.CrosstalkMatrix(labels, gains, np.zeros((3, 3)), np.zeros((3, 3)))

    lines = [ChargeDrive(a, label="da"), ChargeDrive(b, label="db")]
    first, last = edge("da", "aux", .4), edge("aux", "db", .2)
    equipment = ControlEquipment(lines, signal_chain=[first, Gain("aux", 2.), last])
    chip = Chip([a, b], control_equipment=equipment)
    with warnings.catch_warnings():
        warnings.simplefilter("error", quchip.AccuracyWarning)
        for model in (chip, chip.clone(), Chip.from_dict(chip.to_dict())):
            controls = model.control_equipment
            with pytest.raises(ValueError, match="da -> aux.*wired axes"):
                controls.crosstalk_matrix()
            assert complex(controls.tone_transfer("da", 5.)["db"]) == pytest.approx(.16)
    with pytest.warns(quchip.AccuracyWarning, match="aux.*complete path"):
        chip.connect(ControlEquipment(lines, signal_chain=[last, first]))


def test_an_unwired_victim_cannot_move_the_remaining_path_across_a_gain():
    lines = [ChargeDrive(label, label="d" + label) for label in "ab"]
    equipment = ControlEquipment(lines, signal_chain=[Crosstalk("da", "aux", .4),
                                                      Gain("db", 2.), Crosstalk("da", "db", .2)])
    with pytest.raises(ValueError, match="da -> aux.*wired axes"):
        equipment.crosstalk_matrix()
    assert complex(equipment.tone_transfer("da", 5.)["db"]) == pytest.approx(.2)


def test_crosstalk_interference_at_cancellation_and_away_from_it():
    """Independent phases admit no smooth polar chart at zero. A signed common-phase sum does."""
    import jax
    import jax.numpy as jnp

    def strength(x, rebuild, shared):
        beta, angle, reference = (x, .61, .61) if shared else (.25, x, 0.)
        equipment = _two_line_equipment([
            Crosstalk("da", "db", beta, angle), Crosstalk("da", "db", -.25, reference),
        ])
        if rebuild:
            m = equipment.crosstalk_matrix()
            equipment.set_crosstalk_matrix(m.beta, m.theta, m.delay)
        z = equipment.tone_transfer("da", 4.9)["db"]
        return jnp.abs(1j + z) ** 2

    for rebuild in (False, True):
        phase = jax.jit(lambda x: strength(x, rebuild, False))
        assert float(phase(0.)) == 1.
        h = 1e-5
        assert float((phase(h) - phase(-h)) / (2 * h)) == pytest.approx(.5, abs=1e-10)
        if not rebuild:
            # Keep both paths for AD at the zero of z = (exp(ix) - 1)/4.
            assert float(jax.grad(phase)(0.)) == pytest.approx(.5, abs=1e-14)
        x = .23
        z = .25 * (np.exp(1j * x) - 1)
        slope = 2 * np.real(np.conj(1j + z) * .25j * np.exp(1j * x))
        assert float(jax.grad(phase)(x)) == pytest.approx(slope, abs=1e-14)
        common = jax.jit(lambda amp: strength(amp, rebuild, True))
        assert float(common(.25)) == 1.
        assert float(jax.grad(common)(.25)) == pytest.approx(2 * np.sin(.61), abs=1e-14)
