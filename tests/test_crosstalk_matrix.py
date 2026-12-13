"""Dense crosstalk matrix view on ``ControlEquipment``: extract/perturb/rehydrate/simulate."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import quchip

from quchip.chip.chip import Chip
from quchip.control import ChargeDrive, ControlEquipment, Crosstalk, Gain
from quchip.devices.transmon.duffing import DuffingTransmon
from quchip.declarative.signals import Carrier, Constant, Multiply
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


def test_crosstalk_delay_transforms_the_complete_carrier_signal() -> None:
    source = quchip.control.AnalyticSignal(
        program=Multiply((Constant(0.3 + 0.2j), Carrier(TWO_PI * 4.7, sign=-1))),
        carrier=4.7,
    )
    transform = Crosstalk(source="source", victim="victim", beta=0.12, theta=0.31, delay=0.08)

    delivered = transform.apply({("source", 0): source})[("victim", 0)]
    time = 0.43

    expected = 0.12 * np.exp(1j * 0.31) * source.evaluate(time - 0.08, xp=np)
    assert delivered.evaluate(time, xp=np) == pytest.approx(expected)


def test_crosstalk_matrix_rejects_wrong_shape() -> None:
    """Construction and rebinding reject incompatible crosstalk dimensions."""
    _, equip, *_ = _build_two_drive_chip()
    with pytest.raises(ValueError):
        equip.set_crosstalk_matrix(np.zeros((3, 3)))
    equip.set_crosstalk_matrix(np.zeros((2, 2)))
    for name in ("beta", "theta", "delay"):
        with pytest.raises(ValueError, match="shape"):
            equip.signal_chain[0].with_parameter_value(name, np.zeros((1, 1)))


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
