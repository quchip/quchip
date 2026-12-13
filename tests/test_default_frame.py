"""A chip without a frame: lab-frame statics, rotating-frame solves, and the warnings that name the choice."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

from quchip import (Capacitive, ChargeDrive, Chip, DuffingTransmon, Gaussian, PortNetwork, QuantumSequence,
                    Resonator, Square, eliminate)
from tests.extension_guide import CollectiveDecayCoupling
from quchip.engine.frames import IncompatibleFrameError
from quchip.dynamics.problem import DEFAULT_FRAME_WARNINGS

TIMES = np.linspace(0.0, 40.0, 5)
ROTATING_DEFAULT_WARNING = DEFAULT_FRAME_WARNINGS["rotating"]
AUTO_FALLBACK = re.escape(DEFAULT_FRAME_WARNINGS["auto"])
LAB_FALLBACK = re.escape(DEFAULT_FRAME_WARNINGS["lab"])
UNRELIABLE = re.escape(
    "The chip sets no frame, and the rotating frame of a solve needs the dressed 0 -> 1 frequency of each device, but "
    "the dressed label assignment is unreliable for 'a' and 'b' ('a': overlap="
)


def _pair(frame=None, bath=False, coupled=True):
    """Return a driven transmon and resonator, optionally with a collective decay channel that cannot rotate."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q", T1=2e4)
    r = Resonator(freq=7.0, levels=3, label="r")
    couplings = [Capacitive(q, r, g=0.05, label="qr")] if coupled else []
    if bath:
        couplings.append(CollectiveDecayCoupling(q, r, exchange_strength=0.0, decay_rate=1e-3, label="loss"))
    chip = Chip([q, r], couplings, frame=frame)
    chip.wire(ChargeDrive(q, label="xy"))
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=Gaussian(duration=20.0, amplitude=0.02), freq=float(chip.freq(q)))
    return chip, sequence


def _reduced_bus_pair(frame=None):
    """Return two lossy transmons after the elimination of their bus, which carries each jump onto both."""
    q1 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, T1=6e4, label="q1")
    q2 = DuffingTransmon(freq=5.4, anharmonicity=-0.25, levels=3, T1=6e4, label="q2")
    bus = Resonator(freq=6.4, levels=3, label="b")
    couplings = [Capacitive(q1, bus, g=0.07, label="q1_b"), Capacitive(q2, bus, g=0.07, label="q2_b")]
    reduced = eliminate(Chip([q1, q2, bus], couplings, frame=frame), "b").chip
    return reduced, QuantumSequence(reduced)


def _hanger(frame=None):
    """Return two readout resonators side-coupled to one hanger feedline, driven through its input."""
    resonators = [Resonator(freq=freq, levels=3, label=f"r{index}") for index, freq in enumerate((7.0, 7.2), 1)]
    line = PortNetwork(label="feedline")
    rate = 2 * np.pi * 1e-3
    right = [line.port(f"{mode.label}_right", target=mode, rate=rate / 2) for mode in resonators]
    left = [line.port(f"{mode.label}_left", target=mode, rate=rate / 2) for mode in resonators]
    line.cascade(*right)
    line.cascade(*reversed(left))
    feed = line.expose("in", input=right[0], output=left[0])
    line.expose("out", input=left[-1], output=right[-1])
    chip = Chip(resonators, port_network=line, frame=frame)
    sequence = QuantumSequence(chip)
    sequence.schedule(feed.input, envelope=Square(duration=30.0, amplitude=0.01), freq=7.0)
    return chip, sequence


def _resonant_pair(reference_freq=None):
    """Return two identical coupled transmons, whose dressed 0 -> 1 states split evenly over both."""
    devices = [DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label=label) for label in ("a", "b")]
    for device in devices:
        device.reference_freq = reference_freq
    return Chip(devices, [Capacitive(*devices, g=0.01, label="ab")])


@pytest.mark.unit
def test_a_solve_without_a_frame_uses_the_rotating_frame_and_warns_once_per_line() -> None:
    """The warning names the rotating frame at the user's line, and an explicit frame stays silent."""
    chip, sequence = _pair()
    with warnings.catch_warnings(record=True, action="default") as caught:
        for _ in range(2):
            problem = sequence.build_problem(TIMES)
    assert problem.resolved_frame.mode == "rotating"
    assert problem.resolved_frame.frequencies == pytest.approx({"q": chip.freq("q"), "r": chip.freq("r")})
    assert [str(warning.message) for warning in caught] == [ROTATING_DEFAULT_WARNING]
    assert caught[0].filename == __file__
    assert chip.frame is None
    with warnings.catch_warnings(action="error"):
        for frame in ("rotating", "lab"):
            assert sequence.build_problem(TIMES, frame=frame).resolved_frame.mode == frame
        chip.set_frame("lab")
        assert sequence.build_problem(TIMES).resolved_frame.mode == "lab"


@pytest.mark.unit
def test_a_solve_without_a_frame_uses_the_lab_frame_when_no_planned_frame_fits() -> None:
    """A collective bath on uncoupled detuned devices fits neither the rotating nor the planned frame."""
    chip, sequence = _pair(bath=True, coupled=False)
    with pytest.warns(UserWarning, match=LAB_FALLBACK) as record:
        problem = sequence.build_problem(TIMES)
    assert problem.resolved_frame.mode == "lab"
    assert len(record) == 1
    assert chip.frame_info() == {"q": 0.0, "r": 0.0}
    with pytest.raises(IncompatibleFrameError, match="has operator bands with different phases"):
        sequence.build_problem(TIMES, frame="auto")


@pytest.mark.unit
def test_a_solve_without_a_frame_raises_when_a_reference_has_no_reliable_assignment() -> None:
    """A resonant pair has no dressed 0 -> 1 reference per device, unless each device sets reference_freq."""
    chip = _resonant_pair()
    for call in (QuantumSequence(chip).build_problem, lambda _: chip.frame_info()):
        with warnings.catch_warnings(action="error"):
            with pytest.raises(ValueError, match=UNRELIABLE) as error:
                call(TIMES)
        assert not isinstance(error.value, IncompatibleFrameError)
        assert "margin=0). Choose a frame with Chip(frame='lab') or chip.set_frame('lab')." in str(error.value)
        assert "frame='auto' may also work: it gives exchange-coupled devices one frequency." in str(error.value)
    with pytest.warns(UserWarning, match="so this solve uses the rotating frame"):
        problem = QuantumSequence(_resonant_pair(reference_freq=5.0)).build_problem(TIMES)
    assert problem.resolved_frame.frequencies == {"a": 5.0, "b": 5.0}


@pytest.mark.unit
def test_a_carrier_axis_in_the_planned_frame_plans_each_point() -> None:
    """Each point of a carrier sweep gets its own plan, as on a chip with frame="auto"."""
    carriers = [6.9, 7.0, 7.15]
    _, sequence = _hanger()
    with pytest.warns(UserWarning, match=AUTO_FALLBACK) as record:
        batch = sequence.build_batch(sequence.vary("pulse.0.freq", carriers), tlist=TIMES)
    assert len(record) == 1
    _, planned = _hanger("auto")
    reference = planned.build_batch(planned.vary("pulse.0.freq", carriers), tlist=TIMES)
    frames = [problem.resolved_frame.frequencies for problem in batch.problems]
    assert frames == [problem.resolved_frame.frequencies for problem in reference.problems]
    assert frames[0] == pytest.approx({"r1": 6.9, "r2": 6.9})


@pytest.mark.e2e
def test_a_point_solved_in_the_batch_frame_starts_in_the_state_of_its_own_solve() -> None:
    """A ket at a nonzero start time is a vector of the frame of the point's own solve, also in a lab-frame batch."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=2, label="q")
    r = Resonator(freq=7.0, levels=2, label="r")
    chip = Chip([q, r], [CollectiveDecayCoupling(q, r, exchange_strength=0.0, decay_rate=1e-3, label="loss")])
    sequence = QuantumSequence(chip)
    ket = np.array([1, 0, 1, 0], dtype=complex).reshape(-1, 1) / np.sqrt(2)
    times = np.array([0.05, 0.15])
    # At a zero rate the channel has no jump, so that point alone fits the rotating frame.
    with pytest.warns(UserWarning, match=LAB_FALLBACK):
        batch = sequence.simulate_batch(sequence.vary("loss.decay_rate", [0.0, 1e-3]), tlist=times, initial_state=ket)
    with pytest.warns(UserWarning, match="so this solve uses the rotating frame"):
        single = sequence.with_params({"loss.decay_rate": 0.0}).simulate(times, initial_state=ket)
    assert (batch[0].frame.mode, single.frame.mode) == ("lab", "rotating")
    for time in times:
        np.testing.assert_allclose(batch[0].state(time, dm=True, frame="lab").full(),
                                   single.state(time, dm=True, frame="lab").full(), rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    ("build", "frame"),
    [
        (_pair, "rotating"),
        (lambda frame=None: _pair(frame, bath=True), "auto"),
        (lambda frame=None: _pair(frame, bath=True, coupled=False), "lab"),
        (_reduced_bus_pair, "auto"),
        (_hanger, "auto"),
    ],
    ids=["rotating", "collective-bath", "uncoupled-bath", "reduced-bus-pair", "hanger-feedline"],
)
def test_a_solve_without_a_frame_equals_the_explicit_frame_it_chose(build, frame: str) -> None:
    """The default solve reproduces the explicit-frame solve, and lab-frame states follow from its states."""
    results = []
    for chip, sequence in (build(), build(frame=frame)):
        label = chip.devices[0].label
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The chip sets no frame")
            results.append(sequence.simulate(tlist=TIMES, initial_state=chip.state({label: 1})))
    default, explicit = results
    assert default.frame.mode == frame
    np.testing.assert_array_equal(np.asarray(default.population(label, 1)), np.asarray(explicit.population(label, 1)))
    assert float(default.population(label, 1)[-1]) > 0.5
    np.testing.assert_allclose(
        np.asarray(default.state(frame="lab").full()), np.asarray(explicit.state(frame="lab").full()), atol=1e-12
    )


def test_a_partitioned_solve_without_a_frame_warns_once_and_rotates_every_component() -> None:
    """Components of a frameless chip solve in the frame of the joint choice, with one warning."""
    devices = [
        DuffingTransmon(freq=freq, anharmonicity=-0.25, levels=3, label=f"q{index}")
        for index, freq in enumerate((5.0, 5.3))
    ]
    chip = Chip(devices)
    chip.wire(*(ChargeDrive(device, label=f"d{index}") for index, device in enumerate(devices)))
    sequence = QuantumSequence(chip)
    for index, device in enumerate(devices):
        sequence.schedule(f"d{index}", envelope=Gaussian(duration=20.0, amplitude=0.02), freq=float(chip.freq(device)))
    with pytest.warns(UserWarning, match="The chip sets no frame") as record:
        result = sequence.simulate(tlist=TIMES)
    assert len(record) == 1 and record[0].filename == __file__
    assert [component.frame.mode for component in result.components] == ["rotating", "rotating"]
    chip.set_frame("rotating")
    explicit = sequence.simulate(tlist=TIMES)
    for label in ("q0", "q1"):
        np.testing.assert_array_equal(
            np.asarray(result.population(label, 1)), np.asarray(explicit.population(label, 1))
        )
