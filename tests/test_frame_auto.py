"""frame="auto" plans one rotating frame per tone cluster and reports what stays oscillating."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from quchip import Chip, PortNetwork, QuantumSequence, Resonator
from quchip.chip.couplings import Capacitive
from quchip.control.drive import ChargeDrive
from quchip.control.drives_two_photon import TwoPhotonDrive
from quchip.control.envelopes import Gaussian, Square
from quchip.control.equipment import ControlEquipment
from quchip.control.field import CoherentInput
from quchip.devices.kerr_cavity import KerrCavity
from quchip.devices.transmon.duffing import DuffingTransmon
from quchip.approximations import Exact, RWA
from quchip.dynamics.input_output import resolve_stationary_engine


def _pair(frame: Any = "auto", backend: str | None = None) -> tuple[Chip, ChargeDrive, ChargeDrive]:
    first = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q1")
    first.reference_freq = 5.0
    second = DuffingTransmon(freq=5.4, anharmonicity=-0.25, levels=3, label="q2")
    second.reference_freq = 5.4
    drive_1, drive_2 = ChargeDrive(target=first), ChargeDrive(target=second)
    chip = Chip([first, second], couplings=[Capacitive(first, second, g=0.01)], frame=frame, backend=backend)
    chip.connect(ControlEquipment(lines=[drive_1, drive_2]))
    return chip, drive_1, drive_2


@pytest.mark.parametrize("approximation", [RWA(), Exact()])
def test_auto_frame_makes_two_photon_drive_static_at_half_its_frequency(approximation: Any) -> None:
    """A two-photon tone at f pins its cavity to f/2 so a^2 + a^dag^2 stops oscillating."""
    cavity = KerrCavity(freq=5.0, kerr=0.02, levels=8, label="cav")
    cavity.reference_freq = 5.0
    pump = TwoPhotonDrive(target=cavity)
    chip = Chip([cavity], frame="auto", approximation=approximation)
    chip.connect(ControlEquipment(lines=[pump]))
    sequence = QuantumSequence(chip)
    sequence.schedule(pump, envelope=Square(duration=30.0, amplitude=0.05), freq=10.2)

    engine = sequence.resolve()
    assert engine.resolved_frame.plan is not None
    assert engine.resolved_frame.plan.frequencies == {"cav": 5.1}
    assert {term.origin for term in engine.dynamic_terms} == {"drive"}


def test_strict_planning_keeps_the_stationary_route_errors() -> None:
    """Port tones that disagree across an exchange cluster still fail with the stationary message."""
    first = Resonator(freq=5.0, levels=3, label="a")
    first.reference_freq = 5.0
    second = Resonator(freq=5.4, levels=3, label="b")
    second.reference_freq = 5.4
    network = PortNetwork(label="line")
    network.port("pa", target=first, rate=0.02)
    network.port("pb", target=second, rate=0.02)
    chip = Chip([first, second], couplings=[Capacitive(first, second, g=0.01)], port_network=network)

    engine = resolve_stationary_engine(chip, (("pa", 5.2), ("pb", 5.2)))
    assert engine.resolved_frame.frequencies == {"a": 5.2, "b": 5.2}
    with pytest.raises(ValueError, match="Exchange-connected devices"):
        resolve_stationary_engine(chip, (("pa", 5.0), ("pb", 5.4)))
    with pytest.raises(ValueError, match="Ports address"):
        resolve_stationary_engine(chip, (("pa", 5.0), ("pa", 5.4)))


def test_describe_reports_the_planned_frame() -> None:
    """describe() shows the chosen frame per device and any residual oscillation."""
    chip, drive_1, drive_2 = _pair()
    description = chip.describe()
    assert "Frame    : auto" in description
    assert "q1       : 5 GHz" in description.split("Approx.")[0]
    sequence = QuantumSequence(chip)
    sequence.schedule(drive_1, envelope=Square(duration=40.0, amplitude=0.05), freq=5.0)
    sequence.schedule(drive_2, envelope=Square(duration=40.0, amplitude=0.005), freq=5.4)
    frame_block = sequence.describe().split("\nFrame\n")[1]
    assert "q1       : 5 GHz" in frame_block and "q2       : 5 GHz" in frame_block
    assert "tone     : charge_0 → q1 on q1 at 5 GHz" in frame_block
    assert "residual" in frame_block and "q2" in frame_block and "-0.4 GHz" in frame_block


def _exact_pi_pulse(frame: Any = "auto") -> QuantumSequence:
    """Build the coupled-transmon pulse whose old automatic frame changed with the solve window."""
    first = DuffingTransmon(freq=4.912, anharmonicity=-0.214, levels=3, label="q1")
    second = DuffingTransmon(freq=5.268, anharmonicity=-0.206, levels=3, label="q2")
    chip = Chip([first, second], [Capacitive(first, second, g=0.004, label="c12")],
                frame=frame, approximation=Exact())
    line = ChargeDrive(target=first, label="d1")
    chip.connect(ControlEquipment(lines=[line]))
    sequence = QuantumSequence(chip)
    sequence.schedule(line, envelope=Gaussian(duration=24.0, sigmas=2, amplitude=0.0348), freq=4.9119)
    return sequence


def test_exact_auto_hamiltonian_is_the_rotated_complete_lab_hamiltonian() -> None:
    """Automatic planning retains every Exact term with the unitary's phases and frame subtraction."""
    sequence = _exact_pi_pulse()
    automatic = sequence.resolve()
    lab = sequence.resolve(frame="lab")
    offsets = 4.9119 * np.add.outer(np.arange(3), np.arange(3)).ravel()
    for time in (0.0, 7.3, 32.0):
        unitary = np.exp(-2j * np.pi * time * offsets)
        matrix = np.asarray(lab.hamiltonian().matrix(t=time))
        expected = unitary.conj()[:, None] * matrix * unitary[None, :] - np.diag(offsets)
        # Both paths are finite matrix algebra in GHz; only roundoff differs.
        np.testing.assert_allclose(automatic.hamiltonian().matrix(t=time), expected, rtol=0, atol=1e-12)


@pytest.mark.validation
def test_exact_auto_population_matches_a_converged_lab_reference() -> None:
    """The automatic frame resolves a driven Exact solve at least as well as the explicit rotating frame."""
    times = np.linspace(0.0, 50.0, 31)

    def population(frame: str, options: dict[str, float] | None = None) -> float:
        result = _exact_pi_pulse(frame).simulate(times, states="final", options=options)
        return float(abs(np.asarray(result.final_state.full())[3, 0]) ** 2)

    reference = population("lab", {"atol": 1e-13, "rtol": 1e-11})
    refined = population("lab", {"atol": 1e-14, "rtol": 1e-12})
    reference_error = abs(reference - refined)
    # Tightening both lab-frame tolerances resolves a 1e-9 population budget,
    # below 1% of the explicit rotating frame's ~2e-7 default integration error.
    assert reference_error < 1e-9
    auto_error = abs(population("auto") - refined)
    rotating_error = abs(population("rotating") - refined)
    assert auto_error <= rotating_error + 2 * reference_error


def test_batches_replan_when_a_pulse_frequency_axis_moves_the_frame() -> None:
    """A pulse-frequency axis gets one frame per point, matching the explicit-frame result at each."""
    chip, d1, _ = _pair()
    sequence = QuantumSequence(chip)
    pulse = sequence.schedule(d1, envelope=Square(duration=40.0, amplitude=0.01), freq=5.0)
    axis = pulse.vary("freq", [5.0, 5.2], name="freq")
    times = np.linspace(0.0, 40.0, 41)
    batch = sequence.build_batch(axis, tlist=times)
    frames = [problem.resolved_frame.plan.frequencies for problem in batch.problems]
    assert frames == [{"q1": 5.0, "q2": 5.0}, {"q1": 5.2, "q2": 5.2}]
    swept = sequence.simulate_batch(axis, tlist=times, progress=False)
    for index, freq in enumerate((5.0, 5.2)):
        explicit_chip, e1, _ = _pair({"q1": freq, "q2": freq})
        explicit = QuantumSequence(explicit_chip)
        explicit.schedule(e1, envelope=Square(duration=40.0, amplitude=0.01), freq=freq)
        np.testing.assert_allclose(
            np.asarray(swept[index].population("q1", 1)),
            np.asarray(explicit.simulate(times).population("q1", 1)),
            atol=1e-8,
        )


def test_coherent_tones_weigh_their_scheduled_windows() -> None:
    """Two coherent tones on one port: the longer pulse wins, whichever is scheduled first."""

    def frame_of(first_duration: float, second_duration: float) -> Any:
        resonator = Resonator(freq=7.0, levels=3, label="r")
        resonator.reference_freq = 7.0
        network = PortNetwork(label="line")
        port = network.port("readout", target=resonator, rate=0.05)
        network.expose("line", at=port)
        chip = Chip([resonator], port_network=network, frame="auto")
        sequence = QuantumSequence(chip)
        sequence.schedule(CoherentInput("line"), envelope=Square(duration=first_duration, amplitude=0.02), freq=7.0)
        sequence.schedule(CoherentInput("line"), envelope=Square(duration=second_duration, amplitude=0.02), freq=7.2)
        plan = sequence.build_problem(np.linspace(0.0, 100.0, 11)).resolved_frame.plan
        assert plan is not None
        return plan.frequencies["r"]

    assert frame_of(40.0, 10.0) == 7.0
    assert frame_of(10.0, 40.0) == 7.2


def test_planning_treats_nearly_equal_tones_as_distinct() -> None:
    """Frequencies compare exactly, as on the stationary route: a 1e-12 GHz offset is a residual."""
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    qubit.reference_freq = 5.0
    drive = ChargeDrive(target=qubit)
    chip = Chip([qubit], frame="auto")
    chip.connect(ControlEquipment(lines=[drive]))
    sequence = QuantumSequence(chip)
    sequence.schedule(drive, envelope=Square(duration=40.0, amplitude=0.02), freq=5.0)
    sequence.schedule(drive, envelope=Square(duration=40.0, amplitude=0.01), freq=5.0 + 1e-12)
    plan = sequence.resolve().resolved_frame.plan
    assert plan is not None
    assert plan.frequencies["q"] == 5.0
    assert len(plan.residuals) == 1 and plan.residuals[0].frequency == pytest.approx(-1e-12, abs=1e-15)


def test_weights_integrate_each_pulse_over_its_own_window() -> None:
    """A short pulse deep inside a long solve keeps its full energy; a solve window clips what it excludes."""
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    qubit.reference_freq = 5.0
    drive = ChargeDrive(target=qubit)
    chip = Chip([qubit], frame="auto")
    chip.connect(ControlEquipment(lines=[drive]))
    sequence = QuantumSequence(chip)
    sequence.schedule(drive, envelope=Square(duration=40.0, amplitude=0.01), freq=5.0)
    sequence.schedule(drive, envelope=Square(duration=0.5, amplitude=0.1), freq=5.2, start_time=500.0)
    plan = sequence.build_problem(np.linspace(0.0, 1000.0, 11)).resolved_frame.plan
    assert plan is not None and plan.frequencies["q"] == 5.2

    later = QuantumSequence(chip)
    later.schedule(drive, envelope=Square(duration=40.0, amplitude=0.02), freq=5.0)
    later.schedule(drive, envelope=Square(duration=40.0, amplitude=0.02), freq=5.2)
    whole = later.build_problem(np.linspace(0.0, 80.0, 9)).resolved_frame.plan
    tail = later.build_problem(np.linspace(30.0, 80.0, 6)).resolved_frame.plan
    assert whole is not None and whole.frequencies["q"] == 5.0
    assert tail is not None and tail.frequencies["q"] == 5.2
