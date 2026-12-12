"""Pickle round trips of chips, sequences, and their results."""

from __future__ import annotations

import copy
import pickle
import warnings
from contextlib import suppress
from types import MappingProxyType

import numpy as np
import pytest

from quchip import (
    RWA,
    VNA,
    Capacitive,
    ChargeDrive,
    Chip,
    ControlEquipment,
    DuffingTransmon,
    EliminationResult,
    ExcitationCutoff,
    Gaussian,
    IQReceiver,
    Knob,
    NativeGate,
    PortNetwork,
    PulseGateSet,
    QuantumSequence,
    Resonator,
    Square,
    Sweep,
    SpectrumSweep,
    analyze_cr_susceptibility,
    effective_hamiltonian,
    eliminate,
    eliminate_spectators,
    fit_a_dress,
    solve_many,
)
from quchip.algebra import ArrayOperator
from quchip.utils.values import DeferredValue


def _round_trip(value):
    return pickle.loads(pickle.dumps(value))


@pytest.fixture
def chip() -> Chip:
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q", T1=50_000.0)
    r = Resonator(freq=7.0, levels=4, label="r")
    line = PortNetwork(label="line")
    line.expose("feed", at=line.port("feed", target=r, rate=2 * np.pi * 0.002))
    chip = Chip([q, r], [Capacitive(q, r, g=0.07, label="qr")], port_network=line, frame="rotating")
    xy = ChargeDrive(q, label="xy")
    chip.wire(xy)
    return chip


@pytest.fixture
def sequence(chip) -> QuantumSequence:
    seq = QuantumSequence(chip)
    seq.schedule("xy", envelope=Gaussian(duration=20.0, sigmas=4.0, amplitude=0.05), freq=chip.freq("q"))
    return seq


def test_chip_pickles_after_dressed_queries(chip) -> None:
    """A chip with filled caches pickles and gives the same dressed values after loading."""
    expected = (chip.freq("q"), chip.dispersive_shift("q", "r"))
    loaded = _round_trip(chip)
    assert [d.label for d in loaded.devices] == ["q", "r"]
    assert loaded.port_network.label == "line"
    np.testing.assert_allclose(loaded.freq("q"), expected[0], rtol=1e-12)
    np.testing.assert_allclose(loaded.dispersive_shift("q", "r"), expected[1], rtol=1e-10)


def test_sequence_pickles_and_simulates_the_same(sequence) -> None:
    """A loaded sequence keeps its schedule and simulates the same populations."""
    expected = sequence.simulate(duration=30.0).population("q", 1)
    loaded = _round_trip(sequence)
    np.testing.assert_allclose(loaded.simulate(duration=30.0).population("q", 1), expected, atol=1e-10)


@pytest.mark.parametrize("backend", [
    "qutip", pytest.param("dynamiqs", marks=[pytest.mark.optional_backend, pytest.mark.validation]),
])
def test_simulation_result_pickles(sequence, backend) -> None:
    """A simulation result loads with the same populations and final state on each backend."""
    if backend == "dynamiqs":
        pytest.importorskip("dynamiqs")
    result = sequence.simulate(duration=30.0, backend=backend)
    loaded = _round_trip(result)
    np.testing.assert_allclose(loaded.population("q", 1), result.population("q", 1), atol=1e-12)
    np.testing.assert_allclose(loaded._backend.to_array(loaded.final_state),
                               result._backend.to_array(result.final_state), atol=1e-12)


def test_sparameter_result_pickles(chip) -> None:
    """S-parameter arrays and deferred diagnostics keep their values after loading."""
    result = VNA(chip).sweep(np.linspace(6.99, 7.01, 11))
    loaded = _round_trip(result)
    np.testing.assert_allclose(loaded.matrix, result.matrix, atol=1e-14)
    np.testing.assert_allclose(loaded.conjugate_matrix, result.conjugate_matrix, atol=1e-14)
    assert loaded.ports == result.ports
    for before, after in zip(result.diagnostics, loaded.diagnostics, strict=True):
        assert set(after) == set(before)
        np.testing.assert_allclose(after["condition_number"], before["condition_number"], rtol=1e-12)
        np.testing.assert_allclose(after["residual"], before["residual"], atol=1e-14)


def test_resonance_result_pickles(chip) -> None:
    """A loaded resonance result keeps its poles, residues, and pole-sum scattering."""
    result = VNA(chip).resonances()
    loaded = _round_trip(result)
    for name in ("frequencies", "linewidths", "poles", "residues", "composition"):
        np.testing.assert_allclose(getattr(loaded, name), getattr(result, name), atol=1e-12)
    assert loaded.mode_labels == result.mode_labels and loaded.ports == result.ports
    frequencies = np.linspace(6.99, 7.01, 5)
    np.testing.assert_allclose(loaded.scattering(frequencies), result.scattering(frequencies), atol=1e-12)


def test_steady_state_result_pickles() -> None:
    """A loaded steady state keeps its state, expectations, statistics, and route."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q", T1=50_000.0)
    r = Resonator(freq=7.0, levels=4, label="r", T1=1e4)
    chip = Chip([q, r], [Capacitive(q, r, g=0.07, label="qr")])
    result = chip.steadystate(e_ops={r: ["a", "n"]})
    loaded = _round_trip(result)
    np.testing.assert_allclose(loaded._backend.to_array(loaded.state), result._backend.to_array(result.state),
                               atol=1e-14)
    for index in (0, 1):
        np.testing.assert_allclose(loaded.expect(r, index), result.expect(r, index), atol=1e-14)
    assert dict(loaded.stats) == dict(result.stats)
    assert loaded.diagnostics["route"].peak_bytes == result.diagnostics["route"].peak_bytes
    np.testing.assert_allclose(loaded.condition_number, result.condition_number, rtol=1e-12)


@pytest.mark.parametrize("options", [None, {}])
def test_finite_power_result_pickles(chip, options) -> None:
    """A finite-power result loads with the same output means and the memory estimate of its route."""
    result = VNA(chip).finite_power(np.array([6.995, 7.0]), np.array([0.01]), options=options)
    loaded = _round_trip(result)
    np.testing.assert_allclose(loaded.values, result.values, atol=1e-14)
    for before, after in zip(result.diagnostics, loaded.diagnostics, strict=True):
        assert after["route"].name == before["route"].name
        assert after["route"].peak_bytes == before["route"].peak_bytes


@pytest.mark.unit
def test_frozen_mappings_and_deferred_values_pickle_by_value() -> None:
    """A read-only mapping view loads as a view, and a deferred value loads its value without its closure."""
    view = _round_trip(MappingProxyType({"a": 1, "b": (2, 3)}))
    assert isinstance(view, MappingProxyType) and view == {"a": 1, "b": (2, 3)}
    calls = []
    deferred = DeferredValue(lambda: calls.append(1) or 4.5)
    loaded = _round_trip(deferred)
    assert loaded() == 4.5 and calls == [1]


def _bus_pair() -> Chip:
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="a")
    b = DuffingTransmon(freq=5.3, anharmonicity=-0.25, levels=3, label="b")
    bus = Resonator(freq=7.0, levels=3, label="bus")
    return Chip([a, bus, b], [Capacitive(a, bus, g=0.06), Capacitive(bus, b, g=0.06)])


@pytest.mark.unit
def test_dressed_result_pickles_and_builds_its_kets_after_loading() -> None:
    """A dressed result loads with the same values and kets, and saves the same form after its kets were built."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    result = Chip([q, r], [Capacitive(q, r, g=0.07)]).dress()
    assert result._eigensystem._states_cache is None
    saved = pickle.dumps(result)
    for loaded in (pickle.loads(saved), copy.deepcopy(result)):
        assert loaded._eigensystem._states_cache is None
        np.testing.assert_array_equal(loaded.eigenvalues, result.eigenvalues)
        np.testing.assert_array_equal(loaded.eigenvector_matrix, result.eigenvector_matrix)
        assert loaded.state_map == result.state_map and loaded.bare_labels == result.bare_labels
        assert loaded.assignment_overlaps == result.assignment_overlaps
        index = result.state_map[(1, 0)]
        assert isinstance(loaded.eigenstates[index], ArrayOperator)
        np.testing.assert_array_equal(np.asarray(loaded.eigenstates[index]), np.asarray(result.eigenstates[index]))
    assert pickle.dumps(result) == saved
    assert _round_trip(result)._eigensystem._states_cache is None


@pytest.mark.unit
def test_elimination_result_pickles_with_its_pathways() -> None:
    """An elimination result loads with the same reduced chip, parameters, exchange and pathways."""
    result = eliminate(_bus_pair(), "bus")
    for loaded in (_round_trip(result), copy.deepcopy(result)):
        assert loaded.chip.to_dict() == result.chip.to_dict()
        assert dict(loaded.effective_params.items()) == dict(result.effective_params.items())
        for key in ("j_eff", "dJ_domega_c"):
            np.testing.assert_array_equal(loaded.effective_params["exchange"][key],
                                          result.effective_params["exchange"][key])
        assert loaded.pathways({"a": 1}, {"b": 1}) == result.pathways({"a": 1}, {"b": 1})
        assert loaded.pathways({"a": 1, "b": 1}) == result.pathways({"a": 1, "b": 1})


def _driven_chip() -> Chip:
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q", T1=50_000.0)
    r = Resonator(freq=7.0, levels=4, label="r")
    line = PortNetwork(label="line")
    line.expose("feed", at=line.port("feed", target=r, rate=2 * np.pi * 0.002))
    chip = Chip([q, r], [Capacitive(q, r, g=0.07, label="qr")], port_network=line, frame="rotating")
    chip.wire(ChargeDrive(q, label="xy"))
    return chip


def _driven_qubit() -> Chip:
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=2, label="q")
    chip = Chip([q], frame="rotating")
    chip.wire(ChargeDrive(q, label="xy"))
    return chip


def _pulse(chip: Chip) -> QuantumSequence:
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=Gaussian(duration=20.0, sigmas=4.0, amplitude=0.05), freq=chip.freq("q"))
    return sequence


def _direct_pair() -> Chip:
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="a")
    b = DuffingTransmon(freq=5.3, anharmonicity=-0.25, levels=3, label="b")
    return Chip([a, b], [Capacitive(a, b, g=0.01, label="ab")])


def _lossy_resonator() -> Chip:
    return Chip([Resonator(freq=6.0, levels=4, label="r", T1=20.0)], frame="rotating")


def _amplified_line() -> tuple[Chip, object, object]:
    r = Resonator(freq=6.0, levels=4, label="r")
    net = PortNetwork(label="line")
    port = net.port("coupler", target=r, rate=0.04)
    circulator = net.circulator("circ")
    amplifier = net.amplifier("hemt", gain=100.0, added_noise=1.0)
    net.link(port, circulator.port(2))
    net.link(circulator.port(3), amplifier)
    drive = net.expose("drive", at=circulator.port(1))
    readout = net.expose("readout", at=amplifier.port(2))
    return Chip([r], port_network=net), drive, readout


def _line_statistics():
    chip, drive, readout = _amplified_line()
    measurement = VNA(chip).measure([5.99, 6.0, 6.01], 0.02, input=drive, outputs=[readout])
    return measurement.statistics(receiver=IQReceiver(integration_time=200_000))


def _cross_resonance():
    control = DuffingTransmon(freq=5.2, anharmonicity=-0.3, levels=3, label="control")
    target = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3, label="target")
    drive = ChargeDrive(control, label="control_xy")
    chip = Chip([control, target], [Capacitive(control, target, g=0.004)],
                control_equipment=ControlEquipment([drive]), approximation=RWA())
    return analyze_cr_susceptibility(chip, control, target, drive=drive)


def _gateset(calibrate: bool):
    chip = _driven_chip()
    sequence = QuantumSequence(chip)
    pulse = sequence.schedule("xy", envelope=Square(duration=2.0, amplitude=0.05), freq=chip.freq("q"))
    gateset = PulseGateSet(chip, ["q"])
    gateset.add(NativeGate("SX", ("q",), sequence, knobs={"amplitude": Knob(pulse, "amplitude")}, ideal="SX",
                           free_z=("q",)))
    return gateset.calibrate(max_nfev=0) if calibrate else gateset


RESULTS = {
    "resolve": lambda: _driven_chip().resolve(),
    "dress": lambda: _driven_chip().dress(),
    "compact dress": lambda: _direct_pair().with_space(ExcitationCutoff(1)).resolve(frame="lab").dress(),
    "eliminate sw": lambda: eliminate(_bus_pair(), "bus"),
    "eliminate sw local": lambda: eliminate(_bus_pair(), "bus", local=True),
    "eliminate exact": lambda: eliminate(_bus_pair(), "bus", method="exact"),
    "eliminate coupling sw": lambda: eliminate(_direct_pair(), "ab"),
    "eliminate coupling exact": lambda: eliminate(_direct_pair(), "ab", method="exact"),
    "eliminate_spectators": lambda: eliminate_spectators(_bus_pair(), ["a", "b"]),
    "active_patch": lambda: _pulse(_driven_chip()).active_patch(hops=0),
    "effective_hamiltonian": lambda: effective_hamiltonian(_direct_pair(), ["a", "b"]),
    "partition": lambda: _driven_chip().partition(),
    "cross resonance": _cross_resonance,
    "spectrum sweep": lambda: SpectrumSweep(_driven_chip(), [Sweep([6.8, 7.0], name="r.freq")],
                                            evals_count=2).run(progress=False),
    "fit_a_dress": lambda: fit_a_dress(_driven_chip(), constraints={"qr": {"cross_kerr": None,
                                                                           "coupling_strength": 0.05}},
                                       vary={"qr": ("g",)}),
    "simulate": lambda: _pulse(_driven_chip()).simulate(duration=30.0),
    "solve_many": lambda: solve_many([_pulse(_driven_chip()).build_problem([0.0, 10.0, 20.0])] * 2, progress=False),
    "trajectories": lambda: _pulse(_driven_chip()).simulate(tlist=[0.0, 10.0, 20.0], solver="mcsolve",
                                                           run_args={"ntraj": 2, "seeds": 1}),
    "propagator": lambda: _pulse(_driven_qubit()).propagator(),
    "subspace propagator": lambda: _pulse(_driven_chip()).subspace_propagator("q", duration=20.0),
    "state measurement": lambda: _pulse(_driven_chip()).simulate(duration=30.0).measure("q"),
    "state samples": lambda: _pulse(_driven_chip()).simulate(duration=30.0).measure("q").sample(10, seed=1),
    "steadystate": lambda: _lossy_resonator().steadystate(),
    "steadystate_batch": lambda: _lossy_resonator().steadystate_batch(
        Sweep([0.0, 0.1], name="r.thermal_occupation"), progress=False),
    "vna sweep": lambda: VNA(_driven_chip()).sweep(np.linspace(6.99, 7.01, 5)),
    "vna resonances": lambda: VNA(_driven_chip()).resonances(),
    "vna finite power": lambda: VNA(_driven_chip()).finite_power(np.array([7.0]), np.array([0.01])),
    "vna output spectrum": lambda: VNA(_amplified_line()[0]).output_spectrum(_amplified_line()[2], frequencies=[0.0]),
    "vna measurement statistics": _line_statistics,
    "vna measurement samples": lambda: _line_statistics().sample(10, seed=1),
    "gate set": lambda: _gateset(calibrate=False),
    "gate calibrations": lambda: _gateset(calibrate=True),
}


def _read_lazy_members(value) -> None:
    """Read each public attribute and the members that a result builds on first use."""
    for name in dir(value):
        if not name.startswith("_"):
            with suppress(Exception):
                getattr(value, name)
    if isinstance(value, EliminationResult):
        dict(value.effective_params.items())
        if value.mapping is not None:
            value.mapping.embedding
        with suppress(ValueError):
            value.pathways({"a": 1}, {"b": 1})
    for diagnostics in getattr(value, "diagnostics", ()):
        if not isinstance(diagnostics, str):
            with suppress(Exception):
                dict(diagnostics)


@pytest.mark.parametrize("read_first", [False, True], ids=["fresh", "read"])
@pytest.mark.parametrize("name", list(RESULTS))
def test_public_results_pickle_and_deepcopy(name, read_first) -> None:
    """Each result of a public call pickles and deep-copies, fresh and after its lazy members were read."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = RESULTS[name]()
        if read_first:
            _read_lazy_members(result)
    assert type(_round_trip(result)) is type(result)
    assert type(copy.deepcopy(result)) is type(result)
