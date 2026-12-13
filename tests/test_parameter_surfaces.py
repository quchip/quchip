from __future__ import annotations

import numpy as np
import pytest

from quchip import (
    Capacitive,
    ChargeDrive,
    Chip,
    ControlEquipment,
    DuffingTransmon,
    QuantumSequence,
    Resonator,
    Square,
)


def _chip() -> Chip:
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    return Chip([q, r], [Capacitive(q, r, g=0.02, label="qr")])


def test_rejected_device_parameter_group_preserves_values_and_cached_physics() -> None:
    """A later invalid field cannot leave earlier writes or cache invalidations behind."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, T1=100.0, T2=150.0, label="q")
    chip = Chip([q])
    before = chip.resolve()
    version = q.state_version

    with pytest.raises(ValueError, match="T2"):
        q.set_parameter_values({"freq": 6.0, "T2": 250.0})

    assert q.freq == 5.0
    assert q.T2 == 150.0
    assert q.state_version == version
    assert chip.resolve() is before


def test_binding_a_tunable_name_that_is_no_parameter_field_says_how_to_define_it() -> None:
    """Binding a tunable name that is no parameter() field raises TypeError that names the parameter() definition."""
    from quchip.devices.base import BaseDevice

    class PlainDevice(BaseDevice):
        tunable_param_names = ("freq",)

        def __init__(self) -> None:
            super().__init__(levels=3, label="q")
            self.freq = 5.0

        def unresolved_hamiltonian(self):
            return self.freq * self.number_operator()

    with pytest.raises(TypeError, match=r"'freq' is no parameter\(\) field.*`freq: Scalar = parameter\(\)`"):
        Chip([PlainDevice()]).with_params({"q.freq": 6.0})


def test_sequence_parameters_rebind_chip_and_pulse_values_directly(monkeypatch) -> None:
    chip = _chip()
    drive = ChargeDrive(chip["q"], label="xy")
    chip.wire(drive)
    sequence = QuantumSequence(chip)
    sequence.schedule(drive, envelope=Square(duration=20.0, amplitude=0.02), freq=5.0, phase=0.1)

    bindings = {"q.freq": np.array(5.1), "pulse.0.amplitude": np.array(0.04),
                "pulse.0.freq": np.array(5.2), "pulse.0.phase": np.array(0.2),
                "pulse.0.start_time": np.array(1.0)}
    rebound = sequence.with_params(bindings)
    for value in bindings.values():
        value[...] = 9.0
    assert rebound.parameters["pulse.0.freq"] == 5.2
    assert rebound.parameters["pulse.0.phase"] == 0.2
    assert rebound.parameters["pulse.0.start_time"] == 1.0

    assert sequence.parameters["q.freq"] == 5.0
    assert sequence.parameters["pulse.0.amplitude"] == 0.02
    assert rebound.parameters["q.freq"] == 5.1
    assert rebound.parameters["pulse.0.amplitude"] == 0.04
    assert rebound.settings["entries"] == ("PulseEntry",)
    assert sequence.vary("q.freq", [4.9, 5.1]).field == "q.freq"
    pulse_axis = sequence.vary("pulse.0.amplitude", [0.01, 0.02])
    assert pulse_axis.field == "pulse.0.amplitude"
    batch = sequence.build_batch(pulse_axis, tlist=np.linspace(0.0, 20.0, 21))
    assert batch.params_at(1)["pulse.0.amplitude"] == 0.02

    captured: list[float] = []
    materialize = sequence._materialize_drive_ops

    def capture(overrides=None):
        ops = materialize(overrides)
        captured.extend(float(op.phase_offset) for op in ops)
        return ops

    monkeypatch.setattr(sequence, "_materialize_drive_ops", capture)
    pulse_phase = sequence.vary("pulse.0.phase", [0.2, 0.3])
    sequence.build_batch(pulse_phase, tlist=np.linspace(0.0, 20.0, 21))
    assert 0.3 in captured
    with pytest.raises(ValueError, match="Available"):
        sequence.vary("basis", ["native", "eigen"])


def test_transform_relations_validate_after_joint_rebinding() -> None:
    """Joint transform updates validate the final candidate in either order."""
    from quchip.control import SignalTransform
    from quchip.declarative import parameter

    class BoundedGain(SignalTransform):
        lower: float = parameter()
        upper: float = parameter()

        def validate(self):
            if self.lower >= self.upper:
                raise ValueError("lower must be below upper")

        def apply(self, signals):
            return signals

    chip = Chip([Resonator(freq=5., levels=2)],
                control_equipment=ControlEquipment([], signal_chain=[BoundedGain(lower=0., upper=1.)]))
    pairs = [("control.0.lower", 2.), ("control.0.upper", 3.)]
    for updates in (pairs, pairs[::-1]):
        result = chip.with_params(dict(updates))
        assert result.parameters["control.0.lower"] == 2.
        assert chip.parameters["control.0.lower"] == 0.
    with pytest.raises(ValueError, match="lower"):
        chip.with_params({"control.0.lower": 2.})


def test_chip_binds_network_values_in_path_order_and_rejects_an_ambiguous_path() -> None:
    """with_params() rebinds a port rate and a mode response, and two components that share one path raise."""
    from quchip import PortNetwork

    readout = Resonator(freq=6.5, levels=2, label="r")
    network = PortNetwork(label="hanger")
    network.expose("right", at=network.port("r_right", target=readout, rate=0.006))
    network.expose("left", at=network.port("r_left", target=readout, rate=0.004, phase=0.3))
    data = network.to_dict()
    data["mode_responses"] = [
        {"label": "m", "ports": ["r_right", "r_left"], "freq": 6.502, "weight": 0.8, "internal_rate": 0.001}]
    chip = Chip([readout], port_network=PortNetwork.from_dict(data))

    paths = list(chip.parameters)
    assert paths[:1] == ["r.freq"] and paths[-3:] == [
        "network.response.m.freq", "network.response.m.weight", "network.response.m.internal_rate"]
    assert [path for path in paths if path.startswith("port.")][:2] == ["port.r_right.rate", "port.r_right.phase"]
    rebound = chip.with_params({"network.response.m.weight": 0.5, "port.r_left.rate": 0.002, "r.freq": 6.4})
    assert rebound.parameters["network.response.m.weight"] == 0.5
    assert rebound.parameters["port.r_left.rate"] == 0.002
    assert rebound.parameters["r.freq"] == 6.4
    assert chip.parameters["network.response.m.weight"] == 0.8 and chip.parameters["port.r_left.rate"] == 0.004

    from quchip.declarative import DeviceModel, Scalar, parameter

    class RateMode(DeviceModel):
        rate: Scalar = parameter()

        def local_hamiltonian(self, op, p):
            return p.rate * op.n

    shadow = RateMode(rate=5.0, levels=2, label="port.r_right")
    with pytest.raises(ValueError, match="'port.r_right.rate' is ambiguous"):
        Chip([readout, shadow], port_network=PortNetwork.from_dict(data)).parameters


def test_active_noise_is_rebindable_and_retained_in_engine_result() -> None:
    pytest.importorskip("dynamiqs")
    import jax
    import jax.numpy as jnp

    from quchip.backend.dynamiqs import DynamiqsBackend
    from quchip.dynamics.solve import build_problem
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=3, label="q", T1=100.0)
    chip = Chip([q], backend=DynamiqsBackend())

    assert chip.parameters["q.T1"] == 100.0
    assert chip.parameters["q.T2"] is None

    def decay_rate(T1):
        rebound = chip.with_params({"q.T1": T1})
        problem = build_problem(rebound, [], jnp.asarray([0.0, 1.0]))
        term = problem.engine_result.collapse_terms[0]
        matrix = term.operator.to_dense()
        return term.rate * jnp.real(matrix[0, 1] * jnp.conj(matrix[0, 1]))

    assert jax.jit(jax.grad(decay_rate))(100.0) == pytest.approx(-1e-4)
    term = build_problem(chip, [], jnp.asarray([0.0, 1.0])).engine_result.collapse_terms[0]
    assert term.parameter_paths == ("q.T1",)
    assert term.latex() == r"\hat L_{q,thermal_emission}\!\left(T_{1,q}\right)"

    sequence = QuantumSequence(chip)
    decay = sequence.vary("q.T1", jnp.asarray([80.0, 120.0]), name="T1")
    results = sequence.simulate_batch(
        decay,
        tlist=jnp.linspace(0.0, 2.0, 8),
        initial_state={"q": 1},
        progress=False,
        )
    excited = results.population("q", level=1, reduce="last")
    assert excited[0] < excited[1]
