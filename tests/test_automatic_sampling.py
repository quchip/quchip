"""Automatic grids resolve physical and pulse scales without changing explicit grids."""

import numpy as np
import pytest

from quchip.algebra.array import array_kernel

from quchip import Chip, QuantumSequence


@pytest.mark.validation
def test_automatic_idle_grid_resolves_fast_population_exchange():
    from quchip.declarative import DeviceModel, parameter

    class Exchange(DeviceModel):
        rate: float = parameter(default=9.7)

        def local_hamiltonian(self, op, p):
            return p.rate * (op.a + op.adag)

    q = Exchange(label="q", levels=2)
    q.reference_freq = 0.0
    chip = Chip([q], frame="lab")
    options = {"rtol": 1e-9, "atol": 1e-11}
    result = QuantumSequence(chip).simulate(options=options, duration=1.0, initial_state=array_kernel().basis(2, 0),
                                           partition=False, e_ops={"q": q.number_operator()})
    times = np.asarray(result.times)
    assert np.max(np.diff(times)) <= 1 / (32 * 2 * q.rate)
    np.testing.assert_allclose(result.expect("q"),
                               np.sin(2 * np.pi * q.rate * times) ** 2, atol=2e-5)
    query = np.linspace(0.0, 1.0, 4001)
    interpolated = np.interp(query, times, np.real(result.expect("q")))
    np.testing.assert_allclose(interpolated, np.sin(2 * np.pi * q.rate * query) ** 2, atol=0.005)


def test_carrier_hint_uses_product_and_power_frequencies():
    from quchip.engine.ir import DynamicTerm
    from quchip.algebra.canonical import CanonicalOperator
    from quchip.declarative.signals import Carrier, Multiply, ScalarModulation, SignalPower
    from quchip.engine.solver_hints import _max_abs_carrier_freq

    operator = CanonicalOperator.from_dense(np.eye(2), dims=(2,), subsystem_labels=("q",))
    for signal, expected in [(Multiply((Carrier(3.0), Carrier(5.0))), 8.0),
                             (SignalPower(Carrier(3.0), 2), 6.0)]:
        term = DynamicTerm(operator, ScalarModulation(signal))
        assert _max_abs_carrier_freq((term,)) == pytest.approx(expected)


def test_large_sparse_spectral_bound_does_not_need_dense_materialization(monkeypatch):
    from quchip.engine.ir import StaticTerm
    from quchip.algebra.canonical import CanonicalOperator
    from quchip.engine.solver_hints import static_spectral_span

    size = 4096
    operator = CanonicalOperator.from_dia(np.ones((2, size)), np.array([-1, 1]), shape=(size, size),
                                         dims=(size,), subsystem_labels=("q",))
    def reject_dense(self):
        raise AssertionError("Sampling must not materialize the global sparse Hamiltonian")
    monkeypatch.setattr(CanonicalOperator, "to_dense", reject_dense)
    assert static_spectral_span((StaticTerm(operator),)) == pytest.approx(4.0)


def test_native_cutoff_reconstruction_is_sampled_in_rotating_frame():
    from quchip.declarative import DeviceModel, parameter

    class Exchange(DeviceModel):
        rate: float = parameter(default=9.7)

        def local_hamiltonian(self, op, p):
            return p.rate * (op.a + op.adag)

    q = Exchange(label="q", levels=2)
    chip = Chip([q], frame="rotating")
    from quchip import check_truncation, with_truncation
    from quchip.dynamics.solve import solve_problem
    from quchip.dynamics.sampling import automatic_tlist

    problem = with_truncation(QuantumSequence(chip).build_problem(
        [0.0, 1.0], initial_state=array_kernel().basis(2, 0), states="none"))
    from dataclasses import replace
    result = solve_problem(replace(problem, tlist=automatic_tlist([problem])))
    assert check_truncation(result, threshold=2.0)["q"] > 0.997
    np.testing.assert_allclose(result._boundary_traces[0],
                               np.sin(2 * np.pi * q.rate * result.times) ** 2, atol=1e-6)


def test_narrow_output_pulse_survives_reference_plane_delays():
    from quchip import PortNetwork, Resonator, Square

    mode = Resonator(freq=0.2, levels=4, label="r")
    network = PortNetwork(label="line")
    port = network.port("coupler", target=mode, rate=0.001)
    cable = network.delay("cable", duration=1.0)
    network.link(port, cable)
    plane = network.expose("readout", at=cable.port(2))
    chip = Chip([mode], port_network=network, frame="rotating")
    sequence = QuantumSequence(chip)
    sequence.schedule(plane.input, envelope=Square(duration=0.01, amplitude=0.1))
    result = sequence.simulate(duration=3.0, e_ops={plane: plane.output},
                               states="none")
    field = result.output(plane)
    assert len(result.times) < 1000
    assert np.max(field.photon_flux) == pytest.approx(0.01, abs=1e-6)
    peak_time = np.asarray(result.times)[np.argmax(field.photon_flux)]
    assert 2.0 <= peak_time <= 2.01


def test_delayed_initial_emission_preserves_zero_fill_onset():
    from quchip import PortNetwork, Resonator

    mode = Resonator(freq=0.2, levels=2, label="r")
    network = PortNetwork(label="line")
    port = network.port("coupler", target=mode, rate=0.001)
    cable = network.delay("cable", duration=1.0)
    network.link(port, cable)
    plane = network.expose("readout", at=cable.port(2))
    chip = Chip([mode], port_network=network, frame="rotating")
    initial = (array_kernel().basis(2, 0) + array_kernel().basis(2, 1)) / np.sqrt(2)
    result = QuantumSequence(chip).simulate(duration=3.0, initial_state=initial,
                                            e_ops={plane: plane.output}, states="none")
    assert 1.0 in result.times
    assert np.nextafter(1.0, 0.0) in result.times
    field = result.output(plane).amplitude
    np.testing.assert_array_equal(field[result.times < 1.0], 0.0)
    assert abs(field[np.flatnonzero(result.times == 1.0)[0]]) == pytest.approx(np.sqrt(0.001) / 2)
