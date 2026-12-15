from __future__ import annotations

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from quchip import Chip, ControlEquipment, PortNetwork, QuantumSequence, Resonator, Square
from quchip import Crosstalk, Gain
from quchip.control.field import CoherentInput
from quchip.declarative.signals import evaluate_signal_program


def _one_port_chip(*, rate: float = 0.04, delay: float = 0.0) -> tuple[Chip, Resonator]:
    resonator = Resonator(freq=5.0, levels=2, label="r")
    network = PortNetwork(label="line")
    port = network.port("coupler", target=resonator, rate=rate)
    if delay:
        cable = network.delay("cable", duration=delay)
        network.link(port, cable)
        network.expose("feedline", at=cable.port(2))
    chip = Chip([resonator], port_network=network, frame="lab")
    return chip, resonator


def _dynamic_matrix(engine: object, time: float) -> np.ndarray:
    terms = engine.dynamic_terms  # type: ignore[attr-defined]
    matrix = np.zeros(terms[0].operator.shape, dtype=complex)
    for term in terms:
        coefficient = evaluate_signal_program(term.time_dependence.signal, time)
        matrix = matrix + np.asarray(term.operator.to_dense()) * coefficient
    return matrix


@pytest.mark.parametrize("theta", [0., 1e-6, -2.**-43, .31])
def test_boundary_phase_applies_to_both_outgoing_fields_under_either_label(theta: float) -> None:
    """A phase after the port multiplies the output and cancels from the drive S†L."""
    from quchip import Port

    gain = np.exp(1j * theta)
    a = np.diag([1.], 1)
    for label in ("p", "renamed"):
        resonator = Resonator(freq=.6, levels=2, label="r")
        if label == "p":
            port = Port(resonator, rate=.25, label="p")
            network = PortNetwork.from_ports([port], scattering=[[gain]])
        else:
            network = PortNetwork(scattering=[[gain]])
            network.expose(label, at=network.port("p", target=resonator, rate=.25))
        plane = network.external_port(label)
        chip = Chip([resonator], port_network=network, frame="lab", backend="qutip")
        sequence = QuantumSequence(chip)
        sequence.schedule(plane.input, envelope=Square(duration=1., amplitude=.2), freq=0.)
        model = sequence.resolve()
        np.testing.assert_array_equal(model.slh.S, [[gain]])
        np.testing.assert_array_equal(model.slh.L[0].to_dense(), .5 * gain * a)
        np.testing.assert_allclose(_dynamic_matrix(model, .5), .1j * (a - a.T), atol=1e-16, rtol=0)

        initial = chip.backend.from_array(np.array([[1.], [1j]]) / np.sqrt(2))
        result = sequence.simulate([.1, .2], initial_state=initial, e_ops={plane: plane.output}, partition=False)
        np.testing.assert_allclose(result.output(plane).amplitude[0], gain * (.2 + .25j), atol=5e-16, rtol=0)


def test_exposure_delay_shifts_incident_beta_at_the_system_boundary() -> None:
    """An exposure delay shifts the incident field at the system reference plane."""
    chip, _ = _one_port_chip(delay=0.25)
    sequence = QuantumSequence(chip)
    sequence.schedule(CoherentInput("feedline"), envelope=Square(duration=1.0, amplitude=0.2))
    engine = sequence.build_problem(tlist=np.linspace(0.0, 1.5, 16)).engine_result

    beta = engine.coherent_inputs[0].beta
    assert evaluate_signal_program(beta, 0.1) == pytest.approx(0.0)
    assert evaluate_signal_program(beta, 0.5) == pytest.approx(0.2)


def test_control_equipment_rejects_field_inputs_and_field_transforms() -> None:
    """Control equipment and transforms reject field-source endpoints."""
    source = CoherentInput("feedline")
    assert source.target_label == "feedline"
    with pytest.raises(TypeError, match="BaseDrive"):
        ControlEquipment([source])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="PortNetwork"):
        Gain(source, 0.5)
    with pytest.raises(TypeError, match="PortNetwork"):
        Crosstalk(source, "charge", beta=0.1)


def test_coherent_amplitude_is_jax_differentiable_through_assembly() -> None:
    """Coherent amplitude remains differentiable through solve assembly."""
    chip, _ = _one_port_chip()

    def norm(amplitude: object) -> object:
        sequence = QuantumSequence(chip)
        sequence.schedule(CoherentInput("coupler"), envelope=Square(duration=1.0, amplitude=amplitude))
        engine = sequence.build_problem(tlist=jnp.linspace(0.0, 1.0, 11)).engine_result
        matrix = sum(
            (
                term.operator.to_dense()
                * evaluate_signal_program(term.time_dependence.signal, 0.5, xp=jnp)
                for term in engine.dynamic_terms
            ),
            start=jnp.zeros((2, 2), dtype=complex),
        )
        return jnp.real(jnp.vdot(matrix, matrix))

    gradient = jax.grad(norm)(jnp.asarray(0.2))
    assert np.isfinite(float(gradient))
    assert float(gradient) > 0.0
