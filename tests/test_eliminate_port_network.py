"""Network-connected linear-mode elimination transforms the SLH boundary."""

from __future__ import annotations

import json
import re
from dataclasses import replace

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from quchip import (
    Capacitive, Chip, CrossKerr, DuffingTransmon, Exact, PortNetwork, QuantumSequence, Resonator, RWA,
    eliminate, with_monitoring,
)
from quchip.dynamics.solve import solve_problem
from quchip.observables import OutputField


def _readout_chip(*, phase_shift: float | None = None, approximation=RWA()) -> tuple[Chip, float]:
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=3, label="q")
    resonator = Resonator(freq=6.0, levels=3, label="r")
    network = PortNetwork(label="readout_line")
    port = network.port("readout", target=resonator, rate=0.03, phase=0.2)
    if phase_shift is not None:
        shifter = network.phase_shift("cable", phase=phase_shift)
        line = network.delay("line", duration=0.125)
        network.cascade(port, shifter, line.input_terminal("1"))
        network.expose("feedline", input=port.input, output=line.output_terminal("2"))
    chip = Chip(
        [qubit, resonator],
        [Capacitive(qubit, resonator, g=0.04, label="qr")],
        port_network=network,
        approximation=approximation,
    )
    # The retained jump uses exp(-S), whose one-excitation transfer is sin(g/Delta).
    return chip, 0.03 * np.sin(0.04 / (5.0 - 6.0)) ** 2


def test_eliminate_retargets_port_without_double_counting_purcell() -> None:
    """The transformed external channel is retained without folding it into survivor T1."""
    chip, expected_rate = _readout_chip()

    reduced = eliminate(chip, "r").chip

    assert reduced.port_network is not None
    assert tuple(plane.label for plane in reduced.port_network.external_ports) == ("readout",)
    assert reduced.port("readout").resolve_targets(reduced) == ("q",)
    assert reduced["q"].T1 is None
    channel = reduced.resolve().slh.external_channels[0]
    matrix_element = channel.coupling.to_dense()[0, 1]
    np.testing.assert_allclose(np.abs(matrix_element) ** 2, expected_rate, rtol=1e-6)


def _feedline_chip() -> Chip:
    """Three qubits read out through resonators in series on one feedline."""
    qubits = [DuffingTransmon(freq=freq, anharmonicity=-0.26, levels=2, label=f"q{index}")
              for index, freq in enumerate((5.326, 5.192, 5.06), start=1)]
    readouts = [Resonator(freq=freq, levels=2, label=f"r{index}", internal_quality_factor=1e4)
                for index, freq in enumerate((6.558, 6.657, 6.756), start=1)]
    network = PortNetwork(label="feed")
    ports = [network.port(f"p{index}", target=readout, rate=0.01) for index, readout in enumerate(readouts, start=1)]
    network.cascade(*ports)
    network.expose("line", input=ports[0].input, output=ports[-1].output)
    couplings = [Capacitive(qubit, readout, g=0.04) for qubit, readout in zip(qubits, readouts)]
    return Chip([*qubits, *readouts], couplings, port_network=network, frame=5.2, approximation=RWA())


@pytest.mark.parametrize(
    ("modes", "options", "legs", "beyond"),
    [(("r2",), {"method": "exact"}, ([], ["r2_transmission"]), ("r3",)),
     (("r2", "r1"), {"method": "exact"}, (["r1_transmission"], ["r2_transmission"]), ()),
     (("r2", "r1"), {"method": "sw", "local": True}, (["r1_transmission"], ["r2_transmission"]), ())],
    ids=["middle-readout", "middle-then-first-readout", "middle-then-first-readout-local"],
)
def test_feedline_readout_elimination_keeps_the_line_transmission(modes, options, legs, beyond) -> None:
    """Readouts removed from a shared feedline keep their transmission as one-pass sections."""
    import json

    from quchip import VNA

    chip = _feedline_chip()
    legs_by_mode = {edge.device_b_label: edge for edge in chip.couplings}
    ports_by_mode = {port.resolve_targets(chip)[0]: port for port in chip.ports}
    detuning = min(abs(chip[mode].freq - chip[legs_by_mode[mode].device_a_label].freq) for mode in modes)
    g = max(legs_by_mode[mode].g for mode in modes)
    rate = float(ports_by_mode[modes[-1]].rate_value(chip))
    # Purcell dispersion for exact reduction; the fourth-order energy shift also limits SW.
    bound = (2 * (g / detuning)**2 * rate / (2 * np.pi * detuning) if options["method"] == "exact"
             else 2 * 8 * np.pi * g**4 / (rate * detuning**3))
    last_edge = legs_by_mode[modes[-1]]
    mode_freq = chip[modes[-1]].freq
    last_detuning = mode_freq - chip[last_edge.device_a_label].freq
    # The isolated RWA pair gives the removed mode's dressed lowering weight.
    weight = ((1 + last_detuning / np.hypot(last_detuning, 2 * last_edge.g)) / 2
              if options["method"] == "exact" else np.cos(last_edge.g / last_detuning)**2)
    kappa_over_delta = (weight * rate / (2 * np.pi * min(abs(chip[label].freq - mode_freq) for label in beyond))
                        if beyond else 0.0)
    reduced_chip = chip
    for mode in modes:
        result = eliminate(reduced_chip, mode, **options)
        reduced_chip = result.chip
    restored = Chip.from_dict(json.loads(json.dumps(reduced_chip.to_dict())))

    # A section filters the outbound leg, unless kept readouts lie only downstream of it.
    plane = restored.resolve().slh.external_channels[0].reference
    assert ([element.label for element in plane.inbound], [element.label for element in plane.outbound]) == legs
    # The diagnostic uses incoming detunings, so it is a scale rather than a strict field-error bound.
    section = result.validity[f"{modes[-1]}_transmission"]
    assert section["kappa_over_delta"] == pytest.approx(kappa_over_delta, rel=1e-12, abs=1e-12)
    assert section["is_valid"]
    assert f"{modes[-1]}_transmission κ/Δ={float(section['kappa_over_delta']):.2g} ✓" in result.describe()

    # The readout-like eigenvalue of each isolated RWA pair sets its resonance.
    poles = []
    for mode, edge in legs_by_mode.items():
        fr, fq = chip[mode].freq, chip[edge.device_a_label].freq
        poles.append((fr + fq + np.hypot(fr - fq, 2 * edge.g)) / 2)
    frequencies = np.concatenate([pole + np.array([-1e-3, 0.0, 1e-3]) for pole in poles])
    full = np.asarray(VNA(chip).sweep(frequencies).matrix)[:, 0, 0]
    reduced = np.asarray(VNA(restored).sweep(frequencies).matrix)[:, 0, 0]
    # Reducing the line's own Hamiltonian term with the chip moves the kept dips by 8e-3.
    # A second removal that drops its readout's internal loss errs by 0.6 at that dip.
    assert np.max(np.abs(full - reduced)) < bound


def _spectator_dressed_boundary(g=0.12, *, backend="qutip", shared=True, effective=False) -> Chip:
    """A conserved boundary occupation shifts the spectator pair's virtual excitation energy."""
    from quchip import EffectiveTerms

    mode = Resonator(freq=7.0, levels=2, label="m")
    first = Resonator(freq=4.0, levels=2, label="a")
    second = Resonator(freq=5.0, levels=2, label="b")
    network = PortNetwork(label="line")
    port = network.port("pm", target=mode, rate=0.03)
    if shared:
        other = network.port("pb", target=second, rate=0.02)
        network.cascade(port, other)
        network.expose("feed", input=port.input, output=other.output)
    couplings = [CrossKerr(mode, first, chi=0.7, label="ma")]
    terms = []
    if effective:
        coordinate = np.array([[0.0, 1.0], [1.0, 0.0]])
        terms = [EffectiveTerms(("a", "b"), (2, 2), g * np.kron(coordinate, coordinate), label="pair")]
    else:
        couplings.append(Capacitive(first, second, g=g, label="ab"))
    return Chip([mode, first, second], couplings, port_network=network, approximation=Exact(),
                backend=backend, effective_terms=terms)


@pytest.mark.validation
@pytest.mark.optional_backend
def test_local_spectator_section_derivatives_match_analytic_rotation() -> None:
    """A traced spectator coupling retains the pole and weight curvature, including at zero coupling."""
    pytest.importorskip("dynamiqs")

    def section_values(strength):
        reduced = eliminate(_spectator_dressed_boundary(strength, backend="dynamiqs"), "m", local=True).chip
        prefix = "network.component.m_transmission."
        return jnp.array([reduced.parameters[prefix + key] for key in ("freq", "external_rate")])

    difference = 1 / 9.0 - 1 / 9.7
    g = np.array([0.0, 0.12])
    actual = jax.jit(jax.vmap(jax.jacfwd(jax.jacfwd(section_values))))(jnp.asarray(g))
    expected = np.stack([np.full_like(g, 2 * difference), -0.06 * difference**2 * np.cos(2 * g * difference)], axis=1)
    # The traced section evaluates these closed forms, so its derivatives differ only by round-off.
    # The measured error is below 1e-13 relative, well inside both tolerances.
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-13)


def _issue_readout_chip(g: float = 0.06, *, internal_quality_factor: float | None = None) -> Chip:
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q", T1=20000.0)
    resonator = Resonator(freq=6.0, levels=3, label="r", internal_quality_factor=internal_quality_factor)
    network = PortNetwork(label="m")
    network.port("r", target=resonator, rate=0.05)
    return Chip([qubit, resonator], [Capacitive(qubit, resonator, g=g)], port_network=network, approximation=RWA())


@pytest.mark.validation
def test_reduced_boundary_residual_is_second_order_in_the_coupling() -> None:
    """Halving g quarters the residual across the eliminated dip, as Purcell dispersion predicts."""
    from quchip import VNA

    def residual(g: float) -> float:
        chip = _issue_readout_chip(g)
        frequencies = chip.freq("r") + np.linspace(-0.02, 0.02, 41)
        full = np.asarray(VNA(chip).sweep(frequencies).matrix)[:, 0, 0]
        reduced = np.asarray(VNA(eliminate(chip, "r", method="exact").chip).sweep(frequencies).matrix)[:, 0, 0]
        return float(np.max(np.abs(full - reduced)))

    np.testing.assert_allclose(residual(0.06) / residual(0.03), 4.0, rtol=0.05)


def _monitored_readout(shared: bool) -> Chip:
    """A transmon and a lossy readout on a one-port line, alone or upstream of a kept readout."""
    qubit = DuffingTransmon(freq=5.3, anharmonicity=-0.26, levels=2, T1=50e3, label="q")
    readout = Resonator(freq=6.0, levels=3, internal_quality_factor=2e4, label="r")
    devices = [qubit, readout]
    network = PortNetwork(label="line")
    port = network.port("r_port", target=readout, rate=0.006)
    output = port.output
    if shared:
        kept = Resonator(freq=6.3, levels=2, label="k")
        devices.append(kept)
        downstream = network.port("k_port", target=kept, rate=0.006)
        network.cascade(port, downstream)
        output = downstream.output
    network.expose("line", input=port.input, output=output)
    return Chip(devices, [Capacitive(qubit, readout, g=0.04)], port_network=network, frame=6.0,
                approximation=RWA())


def _monitoring_problem(chip: Chip, observed: str = "q"):
    sequence = QuantumSequence(chip)
    e_ops = chip.e_ops(**{observed: "n"})
    return replace(sequence.build_problem(np.linspace(0., 2., 3), e_ops=e_ops), solver="smesolve",
                   run_args={"ntraj": 2, "seeds": 1}, options={"dt": 0.01, "progress_bar": ""})


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("local", [False, True])
def test_section_rejects_records_that_miss_the_readout_response(shared, local) -> None:
    """Records of the line and of channels on the removed readout raise; other records and solves run."""
    reduced = eliminate(_monitored_readout(shared), "r", local=local).chip
    data = json.loads(json.dumps(reduced.to_dict()))
    chips = [Chip.from_dict(data)]
    if not shared:
        # Without the section, the transformed port and the carried channels still lack the readout.
        data["port_network"].update(components=[], connections=[], exposures=[
            {"label": "line", "input": ["r_port", "field"], "output": ["r_port", "field"]}])
        chips.append(Chip.from_dict(data))
    affected = {"line", "hidden.retained_r.internal_photon_loss"}
    for chip in chips:
        # The output field applies the section at the carrier.
        QuantumSequence(chip).build_problem(np.linspace(0., 2., 3), e_ops={"line": OutputField("line")})
        problem = _monitoring_problem(chip)
        keys = {channel.key for channel in problem.engine_result.slh.channels}
        assert affected < keys
        for key in keys:
            if key in affected:
                with pytest.raises(NotImplementedError, match=rf"Monitored channel '{re.escape(key)}' .*\['r'\]"):
                    solve_problem(with_monitoring(problem, {key: 1.}))
            # A concrete zero efficiency records nothing.
            result = solve_problem(with_monitoring(problem, {key: 0. if key in affected else 1.}))
            assert np.all(np.isfinite(np.real(result.expect("q"))))


def _two_readout_chip(backend: str = "qutip") -> Chip:
    """Two qubits on a bus, each read out through its own port-coupled resonator."""
    first = DuffingTransmon(freq=5.326, anharmonicity=-0.262, levels=2, label="q1", T1=30000.0)
    second = DuffingTransmon(freq=5.192, anharmonicity=-0.264, levels=2, label="q2", T1=30000.0)
    bus = Resonator(freq=6.298, levels=2, label="bus")
    readout1 = Resonator(freq=6.558, levels=2, label="r1")
    readout2 = Resonator(freq=6.657, levels=2, label="r2")
    network = PortNetwork(label="feed")
    network.port("p1", target=readout1, rate=0.01)
    network.port("p2", target=readout2, rate=0.01)
    couplings = [Capacitive(first, bus, g=0.03), Capacitive(second, bus, g=0.03),
                 Capacitive(first, readout1, g=0.04), Capacitive(second, readout2, g=0.04)]
    return Chip([first, second, bus, readout1, readout2], couplings, port_network=network, frame=5.2,
                approximation=RWA(), backend=backend)


def _eliminate_in_order(chip: Chip, order: tuple[str, ...], method: str) -> Chip:
    for mode in order:
        chip = eliminate(chip, mode, method=method).chip
    return chip


@pytest.mark.validation
def test_doubly_reduced_boundary_reproduces_the_full_two_port_response() -> None:
    """Eliminating both readout modes leaves each port with only its own Purcell dispersion residual."""
    from quchip import VNA

    chip = _two_readout_chip()
    frequencies = np.array([5.15, 5.19, 5.2, 5.25, 5.32, 5.33, 5.4])
    full = np.asarray(VNA(chip).sweep(frequencies).matrix)
    reduced = np.asarray(VNA(_eliminate_in_order(chip, ("r1", "r2"), "exact")).sweep(frequencies).matrix)

    # With dressed sections, each reflection misses less than 0.1 (g/Δ)² κ/(2π|Δ|)
    # of its own readout mode. Transmission misses less than 0.1 of the smaller one.
    next_order = [0.04**2 / detuning**2 * 0.01 / (2 * np.pi * detuning) for detuning in (1.232, 1.465)]
    for index, bound in enumerate(next_order):
        assert np.max(np.abs(full[:, index, index] - reduced[:, index, index])) < 4 * bound
    assert np.max(np.abs(full[:, 1, 0] - reduced[:, 1, 0])) < min(next_order)
    assert np.max(np.abs(full[:, 0, 1] - reduced[:, 0, 1])) < min(next_order)


def test_field_elimination_rejects_projected_survivor_basis() -> None:
    """A resolved-size port is not stored as an authored-size operator."""
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=4, label="q")
    qubit.basis = "eigen"
    qubit.projection_levels = 2
    resonator = Resonator(freq=6.0, levels=3, label="r")
    network = PortNetwork(label="line")
    network.port("readout", target=resonator, rate=0.03)
    chip = Chip(
        [qubit, resonator],
        [Capacitive(qubit, resonator, g=0.04, label="qr")],
        port_network=network,
        approximation=Exact(),
    )

    with pytest.raises(NotImplementedError, match="projected survivor basis"):
        eliminate(chip, "r")
