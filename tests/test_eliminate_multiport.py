"""A removed readout retains both directions of its hanger response."""
from __future__ import annotations

import json

import numpy as np
import pytest

from quchip import (
    Capacitive, ChargeDrive, Chip, DuffingTransmon, PortNetwork,
    QuantumSequence, Resonator, RWA, Square, VNA, eliminate,
)


def _hanger(count=2, *, g=0.04, backend="qutip", approximation=None, effective_terms=(), probe=False):
    qubits = [DuffingTransmon(freq=5.32 - .07*i, anharmonicity=-.26, levels=3 if count == 3 else 2, label=f"q{i}")
              for i in range(count)]
    readouts = [Resonator(freq=6.56 + .05*i, levels=2, internal_quality_factor=2e5, label=f"r{i}")
                for i in range(count)]
    network = PortNetwork(label="feedline")
    right = [network.port(f"r{i}_right", target=r, rate=2*np.pi*.001*(1 + .2*i), phase=.17*i)
             for i, r in enumerate(readouts)]
    left = [network.port(f"r{i}_left", target=readouts[i], rate=2*np.pi*.001*(1 - .1*i), phase=-.13*i)
            for i in reversed(range(count))]
    if count > 1:
        network.cascade(*right)
        network.cascade(*left)
    network.expose("right", input=right[0].input, output=right[-1].output)
    network.expose("left", input=left[0].input, output=left[-1].output)
    if probe:
        # A second line on r0 alone, which no retained response reaches.
        port = network.port("r0_probe", target=readouts[0], rate=2*np.pi*.0005)
        network.expose("probe", input=port.input, output=port.output)
    return Chip(qubits + readouts, [Capacitive(q, r, g=g) for q, r in zip(qubits, readouts)],
                port_network=network, frame=5.2, approximation=RWA() if approximation is None else approximation,
                backend=backend, effective_terms=effective_terms)


@pytest.mark.unit
def test_multiport_pole_matches_rank_one_scattering_and_rebinding():
    """Unequal port rates and phases give one coupled pole, which follows network parameter rebinding."""
    chip = _hanger(1, g=0.)
    chip = chip.with_params({"port.r0_right.rate": .007, "port.r0_left.rate": .011,
                             "port.r0_right.phase": .21, "port.r0_left.phase": -.37})
    reduced = eliminate(chip, "r0").chip
    shifted = reduced.with_params({"network.response.r0.freq": 6.6})
    frequencies = np.array([6.58, 6.6, 6.62])
    v = np.sqrt([.007, .011]) * np.exp(1j*np.array([.21, -.37]))
    loss = 2*np.pi*chip["r0"].freq / 2e5
    # The VNA convention conjugates the internal exp(-i*omega*t) solution.
    expected = (np.eye(2) - v[None, :, None] * v.conj()[None, None, :]
                / ((.018 + loss)/2 - 2j*np.pi*(frequencies - 6.6))[:, None, None]).conj()
    # With g = 0 the reduction is exact. The probes sit on the pole or far from it,
    # where round-off stays below 1e-14.
    np.testing.assert_allclose(VNA(shifted).sweep(frequencies).matrix, expected, atol=1e-12, rtol=0)
    assert reduced.parameters["network.response.r0.freq"] == pytest.approx(chip["r0"].freq)
    symmetric = eliminate(_hanger(1, g=0.), "r0").chip
    s = np.asarray(VNA(symmetric).sweep(frequencies).matrix)
    # Equal port amplitudes make S00 - 1 equal S10 up to round-off.
    np.testing.assert_allclose(s[:, 0, 0], 1 + s[:, 1, 0], atol=1e-12, rtol=0)


@pytest.mark.parametrize("operation", ["finite", "conditional", "options", "transient"])
def test_multiport_response_rejects_unsupported_field_routes(operation):
    """Unsupported field calculations cannot silently discard the removed pole."""
    reduced = eliminate(_hanger(), "r1").chip
    with pytest.raises(NotImplementedError, match="multiport mode responses"):
        vna = VNA(reduced)
        if operation == "finite":
            vna.finite_power([6.6], [.01], input="right")
        elif operation == "conditional":
            vna.sweep([6.6], when={"q1": 1})
        elif operation == "options":
            vna.sweep([6.6], options={})
        else:
            sequence = QuantumSequence(reduced)
            sequence.schedule(reduced.port_network.external_port("left").input,
                              envelope=Square(duration=2., amplitude=.01), freq=6.61)
            sequence.build_problem(np.linspace(0., 2., 5))


@pytest.mark.parametrize("local", [False, True])
def test_multiport_response_rejects_records_of_hidden_channels_on_the_removed_mode(local):
    """A hidden channel on a removed readout lacks its pole, also after a later reduction carries it."""
    from dataclasses import replace

    from quchip import with_monitoring
    from quchip.dynamics.solve import solve_problem
    base = _hanger(probe=True)
    # The q0-r1 coupling makes the later local reduction of r0 carry the channel of r1.
    chip = Chip(list(base.devices), [*base.couplings, Capacitive(base["q0"], base["r1"], g=.02)],
                port_network=base.port_network, frame=5.2, approximation=RWA())
    once = eliminate(chip, "r1", local=local).chip
    terms = next(terms for terms in once.effective_terms if terms.omitted_responses)
    assert terms.omitted_responses == {"internal_photon_loss": ("r1",)}
    # The record survives serialization and a later reduction. It also stays
    # with the channel when the network drops the pole, as the channel still lacks r1.
    data = json.loads(json.dumps(once.to_dict()))
    restored = Chip.from_dict(data)
    data["port_network"]["mode_responses"] = []
    stripped = Chip.from_dict(data)
    for reduced, removed in ((restored, ("r1",)), (stripped, ("r1",)),
                             (eliminate(restored, "r0", local=local).chip, ("r0", "r1"))):
        sequence = QuantumSequence(reduced)
        problem = replace(sequence.build_problem(np.linspace(0., 2., 3), e_ops=reduced.e_ops(q0="n")),
                          solver="smesolve", run_args={"ntraj": 2, "seeds": 1},
                          options={"dt": 0.01, "progress_bar": ""})
        hidden = [channel.key for channel in problem.engine_result.slh.channels if channel.accessibility == "hidden"]
        # A channel named after a removed readout acts on that readout.
        affected = [key for key in hidden if any(label in key for label in removed)]
        assert affected
        for key in hidden:
            if key in affected:
                with pytest.raises(NotImplementedError, match="lacks the kept responses of removed modes"):
                    solve_problem(with_monitoring(problem, {key: 1.}))
                # A concrete zero efficiency records nothing.
                assert np.all(np.isfinite(np.real(solve_problem(with_monitoring(problem, {key: 0.})).expect("q0"))))
            else:
                assert np.all(np.isfinite(np.real(solve_problem(with_monitoring(problem, {key: 1.})).expect("q0"))))


@pytest.mark.parametrize(("method", "local"), [("sw", False), ("sw", True), ("exact", False)])
@pytest.mark.parametrize("upstream", [True, False])
def test_mixed_port_elimination_preserves_complex_matrix_order(method, local, upstream):
    """A scalar pole stays on its original side of a two-port pole in either removal order."""
    qa = DuffingTransmon(freq=4.8, anharmonicity=-.2, levels=2, T1=1000, label="qa")
    qb = DuffingTransmon(freq=5.1, anharmonicity=-.2, levels=2, T1=1200, label="qb")
    a = Resonator(freq=6.4, levels=2, label="a")
    b = Resonator(freq=6.5, levels=2, label="b")
    network = PortNetwork()
    pa = network.port("a_port", target=a, rate=.017)
    br = network.port("b_right", target=b, rate=.013, phase=.19)
    bl = network.port("b_left", target=b, rate=.013, phase=-.23)
    line = (pa, br) if upstream else (br, pa)
    network.cascade(*line)
    network.expose("right", input=line[0].input, output=line[-1].output)
    network.expose("left", at=bl)
    chip = Chip([qa, qb, a, b], [Capacitive(qa, a, g=0.), Capacitive(qb, b, g=0.)],
                port_network=network, frame="lab", approximation=RWA())
    frequencies = np.array([6.399, 6.4, 6.401, 6.499, 6.5, 6.501])
    scalar = 1 - .017 / (.017/2 - 2j*np.pi*(frequencies - a.freq))
    diagonal = np.broadcast_to(np.eye(2, dtype=complex), (len(frequencies), 2, 2)).copy()
    diagonal[:, 0, 0] = scalar
    v = np.sqrt(.013) * np.exp(1j*np.array([.19, -.23]))
    hanger = (np.eye(2) - v[None, :, None] * v.conj()[None, None, :]
              / (.013 - 2j*np.pi*(frequencies - b.freq))[:, None, None])
    expected = (hanger @ diagonal if upstream else diagonal @ hanger).conj()
    # Zero couplings make the reduction exact. One ulp of the lab-frame pole frequency
    # moves S by up to 4*eps*omega/kappa = 2e-12.
    np.testing.assert_allclose(VNA(chip).sweep(frequencies).matrix, expected, atol=2e-12, rtol=0)
    for order in (("a", "b"), ("b", "a")):
        reduced = chip
        for mode in order:
            reduced = eliminate(reduced, mode, method=method, local=local).chip
            np.testing.assert_allclose(VNA(reduced).sweep(frequencies).matrix, expected, atol=2e-12, rtol=0)


@pytest.mark.validation
def test_lossless_hanger_response_converges_to_the_full_linear_limit():
    """Without discarded internal-loss correlations, exact reduction preserves the full single-excitation transfer."""
    chip = _hanger().with_params({"r0.internal_quality_factor": np.inf, "r1.internal_quality_factor": np.inf})
    frequencies = np.array([6.559, 6.561, 6.609, 6.611, 6.613])
    full = VNA(chip).sweep(frequencies).matrix
    reduced = eliminate(eliminate(chip, "r0", method="exact").chip, "r1", method="exact").chip
    # Only round-off remains. One ulp of a pole's angular frequency moves S by
    # 4*eps*omega/kappa, about 3e-12 at resonance.
    np.testing.assert_allclose(VNA(reduced).sweep(frequencies).matrix, full, atol=2e-11, rtol=0)


@pytest.mark.unit
def test_partition_and_restrict_keep_a_retained_pole_whole():
    """Partition keeps a retained pole with its survivor, and restrict refuses to split its ports."""
    qubit = DuffingTransmon(freq=5.3, anharmonicity=-.26, levels=2, label="q")
    readout = Resonator(freq=6.56, levels=2, label="r")
    spare = Resonator(freq=7.1, levels=2, label="s")
    network = PortNetwork(label="lines")
    network.expose("right", at=network.port("r_right", target=readout, rate=.006, phase=.2))
    network.expose("left", at=network.port("r_left", target=readout, rate=.004))
    network.expose("spare", at=network.port("s_port", target=spare, rate=.01))
    chip = Chip([qubit, readout, spare], [Capacitive(qubit, readout, g=0.)], port_network=network,
                approximation=RWA())
    reduced = eliminate(chip, "r", local=True).chip
    with pytest.raises(ValueError, match="needs all of its ports"):
        reduced.port_network.restrict(["r_right"])
    part = reduced.partition()
    assert len(part) == 2
    frequencies = np.array([6.558, 6.5599, 6.56, 6.5601, 6.562])
    v = np.sqrt([.006, .004]) * np.exp(1j*np.array([.2, 0.]))
    expected = (np.eye(2) - v[None, :, None] * v.conj()[None, None, :]
                / (.005 - 2j*np.pi*(frequencies - 6.56))[:, None, None]).conj()
    # With g = 0 the reduction is exact. One ulp of the pole's angular frequency
    # moves S by 4*eps*omega/kappa, about 4e-12 at resonance.
    np.testing.assert_allclose(VNA(part.components[part.owner_of("q")].chip).sweep(frequencies).matrix, expected,
                               atol=1e-11, rtol=0)


def _two_readout_hanger(detuning=0., *, one_way=False, internal_quality_factor=None, thermal_occupation=None,
                        backend="qutip"):
    """A kept readout r0 and a removed readout r1 on one line; only r1 couples to the qubit."""
    qubit = DuffingTransmon(freq=5.3, anharmonicity=-.26, levels=2, label="q")
    kept = Resonator(freq=6., levels=2, internal_quality_factor=internal_quality_factor,
                     thermal_occupation=thermal_occupation, label="r0")
    removed = Resonator(freq=6. + detuning, levels=2, label="r1")
    network = PortNetwork(label="line")
    right = [network.port("r0_right", target=kept, rate=.006), network.port("r1_right", target=removed, rate=.006)]
    left = [network.port("r1_left", target=removed, rate=.006)]
    if not one_way:
        left.append(network.port("r0_left", target=kept, rate=.006))
        network.cascade(*left)
    network.cascade(*right)
    network.expose("right", input=right[0].input, output=right[-1].output)
    network.expose("left", input=left[0].input, output=left[-1].output)
    chip = Chip([qubit, kept, removed], [Capacitive(qubit, removed, g=.04, label="c")], port_network=network,
                frame=6., approximation=RWA(), backend=backend)
    chip.wire(ChargeDrive(kept, label="d"))
    return chip


@pytest.mark.unit
def test_return_path_entry_follows_direction_loss_and_model_support():
    """A one-way path gives zero, kept loss lowers the value, and thermal occupation makes it unavailable."""
    lossless = eliminate(_two_readout_hanger(), "r1").validity["r1_response"]["self_energy_over_width"]
    one_way = eliminate(_two_readout_hanger(one_way=True), "r1").validity["r1_response"]
    assert one_way["self_energy_over_width"] == 0. and bool(one_way["is_valid"])
    # An internal rate of 0.006 /ns raises the amplitude damping of r0 from 0.006 /ns to 0.009 /ns.
    lossy = eliminate(_two_readout_hanger(internal_quality_factor=2*np.pi*6./.006), "r1").validity["r1_response"]
    np.testing.assert_allclose(lossy["self_energy_over_width"], lossless*2/3, rtol=1e-12)
    thermal = _two_readout_hanger(internal_quality_factor=2*np.pi*6./1e-4, thermal_occupation=.01)
    reduction = eliminate(thermal, "r1")
    assert reduction.validity["r1_response"] == {"self_energy_over_width": None, "is_valid": None}
    assert "r1_response |Σ|/h=unavailable" in reduction.describe()


@pytest.mark.validation
def test_return_path_entry_matches_the_driven_error_of_a_kept_readout():
    """The entry matches the relative error of the reduced steady amplitude of r0 under a weak resonant drive."""
    def amplitude(chip):
        sequence = QuantumSequence(chip)
        sequence.schedule("d", envelope=Square(duration=3000., amplitude=2e-5), freq=6.)
        result = sequence.simulate(tlist=np.linspace(0., 3000., 3), e_ops=chip.e_ops(r0="a"))
        return complex(np.asarray(result.expect("r0"))[-1])

    for detuning in (0., .005, .02):
        full = _two_readout_hanger(detuning)
        reduction = eliminate(full, "r1")
        error = abs(amplitude(reduction.chip) - amplitude(full)) / abs(amplitude(full))
        # The pole replaces the dressed readout and its qubit, which moves the error by 0.3% at 0 MHz.
        np.testing.assert_allclose(reduction.validity["r1_response"]["self_energy_over_width"], error, rtol=5e-3)
