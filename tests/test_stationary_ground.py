"""Dressed ground populations of undriven chips with cold local reservoirs."""

import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from quchip import (
    AccuracyWarning, Capacitive, Chip, CollapseChannel, EffectiveTerms, Exact, ExcitationCutoff,
    Fluxonium, PortNetwork, Qubit, RWA, Resonator, Sweep, VNA,
)
from quchip.declarative import CouplingModel


def _messages(call):
    """Read the population warnings and their source locations."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    notices = [w for w in caught if issubclass(w.category, AccuracyWarning)]
    assert all(Path(w.filename) == Path(__file__) for w in notices)
    return result, [str(w.message) for w in notices]


def _checked(call, *args, **kwargs):
    """Request the optional cold check and capture its warnings."""
    return _messages(lambda: call(*args, check_cold=True, **kwargs))


def _population(message):
    """Read the cold population from a warning."""
    assert "undriven, zero-temperature reference" in message
    assert "RWA()" in message and "3.3" in message
    return float(re.search(r"population ([\d.e+-]+)", message).group(1))


def _readout(qubit, frequency, levels, *, g=.05, rate=.01, backend="qutip"):
    mode = Resonator(freq=frequency, levels=levels, label="r")
    network = PortNetwork()
    network.port("p", target=mode, rate=rate)
    return Chip([qubit, mode], [Capacitive(qubit, mode, g=g)], port_network=network,
                approximation=Exact(), backend=backend)


@pytest.mark.validation
def test_fluxonium_population_and_reflection_with_and_without_rank_check():
    """The full ground projector and the one-port response agree with the phase-grid Lindblad model."""
    flux = Fluxonium(E_C=1, E_J=4, E_L=1, phi_ext=.5, levels=5, num_basis=81, basis="eigen", label="f")
    chip = _readout(flux, 5., 4)
    state, (message,) = _checked(chip.steadystate)
    assert "uniqueness" in message and "not checked" in message and "diagnostic_max_dimension" in message
    assert state.nullity is None
    # The 81-point second difference and the centered charge stencil, projected onto five levels.
    phi, step = np.linspace(-5*np.pi, 5*np.pi, 81, endpoint=False, retstep=True)
    shift = np.eye(81, k=1)
    h = 4*(2*np.eye(81) - shift - shift.T)/step**2 + np.diag((phi + np.pi)**2/2 - 4*np.cos(phi))
    energies, vectors = np.linalg.eigh(h)
    charge = vectors[:, :5].T @ (-.5j*(shift - shift.T)/step) @ vectors[:, :5]
    b = np.diag(np.sqrt(np.arange(1, 4)), 1)
    h0 = np.diag((energies[:5, None] + 5*np.arange(4)).ravel()) + .05*np.kron(charge, 1j*(b.T - b))
    ground = np.linalg.eigh(h0)[1][:, 0]
    c = .1*np.kron(np.eye(5), b)
    eye = np.eye(20)
    # Row-stacked generator with its last equation replaced by the trace constraint.
    generator = -2j*np.pi*(np.kron(h0, eye) - np.kron(eye, h0.T)) + np.kron(c, c)
    generator -= .5*(np.kron(c.T @ c, eye) + np.kron(eye, c.T @ c))
    constrained = generator.copy()
    constrained[-1] = eye.ravel()
    rho = np.linalg.solve(constrained, np.eye(1, 400, 399).ravel()).reshape(20, 20)
    expected = np.vdot(ground, rho @ ground).real
    # The slow return rate is of order 1e-7/ns. Resolve even the 1.9e-9 gap to the marginal population.
    assert _population(message) == pytest.approx(expected, rel=0, abs=5e-10)
    checked, (message,) = _checked(chip.steadystate, options={"diagnostic_max_dimension": 20})
    assert checked.nullity == 1 and "not checked" not in message
    assert _population(message) == pytest.approx(expected, rel=0, abs=5e-10)
    np.testing.assert_array_equal(state.state.full(), checked.state.full())
    frequencies = np.linspace(4.9985, 5.0015, 601)
    sweep, (message,) = _checked(VNA(chip).sweep, frequencies)
    assert _population(message) == pytest.approx(expected, rel=0, abs=5e-10)
    # Compare the response at the minimum to a direct resolvent solve in the phase-grid model.
    assert np.argmin(abs(sweep.s11)) == 311
    source = c.T @ rho - rho @ c.T
    response = np.linalg.solve(generator + 2j*np.pi*frequencies[311]*np.eye(400), source.ravel())
    reflection = 1 + np.trace(c @ response.reshape(20, 20))
    assert abs(sweep.s11).min() == pytest.approx(abs(reflection), abs=1e-8, rel=0)
    _, notices = _checked(chip.steadystate, approximation=RWA())
    assert notices == []


def test_escape_rate_does_not_decide_stationary_population():
    """A smaller escape rate can give a much larger depletion of the dressed ground state."""
    qubit = Qubit(freq=5., label="q")
    resonant = _readout(qubit, 5., 2)
    _, notices = _checked(resonant.steadystate)
    assert notices == []
    weak = _readout(qubit, .5, 2, g=5e-6, rate=.5)
    _, (message,) = _checked(weak.steadystate)
    # As g tends to zero, the rates are proportional to the two Lorentzians at f_q +/- f_r.
    width = .5/(4*np.pi)
    expected = 1/(1 + (4.5**2 + width**2)/(5.5**2 + width**2))
    assert _population(message) == pytest.approx(expected, abs=1e-10, rel=0)  # omitted O((g/detuning)^2)


def test_zero_jump_variance_can_still_deplete_the_ground_state():
    """Adding the identity to the lowering jump creates coherences from the ground projector."""
    class Atom(Qubit):
        def dissipation(self, op, p):
            return (CollapseChannel(op.I + op.a, 2*np.pi, "shifted"),)

    chip = Chip([Atom(freq=1.)], approximation=Exact())
    _, (message,) = _checked(chip.steadystate)
    # D[I+a] adds a coherent drive. With decay, Rabi frequency and detuning equal, p1 = 1/(1+2+4).
    assert _population(message) == pytest.approx(6/7, abs=1e-13, rel=0)


def _pumped_qubit(gain, *, gap=1., backend="qutip"):
    down = np.array([[0., 1.], [0., 0.]])
    terms = EffectiveTerms(("q",), (2,), np.diag([0., gap - 1.]), channels=(
        CollapseChannel(down.T, gain, "gain"), CollapseChannel(down, 1 - gain, "loss")))
    return Chip([Qubit(freq=1., label="q")], effective_terms=[terms], approximation=Exact(), backend=backend)


@pytest.mark.parametrize("backend", ["qutip", pytest.param("dynamiqs", marks=pytest.mark.optional_backend)])
def test_default_warm_solve_needs_no_cold_state(backend, monkeypatch):
    """A warm bath gives p1 = n/(1+2n) with one solve, and requesting a cold check adds one solve."""
    if backend == "dynamiqs":
        pytest.importorskip("dynamiqs")
    chip = Chip([Qubit(freq=1., label="q", T1=2., thermal_occupation=.5)], approximation=Exact(), backend=backend)
    calls = []
    solver = type(chip.backend)
    solve = solver.steadystate

    def counted(self, problem, **kwargs):
        calls.append(problem.chip.devices[0].thermal_occupation)
        return solve(self, problem, **kwargs)

    monkeypatch.setattr(solver, "steadystate", counted)
    ordinary, notices = _messages(chip.steadystate)
    assert calls == [.5] and not notices
    checked, notices = _checked(chip.steadystate)
    assert calls == [.5, .5, 0.] and not notices
    assert ordinary.nullity == checked.nullity == 1
    assert ordinary.diagnostics["route"] == checked.diagnostics["route"]
    actual = chip.backend.to_array(ordinary.state)
    np.testing.assert_array_equal(actual, chip.backend.to_array(checked.state))
    np.testing.assert_allclose(actual, np.diag([.75, .25]), rtol=0, atol=1e-13)


def test_cold_check_is_opt_in_for_each_batch_point():
    """An engineered gain leaves 60% ground population at both frequencies, with the same state either way."""
    chip = _pumped_qubit(.4)
    frequencies = Sweep([1., 1.2], name="q.freq")
    observable = {"q": chip.devices[0].number_operator()}
    ordinary, notices = _messages(lambda: chip.steadystate_batch(frequencies, e_ops=observable, progress=False))
    assert not notices
    checked, messages = _checked(chip.steadystate_batch, frequencies, e_ops=observable, progress=False)
    np.testing.assert_allclose([_population(m) for m in messages], [.6, .6], rtol=0, atol=1e-13)
    np.testing.assert_array_equal(ordinary.expect("q"), checked.expect("q"))
    np.testing.assert_allclose(ordinary.expect("q"), [.4, .4], rtol=0, atol=1e-13)


def test_whole_ground_eigenspace_and_strict_population_boundary():
    """The gain fixes the excited population, and a degeneracy puts both levels in the ground space."""
    for chip in (_pumped_qubit(.4, gap=0.), _pumped_qubit(.01), _pumped_qubit(.01 - 1e-10)):
        _, notices = _checked(chip.steadystate)
        assert notices == []
    _, (message,) = _checked(_pumped_qubit(.01 + 1e-10, gap=1e-9).steadystate)
    assert _population(message) == pytest.approx(.99 - 1e-10, abs=1e-13, rel=0)


def _shifted_levels(shift, split, backend, *, reset):
    """Place a rank-one perturbation above two ground levels, then split them along w."""
    v = np.array([1., 2j, -1.])
    w = np.array([1., 0., 1.])/np.sqrt(2)
    eye = np.eye(3)
    h = shift*eye + np.outer(v, v.conj())/128 + split*np.outer(w, w)
    targets = [w] if reset else eye
    jumps = tuple(CollapseChannel(np.outer(t, e), 1/len(targets), f"reset{i}{j}")
                  for i, t in enumerate(targets) for j, e in enumerate(eye))
    terms = EffectiveTerms(("r",), (3,), h - np.diag([0., 1., 2.])/128, channels=jumps)
    return Chip([Resonator(freq=1/128, levels=3, label="r")], effective_terms=[terms],
                approximation=Exact(), backend=backend)


def test_a_shift_does_not_excite_a_state_in_the_ground_space():
    """The jumps reset the system to w, orthogonal to v in the two-dimensional ground space."""
    for shift in (0., -8., 8., 100.):
        state, messages = _checked(_shifted_levels(shift, 0., "qutip", reset=True).steadystate)
        assert messages == []
        np.testing.assert_allclose(state.state.full(), [[.5, 0, .5], [0, 0, 0], [.5, 0, .5]], atol=1e-13, rtol=0)


def test_a_common_diagonal_does_not_hide_a_small_exchange():
    """A resolved off-diagonal coupling splits two levels even below one spacing of their common energy."""
    down = np.array([[0., 1.], [0., 0.]])
    h = np.diag([100., 99.]) + 2**-48*(down + down.T)
    terms = EffectiveTerms(("q",), (2,), h, channels=(
        CollapseChannel(down, 1., "loss"), CollapseChannel(down.T, 1., "gain")))
    chip = Chip([Qubit(freq=1., label="q")], effective_terms=[terms], approximation=Exact())
    _, (message,) = _checked(chip.steadystate)
    assert _population(message) == pytest.approx(.5, rel=0, abs=1e-13)


def test_a_disjoint_upper_block_does_not_rotate_a_nearly_degenerate_ground_vector():
    """Reset to a mixture of the two low eigenvectors with weight p in the antisymmetric state."""
    h = np.diag([.75, 0., 0., 1.]).astype(complex)
    h[0, 3], h[3, 0] = .125 + .0625j, .125 - .0625j
    h[1, 2] = h[2, 1] = 2**-48
    low = np.array([[0., 1., -1., 0.], [0., 1., 1., 0.]])/np.sqrt(2)
    for p in (.989, .991):
        jumps = tuple(CollapseChannel(np.outer(v, e), rate, f"reset{i}{j}") for i, e in enumerate(np.eye(4))
                      for j, (v, rate) in enumerate(zip(low, (p, 1-p), strict=True)))
        terms = EffectiveTerms(("r",), (4,), h - np.diag(np.arange(4)/8), channels=jumps)
        chip = Chip([Resonator(freq=1/8, levels=4, label="r")], effective_terms=[terms], approximation=Exact())
        _, messages = _checked(chip.steadystate)
        if p < .99:
            assert len(messages) == 1
            assert _population(messages[0]) == pytest.approx(p, rel=0, abs=1e-13)
        else:
            assert messages == []


@pytest.mark.validation
@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_an_isolated_higher_level_does_not_hide_a_split_doublet(backend):
    """A reset to |+> and port loss confine the stationary state to the two low levels."""
    if backend == "dynamiqs":
        pytest.importorskip("dynamiqs")
    mode = Resonator(freq=1., levels=3, label="r")
    line = PortNetwork()
    line.port("p", target=mode, rate=1.)
    plus = np.array([1., 1., 0.])/np.sqrt(2)
    jumps = tuple(CollapseChannel(np.outer(plus, e), 1., f"reset{i}") for i, e in enumerate(np.eye(3)))
    for shift in (0., 100.):
        for gap in (0., 2**-47):
            h = np.diag([shift, shift, shift + 1.])
            h[0, 1] = h[1, 0] = gap/2
            terms = EffectiveTerms(("r",), (3,), h - np.diag([0., 1., 2.]), channels=jumps)
            chip = Chip([mode], port_network=line, effective_terms=[terms], approximation=Exact(), backend=backend)
            for _, messages in (_checked(chip.steadystate), _checked(VNA(chip).sweep, [.2], options={})):
                if gap == 0.:
                    assert messages == []
                else:
                    # The exchange commutes with X. Reset and loss give dx/dt = 1 - x - x/2.
                    # At stationarity x = 2/3, so the lower |-> has weight (1 - x)/2.
                    assert len(messages) == 1
                    assert _population(messages[0]) == pytest.approx(1/6, rel=0, abs=1e-13)


@pytest.mark.validation
@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_shifted_ground_multiplicities_and_resolved_splittings(backend):
    """The maximally mixed steady state assigns one third to each retained eigenvector."""
    if backend == "dynamiqs":
        pytest.importorskip("dynamiqs")
    for shift in (0., -8., 8., 100.):
        for split, weight in ((0., 2/3), (2**-38, 1/3)):
            chip = _shifted_levels(shift, split, backend, reset=False)
            _, (message,) = _checked(chip.steadystate)
            assert _population(message) == pytest.approx(weight, rel=0, abs=1e-13)


@pytest.mark.validation
@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_sector_ground_crossing_is_independent_of_the_energy_origin(backend):
    """Normal frequencies 1 ± g put the vacuum in the ground space exactly for g <= 1."""
    if backend == "dynamiqs":
        pytest.importorskip("dynamiqs")
    for shift in (0., -32., 100.):
        for g in (1., 1. - 1e-10, 1. + 1e-10):
            class Exchange(CouplingModel):
                def interaction(self, a, b, p):
                    return shift*a.I*b.I + g*(a.adag*b.a + a.a*b.adag)

            a, b = (Resonator(freq=1., levels=3, T1=1., label=k) for k in "ab")
            chip = Chip([a, b], [Exchange(a, b)], approximation=Exact(), backend=backend,
                        space=ExcitationCutoff(2))
            for options in (None, {}):
                _, messages = _checked(chip.steadystate, options=options)
                if g <= 1.:
                    assert messages == []
                else:
                    assert len(messages) == 1
                    assert _population(messages[0]) == pytest.approx(0., abs=1e-13)


@pytest.mark.parametrize("options", [None, {}])
def test_vacuum_population_uses_only_the_retained_lab_levels(options, monkeypatch):
    """The vacuum is stationary, but |11> has lower energy when the cutoff retains it."""
    class Shift(CouplingModel):
        def interaction(self, a, b, p):
            return 4 * a.I * b.I - 4 * a.n * b.n

    a = Qubit(freq=1., T1=1., label="a")
    b = Resonator(freq=1., levels=3, T1=1., label="b")
    chip = Chip([a, b], [Shift(a, b)], approximation=Exact())
    from quchip.dynamics.sector_stationary import SectorProbeModel

    checks = []
    build = SectorProbeModel._hamiltonian_ghz

    def recorded(self, levels, *, relative=False):
        if relative:
            checks.append(len(levels))
        return build(self, levels, relative=relative)

    monkeypatch.setattr(SectorProbeModel, "_hamiltonian_ghz", recorded)
    truncated = chip.with_space(ExcitationCutoff(2))
    ordinary, notices = _messages(lambda: truncated.steadystate(frame=2., options=options))
    assert not notices and not checks
    checked, (message,) = _checked(truncated.steadystate, frame=2., options=options)
    # |00>, |10>, |01>, |11>, |02>. An explicit solver option bypasses the vacuum proof.
    assert checks == ([5] if options is None else [])
    np.testing.assert_array_equal(ordinary.state.full(), checked.state.full())
    assert _population(message) == pytest.approx(0., abs=1e-14)
    _, notices = _checked(chip.with_space(ExcitationCutoff(1)).steadystate, frame=2., options=options)
    assert notices == []
    _, notices = _checked(chip.steadystate, approximation=RWA(), options=options)
    assert notices == []


def test_warm_device_and_input_are_cold_only_in_the_reference():
    """Both thermal inputs contribute to the measured state and neither can trigger a cold warning."""
    q = Qubit(freq=2., T1=1., thermal_occupation=.7, label="q")
    line = PortNetwork()
    port = line.port("p", target=q, rate=.5)
    iso = line.isolator("iso", thermal_occupation=.7)
    line.link(port, iso)
    line.expose("readout", at=iso.port(2))
    chip = Chip([q], port_network=line, approximation=Exact())
    state, notices = _checked(chip.steadystate)
    assert notices == []
    # Both reservoirs have nbar=.7, so detailed balance gives p1/p0=.7/1.7.
    assert state.state.full()[1, 1] == pytest.approx(.7/2.4, abs=1e-12)
    _, notices = _checked(VNA(chip).sweep, [2., 2.1], options={})
    assert notices == []
    assert chip.parameters["network.component.iso.thermal_occupation"] == q.thermal_occupation == .7


def test_pump_and_probe_axes_reuse_each_cold_reference(monkeypatch):
    """Each chip point gets one cold solve across pump amplitudes and probe frequencies."""
    class Atom(Qubit):
        def dissipation(self, op, p):
            return *super().dissipation(op, p), CollapseChannel(op.adag, .5, "gain")

    q = Atom(freq=2., T1=1., thermal_occupation=.1, label="q")
    line = PortNetwork()
    line.port("p", target=q, rate=.5)
    chip = Chip([q], port_network=line, approximation=Exact())
    vna = VNA(chip)
    pump = vna.pump("p", freq=2., amplitude=.2)
    solve = chip.backend.steadystate
    cold = []

    def recorded(problem, **kwargs):
        if not problem.engine_result.applied_hamiltonian.static_terms:
            cold.append(problem.chip.devices[0].T1)
        return solve(problem, **kwargs)

    monkeypatch.setattr(chip.backend, "steadystate", recorded)
    axes = ([2., 2.], pump.vary("amplitude", [.1, .2]), Sweep([1., 2.], name="q.T1"))
    ordinary, notices = _messages(lambda: vna.sweep(*axes))
    assert not notices and not cold
    sweep, messages = _checked(vna.sweep, *axes)
    assert cold == [1., 2.]
    np.testing.assert_array_equal(ordinary.matrix, sweep.matrix)
    np.testing.assert_array_equal(ordinary.conjugate_matrix, sweep.conjugate_matrix)
    # At zero temperature the total downward rate is .5 + 1/T1 and the gain rate is .5.
    np.testing.assert_allclose([_population(m) for m in messages], [.75, 2/3], atol=1e-13, rtol=0)
    assert not np.allclose(sweep.s11[0], sweep.s11[1])


@pytest.mark.parametrize("gap", [0., 2.])
def test_cold_nonunique_reference_does_not_invalidate_a_unique_warm_state(gap):
    """With thermal flips off, dephasing or a zero generator leaves a stationary manifold."""
    class Atom(Qubit):
        def dissipation(self, op, p):
            return (CollapseChannel(op.n, gap, "dephase"), CollapseChannel(op.sigma_x, p.thermal_occupation, "flip"),
                    CollapseChannel(op.adag, p.thermal_occupation, "gain"))

    shift = EffectiveTerms(("q",), (2,), np.diag([0., gap - 2.]))
    chip = Chip([Atom(freq=2., thermal_occupation=.1, label="q")], effective_terms=[shift], approximation=Exact())
    state, messages = _checked(chip.steadystate)
    assert messages == [] and state.nullity == 1
    np.testing.assert_allclose(state.state.full(), np.diag([1/3, 2/3]), atol=1e-13, rtol=0)


@pytest.mark.validation
@pytest.mark.optional_backend
def test_dynamiqs_preserves_stationary_derivatives():
    """Concrete dynamiqs states warn and the derivative of the excited population with gain is one."""
    pytest.importorskip("dynamiqs")
    import jax

    def excited(gain):
        chip = _pumped_qubit(gain, backend="dynamiqs")
        return chip.backend.to_array(chip.steadystate(check_cold=True).state)[1, 1].real

    eager, (message,) = _messages(lambda: excited(.4))
    assert _population(message) == pytest.approx(.6, abs=1e-12)
    (value, gradient), messages = _messages(lambda: jax.jit(jax.value_and_grad(excited))(.4))
    assert messages == []
    assert value == pytest.approx(eager, abs=1e-12)
    assert gradient == pytest.approx(1., abs=1e-12)
