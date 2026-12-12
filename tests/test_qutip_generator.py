"""QuTiP generators under near-degeneracy and changes of the time scale."""

from dataclasses import replace
import pickle

import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import expm

from quchip import Chip, CollapseChannel, Exact, PortNetwork, QuantumSequence, Resonator
from quchip.declarative import DeviceModel
from quchip.dynamics.problems import SolveBatch
from quchip.dynamics.solve import solve_problem


def _ladder(split):
    class Ladder(DeviceModel):
        def local_hamiltonian(self, op, p):
            return .375 * op.n

        def dissipation(self, op, p):
            jump = np.diag([1., np.sqrt(1 + split)], 1)
            return (CollapseChannel(jump, .31, "loss"),)

    return QuantumSequence(Chip([Ladder(label="q", levels=3)], frame="lab", backend="qutip"))


@pytest.mark.parametrize("split", [0., 1e-12, 1e-6, 1.])
def test_equal_rate_decay_has_a_jordan_block(split):
    """After 2 → 1 → 0 at equal rates the middle population is γt exp(−γt)."""
    import qutip

    seq = _ladder(split)
    t = [.13, .81]
    u = .31 * (t[1] - t[0])
    p2 = np.exp(-(1+split)*u)
    p1 = (1+split)*np.exp(-u)*(-np.expm1(-split*u)/split if split else u)
    expected = np.diag([1-p1-p2, p1, p2])
    initial = qutip.basis(3, 2)
    problem = seq.build_problem(t, initial_state=initial)
    backend = problem.backend
    result = solve_problem(problem)
    assert result.stats["options"]["method"] == ("vern9" if split < 1e-7 else "diag")
    # At a relative split of 1e−6, inversion loses about six of the sixteen digits.
    np.testing.assert_allclose(result.dm_at(t[-1]).full(), expected, rtol=0, atol=2e-9)
    batch = SolveBatch(chip=problem.chip, problems=(problem, replace(problem, initial_state=qutip.ket2dm(initial))))
    for item in backend.solve_batch(batch, progress=False, max_workers=1):
        np.testing.assert_allclose(item.final_state.full(), expected, rtol=0, atol=2e-9)
    for columns in (None, np.eye(9)[:, -1:]):
        channel = seq.propagator(t, columns=columns)
        np.testing.assert_allclose(channel.matrix[:, -1], expected.ravel(), rtol=0, atol=2e-9)
    explicit = replace(problem, options={"method": "diag"})
    if split < 1e-7:
        with pytest.raises(ValueError, match="diag.*eigenbasis"):
            solve_problem(explicit)
        with pytest.raises(ValueError, match="diag.*eigenbasis"):
            seq.propagator(t, options=explicit.options)
    else:
        assert solve_problem(explicit).stats["options"]["method"] == "diag"


@pytest.mark.parametrize("failure", ["inverse", "unavailable"])
def test_unsafe_diagonalization_cannot_bypass_the_condition_check(monkeypatch, failure):
    from qutip.solver.integrator import IntegratorDiag

    original = IntegratorDiag.__init__

    def broken(self, system, options):
        if failure == "inverse":
            raise np.linalg.LinAlgError("singular")
        original(self, system, options)
        self.U = self.Uinv = None

    monkeypatch.setattr(IntegratorDiag, "__init__", broken)
    seq = _ladder(0.)
    p = seq.build_problem([0., 1.], initial_state={"q": 2})
    assert solve_problem(p).stats["options"]["method"] == "vern9"
    with pytest.raises(ValueError, match="diag.*eigenbasis"):
        solve_problem(replace(p, options={"method": "diag"}))


def _series(scale):
    """Two radiators coupled by a one-way phase shift, in native coordinates."""
    q = Resonator(freq=.375*scale, levels=2, label="q")
    r = Resonator(freq=.614*scale, levels=2, label="r")
    line = PortNetwork()
    a = line.port("a", target=q, rate=.31*scale, phase=.23)
    b = line.port("b", target=r, rate=.173*scale, phase=-.47)
    line.cascade(a, line.phase_shift("delay", phase=.919), b)
    line.expose("feed", input=a.input, output=b.output)
    chip = Chip([q, r], basis="native", frame="lab", approximation=Exact(), port_network=line, backend="qutip")
    lowering = np.diag([1.], 1)
    left, right = np.kron(lowering, np.eye(2)), np.kron(np.eye(2), lowering)
    u = np.sqrt(.31) * np.exp(1j*(.23+.919)) * left
    v = np.sqrt(.173) * np.exp(-.47j) * right
    h = 2*np.pi*(.375*left.T@left + .614*right.T@right) + (v.conj().T@u - u.conj().T@v)/(2j)
    c = u + v
    return QuantumSequence(chip), h, c, -1j*h - .5*c.conj().T@c


@pytest.mark.parametrize("scale", [1., 1e-12, 1e-15])
def test_small_cascade_preserves_the_lab_generator_and_map(scale):
    import qutip

    seq, h, c, drift = _series(scale)
    generator = np.kron(np.eye(4), drift) + np.kron(drift.conj(), np.eye(4)) + np.kron(c.conj(), c)
    expected = expm(.68 * generator)
    times = np.array([.13, .81]) / scale
    options = {"method": "dop853", "first_step": .001/scale, "atol": 1e-13, "rtol": 1e-11}
    prop = seq.propagator(times, options=options)
    backend, model = prop._problem.backend, prop._problem.engine_result
    operator = backend.prepare_hamiltonian(model).rhs
    assert isinstance(operator.data, qutip.data.CSR)
    np.testing.assert_allclose(operator.full()/scale, h, rtol=1e-14, atol=0)
    stationary = backend._stationary_liouvillian(model)
    assert isinstance(stationary.data, qutip.data.CSR)
    np.testing.assert_allclose(stationary.full()/scale, generator, rtol=0, atol=2e-15)
    np.testing.assert_allclose(prop.matrix, expected, rtol=0, atol=5e-11)
    # A transition operator also checks right multiplication in matrix form.
    rho = qutip.Qobj(np.eye(16)[:, 1].reshape(4, 4, order="F"), dims=operator.dims)
    for matrix_form in (False, True):
        raw = backend.mesolve(operator, rho, times, c_ops=backend._collapse_operators(model),
                              options={**options, "matrix_form": matrix_form, "normalize_output": False})
        np.testing.assert_allclose(raw.final_state.full().ravel(order="F"), expected[:, 1], rtol=0, atol=5e-11)


def test_constant_no_jump_evolution_includes_the_small_loss():
    import qutip

    scale = 1e-15
    seq, _, c, drift = _series(scale)
    initial = np.array([0., 1., 1j, 2.]) / np.sqrt(6)
    times = np.array([.13, .81]) / scale
    problem = seq.build_problem(times, solver="mcsolve", initial_state=qutip.Qobj(initial, dims=[[2, 2], [1, 1]]),
                                run_args={"ntraj": 4, "seeds": 42}, states="final",
                                options={"method": "diag", "keep_runs_results": True, "progress_bar": ""})
    result = solve_problem(problem).native
    for clicks, final in zip(result.col_times, result.runs_final_states, strict=True):
        y, last = initial, .13
        for time in clicks:
            y = c @ expm(drift * (time*scale-last)) @ y
            last = time * scale
        y = expm(drift * (.81-last)) @ y
        y /= np.linalg.norm(y)
        np.testing.assert_allclose(qutip.ket2dm(final).full(), np.outer(y, y.conj()), rtol=0, atol=3e-14)


@pytest.mark.unit
def test_sparse_jump_owns_its_data_and_preserves_a_weak_rate():
    import qutip
    from quchip.backend.qutip import _trajectory_jump

    values = np.diag([1., 1j*1e-14], 1)
    original = qutip.Qobj(sparse.csr_matrix(values))
    jump = _trajectory_jump(original)
    duplicate = jump.copy()
    duplicate.data_as(copy=False).data[:] = 0.
    for item in (original, jump, pickle.loads(pickle.dumps(jump))):
        np.testing.assert_array_equal(item.full(), values)
    for item in (jump, pickle.loads(pickle.dumps(jump))):
        product = item.dag() @ item
        assert isinstance(product.data, qutip.data.CSR)
        np.testing.assert_allclose(product.full(), values.conj().T @ values, rtol=1e-15, atol=0)


@pytest.mark.unit
def test_sme_retains_cross_terms_of_a_weak_transition_beside_an_ordinary_one():
    import qutip
    from quchip.backend.qutip import _diffusive_factors

    c = np.diag([1j*1e-14, 1.], 1)
    jump = qutip.Qobj(sparse.csr_matrix(c))
    h, (factor,) = pickle.loads(pickle.dumps(_diffusive_factors(qutip.num(3), [jump])))
    assert isinstance(factor(0).data, qutip.data.CSR)
    np.testing.assert_array_equal(factor(0).full(), c)
    np.testing.assert_array_equal(jump.full(), c)
    for heterodyne in (False, True):
        system = qutip.SMESolver(h, [factor], heterodyne).rhs({})
        for source, target, value in ((4, 0, 1e-28), (7, 3, 1j*1e-14)):
            state = qutip.Qobj(np.eye(9)[:, source], dtype="Dense")
            action = system.drift(.13, state.data).to_array()
            np.testing.assert_allclose(action[target, 0], value, rtol=1e-14, atol=0)
    extreme = qutip.Qobj(sparse.csr_matrix(np.diag([1e-200, 1e100], 1)))
    with pytest.raises(ValueError, match="overflow"):
        _diffusive_factors(qutip.num(3), [extreme])


@pytest.mark.unit
def test_selected_columns_need_the_generator_and_their_own_output(monkeypatch):
    from quchip.backend.qutip import _superoperator_peak_bytes
    from quchip.utils import memory

    q = Resonator(freq=.375, levels=16, T1=20., label="q")
    seq = QuantumSequence(Chip([q], frame="lab", backend="qutip"))
    problem = seq.build_problem([0., .68], initial_state={"q": 15})
    backend, model = problem.backend, problem.engine_result
    peak = _superoperator_peak_bytes(backend.prepare_hamiltonian(model).rhs, backend._collapse_operators(model))
    vacuum = np.eye(256, 1)
    assert vacuum.nbytes < peak < 16*256**2
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: peak-1)
    with pytest.raises(MemoryError, match="generator"):
        backend.solve_propagator(problem, vacuum)
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: peak)
    np.testing.assert_array_equal(backend.solve_propagator(problem, vacuum), vacuum)
    with pytest.raises(MemoryError, match="output"):
        backend.solve_propagator(problem)
    with pytest.raises(MemoryError, match="diagonalized"):
        backend.solve_propagator(replace(problem, options={"method": "diag"}), vacuum)


@pytest.mark.parametrize("scale", [1., 1e-12, 1e-16])
def test_a_slow_drive_retains_the_static_dissipator(monkeypatch, scale):
    """Time dilation keeps the laboratory map fixed, including all coherences."""
    import qutip
    from scipy.integrate import solve_ivp

    from quchip import ChargeDrive, FockDevice, Square

    class Atom(FockDevice):
        def local_hamiltonian(self, op, p):
            return scale * (.421 * op.n - .176 * op.sigma_x + .081 * op.sigma_y)

        def dissipation(self, op, p):
            return (CollapseChannel(op.a + .39j * op.adag - .16 * op.n, .33 * scale, "mixed"),)

    a = np.diag([1.], 1)
    n, x, y = a.T @ a, a + a.T, 1j * (a.T - a)
    c = np.sqrt(.33) * (a + .39j * a.T - .16 * n)

    def equation(u, value):
        drive = .144 * np.cos(2*np.pi*.731*u + .22)
        h = 2*np.pi * (.421 * n - .176 * x + (.081 + drive) * y)
        drift = -1j*h - .5*c.conj().T@c
        generator = np.kron(np.eye(2), drift) + np.kron(drift.conj(), np.eye(2)) + np.kron(c.conj(), c)
        return (generator @ value.reshape(4, 4)).ravel()

    interval = np.array([.137, .913])
    ref = solve_ivp(equation, interval, np.eye(4, dtype=complex).ravel(), method="DOP853", rtol=5e-14, atol=5e-15)
    expected = ref.y[:, -1].reshape(4, 4)
    linspace = np.linspace

    def bounded(start, stop, num=50, *args, **kwargs):
        assert num <= 50_000
        return linspace(start, stop, num, *args, **kwargs)

    monkeypatch.setattr(np, "linspace", bounded)
    q = Atom(label="q", levels=2)
    chip = Chip([q], basis="native", frame="lab", approximation=Exact(), backend="qutip")
    line = ChargeDrive(q, label="drive")
    chip.wire(line)
    seq = QuantumSequence(chip)
    seq.schedule(line, envelope=Square(duration=1.03/scale, amplitude=.144*scale), freq=.731*scale, phase=-.22)
    times = interval/scale
    options = dict(method="dop853", atol=1e-13, rtol=1e-11, nsteps=3000, first_step=.001/scale, max_step=.04/scale)
    for columns in (None, np.eye(4)[:, [1, 3]]):
        result = seq.propagator(times, columns=columns, options=options)
        target = expected if columns is None else expected @ columns
        np.testing.assert_allclose(result.matrix, target, atol=5e-11, rtol=0)

    state = qutip.Qobj(np.array([[.4, .3j], [-.3j, .6]]))
    for matrix in (False, True):
        problem = seq.build_problem(times, initial_state=state, options=dict(options, matrix_form=matrix))
        observed = solve_problem(problem).dm_at(times[-1], frame="lab").full()
        np.testing.assert_allclose(observed.ravel(order="F"), expected @ state.full().ravel(order="F"),
                                   atol=5e-11, rtol=0)


@pytest.mark.unit
@pytest.mark.parametrize("callable_operator", [False, True])
def test_unpaired_hamiltonian_lifts_the_adjoint_on_the_right(monkeypatch, callable_operator):
    """A native, one-sided drive needs both Hρ and ρH†, and a separate sparse loss term."""
    import qutip

    from quchip.backend import qutip as backend

    monkeypatch.setattr(backend, "_PACKED_STATE_MIN_DIMENSION", 2)
    scale = 1e-16
    h = np.array([[.23, .17-.31j], [0., .35]])
    c = np.array([[0., 1.], [.26j, .41]]) * np.sqrt(.57)
    matrix = qutip.Qobj(sparse.csr_matrix(scale*h))
    jump = qutip.Qobj(sparse.csr_matrix(np.sqrt(scale)*c))
    terms = (lambda t: matrix) if callable_operator else [matrix, lambda t: 1.]
    rhs = qutip.QobjEvo(terms, compress=False)
    if callable_operator:
        assert backend._superoperator_peak_bytes(rhs, [jump]) == 6 * 16 * 2**4
    state = qutip.ket2dm(qutip.basis(2, 1))
    drift = -1j*h - .5*c.conj().T@c
    generator = np.kron(np.eye(2), drift) + np.kron(drift.conj(), np.eye(2)) + np.kron(c.conj(), c)
    expected = expm(.68 * generator)[:, -1]
    options = dict(method="dop853", atol=1e-13, rtol=1e-11, normalize_output=False, first_step=.001/scale)
    result = backend.QuTiPBackend().mesolve(rhs, state, np.array([.13, .81])/scale, c_ops=[jump], options=options)
    np.testing.assert_allclose(result.final_state.full().ravel(order="F"), expected, atol=5e-11, rtol=0)
    np.testing.assert_array_equal(matrix.full(), scale*h)
    np.testing.assert_array_equal(jump.full(), np.sqrt(scale)*c)
