"""An excitation cutoff keeps P H P and P L P on the product labels with N <= K."""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from quchip import (
    RWA,
    Capacitive,
    ChargeDrive,
    Chip,
    DuffingTransmon,
    Exact,
    ExcitationCutoff,
    Gaussian,
    PortNetwork,
    QuantumSequence,
    Resonator,
    check_truncation,
    with_truncation,
)


def ladder(levels):
    """Return a truncated harmonic lowering operator."""
    return np.diag(np.sqrt(np.arange(1, levels)), 1)


def retained(dims, max_total):
    """Return the product labels with N <= max_total and their row-major product indices."""
    levels = np.array(np.unravel_index(np.arange(int(np.prod(dims))), dims)).T
    keep = np.flatnonzero(levels.sum(axis=1) <= max_total)
    return [tuple(int(n) for n in row) for row in levels[keep]], keep


def assigned(matrix, labels, label):
    """Return the eigenpair with the largest weight on ``label``, with a real nonnegative overlap."""
    values, vectors = np.linalg.eigh(matrix)
    row = labels.index(label)
    column = int(np.argmax(np.abs(vectors[row]) ** 2))
    vector = vectors[:, column]
    return values[column], vector * np.conj(vector[row]) / abs(vector[row])


def pair(*, loss=False, **options):
    """Return a transmon and a resonator with a counter-rotating charge coupling and one drive."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=4, label="q",
                        **({"T1": 400.0, "thermal_occupation": 0.05} if loss else {}))
    r = Resonator(freq=7.0, levels=5, label="r", **({"T1": 150.0} if loss else {}))
    chip = Chip([q, r], [Capacitive(q, r, g=0.1, label="qr")], approximation=Exact(), **options)
    chip.wire(ChargeDrive(q, label="xy"))
    return chip


def pair_matrices():
    """Return the independent lab-frame Hamiltonian of ``pair`` in GHz and the transmon charge operator."""
    b, a = np.kron(ladder(4), np.eye(5)), np.kron(np.eye(4), ladder(5))
    nq, nr = b.T @ b, a.T @ a
    charge_q, charge_r = 1j * (b.T - b), 1j * (a.T - a)
    hamiltonian = 5.0 * nq - 0.125 * nq @ (nq - np.eye(20)) + 7.0 * nr + 0.1 * charge_q @ charge_r
    return hamiltonian, charge_q


def tolerances(backend):
    """Return tight integrator options for ``backend``."""
    if backend == "dynamiqs":
        import dynamiqs as dq

        return {"method": dq.method.Tsit5(rtol=1e-10, atol=1e-12)}
    return {"atol": 1e-12, "rtol": 1e-10}


def schedule(chip):
    """Return a sequence with one Gaussian pulse near the transmon frequency."""
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=Gaussian(duration=16.0, sigmas=3.0, amplitude=0.06), freq=4.99)
    return sequence


def lindblad_reference(problem, keep, rho0, tlist):
    """Integrate the sliced product-space generator of ``problem`` with an independent integrator."""
    engine = problem.engine_result
    window = np.ix_(keep, keep)
    static = sum(term.coefficient * term.operator.to_dense() for term in engine.static_terms)[window]
    dynamic = [(term.operator.to_dense()[window], term.time_dependence.signal) for term in engine.dynamic_terms]
    jumps = [(1 if term.phase is None else np.exp(1j * term.phase)) * np.sqrt(term.rate)
             * term.operator.to_dense()[window] for term in engine.collapse_terms]
    size = keep.size
    decay = sum(jump.conj().T @ jump for jump in jumps)

    def rhs(t, y):
        rho = y.reshape(size, size)
        h = static + sum(np.asarray(signal.evaluate(t, xp=np)) * op for op, signal in dynamic)
        out = -1j * (h @ rho - rho @ h) - 0.5 * (decay @ rho + rho @ decay)
        for jump in jumps:
            out += jump @ rho @ jump.conj().T
        return out.reshape(-1)

    # The comparison bound is 1e-5, far above this integration error.
    solution = solve_ivp(rhs, (tlist[0], tlist[-1]), rho0.reshape(-1), t_eval=tlist, rtol=1e-8, atol=1e-10,
                         method="DOP853")
    return [solution.y[:, index].reshape(size, size) for index in range(len(tlist))]


@pytest.mark.unit
def test_policy_validates_and_survives_copies_rebinding_and_serialization():
    """The policy rejects invalid budgets and stays on every chip derived from a limited chip."""
    for value in (0, -1, True, 1.5, "2"):
        with pytest.raises(ValueError, match="positive integer"):
            ExcitationCutoff(value)
    policy = ExcitationCutoff(np.int64(2))
    assert type(policy.max_total) is int and ExcitationCutoff.from_dict(policy.to_dict()) == policy
    chip = pair()
    limited = chip.with_space(policy)
    assert chip.space is None and limited.space == policy and limited.with_space(None).space is None
    for derived in (limited.clone(), limited.with_params({"qr.g": 0.05}), Chip.from_dict(limited.to_dict())):
        assert derived.space == policy
    assert Chip.from_dict(chip.to_dict()).space is None
    assert "space=ExcitationCutoff(max_total=2)" in repr(limited)
    with pytest.raises(TypeError, match="space must be"):
        chip.with_space(2)


@pytest.mark.unit
def test_labels_and_states_outside_the_cutoff_raise():
    """quchip never projects or renormalizes support above the cutoff."""
    chip = pair().with_space(ExcitationCutoff(1))
    for query in (lambda: chip.energy({"q": 1, "r": 1}), chip.kerr_matrix, lambda: chip.compact_state({"q": 2})):
        with pytest.raises(ValueError, match="outside the excitation cutoff"):
            query()
    with pytest.raises(ValueError, match="not available under an excitation cutoff"):
        chip.dress()
    sequence = QuantumSequence(chip)
    for state in ({"q": 1, "r": 1}, chip.with_space(None).bare_state({"r": 2})):
        with pytest.raises(ValueError, match="outside the excitation cutoff"):
            sequence.simulate(tlist=[0.0, 1.0], initial_state=state)


def test_driven_dissipative_solve_matches_a_sliced_lindblad_reference():
    """A pulse with loss and heating evolves P H(t) P with jumps P L P, and the boundary population is reported."""
    chip = pair(loss=True, frame={"q": 5.0, "r": 7.0})
    limited = chip.with_space(ExcitationCutoff(3))
    tlist = np.linspace(0.0, 16.0, 33)
    problem = schedule(limited).build_problem(tlist, solver="mesolve", options=tolerances("qutip"))
    result = limited.solve(problem)
    stats = result.stats["excitation_reduction"]
    assert (stats["cutoff"], stats["cutoff_dimension"]) == (3, 10)
    # The reference integrates quchip's own product-space terms, so it checks the projection and the
    # integration, not the drive and rate conventions.
    reference_problem = schedule(chip).build_problem(tlist, solver="mesolve", initial_state={"q": 0})
    labels, keep = retained((4, 5), 3)
    hamiltonian, _ = pair_matrices()
    # The default state is the vacuum-assigned eigenvector of the truncated lab-frame static model.
    vacuum = assigned(hamiltonian[np.ix_(keep, keep)], labels, (0, 0))[1]
    references = lindblad_reference(reference_problem, keep, np.outer(vacuum, vacuum.conj()), tlist)
    space = result._excitation_space
    order = [space.rows[label] for label in labels]
    boundary = [index for index, label in enumerate(labels) if sum(label) in stats["boundary"]]
    sampled = []
    for time, reference in zip(tlist, references):
        state = np.asarray(result.compact_state(time).values)
        rho = (state @ state.conj().T if state.shape[1] == 1 else state)[np.ix_(order, order)]
        # QuTiP interpolates the windowed envelope linearly at 40 samples per ns. The 2e-6 difference falls
        # with the square of that spacing and is the same without a cutoff.
        np.testing.assert_allclose(rho, reference, atol=1e-5)
        assert np.trace(rho).real == pytest.approx(1, abs=1e-8)
        assert np.linalg.eigvalsh(rho).min() > -1e-9
        sampled.append(np.trace(rho[np.ix_(boundary, boundary)]).real)
    observed = check_truncation(result, threshold=1.0)[ExcitationCutoff(3)]
    assert float(observed) == pytest.approx(max(sampled), abs=1e-10)
    # The solver can sample the cutoff projector without saving the trajectory.
    monitored = limited.solve(with_truncation(replace(problem, states="none")))
    assert max(sampled) > .01
    streamed = check_truncation(monitored, threshold=1.0)[ExcitationCutoff(3)]
    assert float(streamed) == pytest.approx(max(sampled), abs=1e-10)
    with pytest.warns(UserWarning, match="not an error bound"):
        check_truncation(result, threshold=0.0)


def test_raising_ports_keep_the_exchange_through_a_label_above_the_cutoff():
    """P H_gen P keeps the |01> to |10> element of raising ports, which passes through |11>."""
    u, d = Resonator(freq=6.0, levels=2, label="u"), Resonator(freq=6.0, levels=2, label="d")
    network = PortNetwork(label="line")
    rate = 0.05
    first = network.port("pu", target=u, rate=rate, operator="a_dag")
    second = network.port("pd", target=d, rate=rate, operator="a_dag")
    network.cascade(first, second)
    network.expose("out", input=first.input, output=second.output)
    chip = Chip([u, d], port_network=network, space=ExcitationCutoff(1), frame="lab")
    tlist = np.linspace(0.0, 40.0, 41)
    result = QuantumSequence(chip).simulate(tlist=tlist, initial_state=chip.compact_state({"d": 1}, dressed=False),
                                            dissipation=False, options=tolerances("qutip"))
    np.testing.assert_allclose(result.population("u", 1), np.sin(rate * tlist / 2) ** 2, atol=1e-6)


def test_global_budget_couples_uncoupled_driven_devices():
    """At K = 1 two driven, uncoupled qubits form one V system, so the solve stays joint."""
    devices = [DuffingTransmon(freq=5.0 + 0.3 * i, anharmonicity=-0.25, levels=2, label=f"q{i}") for i in range(2)]
    chip = Chip(devices, approximation=RWA(), frame="rotating")
    chip.wire(*(ChargeDrive(device, label=f"xy{device.label[1]}") for device in devices))

    def excited(target):
        sequence = QuantumSequence(target)
        for device in devices:
            sequence.schedule(f"xy{device.label[1]}", envelope=Gaussian(duration=20.0, sigmas=3.0, amplitude=0.03),
                              freq=device.freq)
        result = sequence.simulate(tlist=[0.0, 20.0], options=tolerances("qutip"))
        return float(np.real(result.population("q0", 1)[-1]))

    # Each qubit alone turns by theta, so P = sin^2(theta / 2). The bright state turns by sqrt(2) theta.
    theta = 2 * math.asin(math.sqrt(excited(chip)))
    assert excited(chip.with_space(ExcitationCutoff(1))) == pytest.approx(math.sin(theta / math.sqrt(2)) ** 2 / 2,
                                                                          abs=1e-7)
    with pytest.raises(ValueError, match="partition"):
        chip.with_space(ExcitationCutoff(1)).partition()


def _ring(approximation):
    """Return eight qubits, eight couplers, and eight readout resonators coupled in a ring."""
    qubits = [DuffingTransmon(freq=4.8 + 0.07 * i, anharmonicity=-0.22, levels=3, label=f"q{i}") for i in range(8)]
    couplers = [DuffingTransmon(freq=6.1 + 0.05 * i, anharmonicity=-0.12, levels=3, label=f"c{i}")
                for i in range(8)]
    readouts = [Resonator(freq=7.0 + 0.04 * i, levels=3, label=f"r{i}") for i in range(8)]
    couplings = []
    for i in range(8):
        couplings += [Capacitive(qubits[i], couplers[i], g=0.08), Capacitive(couplers[i], qubits[(i + 1) % 8], g=0.08),
                      Capacitive(qubits[i], readouts[i], g=0.06)]
    return Chip(qubits + couplers + readouts, couplings, approximation=approximation)


def test_state_of_a_large_cutoff_chip_raises_before_the_product_vector():
    """chip.state() of the 24-device ring needs a 3**24 product vector, so the memory check raises first."""
    chip = _ring(Exact()).with_space(ExcitationCutoff(3))
    with pytest.raises(MemoryError, match=r"Product-space state.*compact_state"):
        chip.state({"q0": 0})


@pytest.mark.e2e
@pytest.mark.optional_backend
@pytest.mark.parametrize("cutoff", [None, 1])
def test_compact_frame_and_jump_operators_keep_the_solver_memory_check(monkeypatch, cutoff):
    """The bare, frame and decay operators each need a guarded dense allocation on dynamiqs."""
    pytest.importorskip("dynamiqs")
    from quchip.utils import memory

    def model():
        r = Resonator(freq=6.0, levels=4, T1=20.0, label="r")
        chip = Chip([r], frame="rotating", backend="dynamiqs")
        if cutoff is not None:
            chip = chip.with_space(ExcitationCutoff(cutoff))
        return QuantumSequence(chip).build_problem([0.0, 1.0], initial_state={"r": 1}).engine_result

    result = model()
    assert result.dims == (2,)
    (jump,) = result.collapse_terms
    assert jump.operator.layout == "dense"
    np.testing.assert_array_equal(jump.operator.to_dense(), [[0.0, 1.0], [0.0, 0.0]])

    require = memory.require_memory
    sizes = []

    def limit_jump(required, *, task, remedy):
        if task.startswith("A dense compact operator"):
            sizes.append(required)
            if len(sizes) == 3:
                monkeypatch.setattr(memory, "available_memory_bytes", lambda: required - 1)
        require(required, task=task, remedy=remedy)

    monkeypatch.setattr(memory, "require_memory", limit_jump)
    with pytest.raises(MemoryError, match="dense compact operator"):
        model()
    assert sizes == [2 * 2**2 * 16] * 3
