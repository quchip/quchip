"""Exact pulse spaces preserve the complete generator and captured state semantics."""

import numpy as np
import pytest

from quchip.algebra.array import array_kernel

from quchip import RWA, Capacitive, Chip, QuantumSequence, Resonator


def pair(*, loss=False, backend=None):
    a = Resonator(freq=0.25, levels=3, label="a", **({"T1": 20.0} if loss else {}))
    b = Resonator(freq=0.25, levels=3, label="b")
    return Chip([a, b], couplings=[Capacitive(a, b, g=0.02)], approximation=RWA(), frame="rotating", backend=backend)


@pytest.mark.parametrize(("loss", "frame"), [(False, "lab"), (True, "auto")])
def test_large_ring_never_embeds_full_operators(loss, frame, monkeypatch):
    """Twenty-four three-level devices evolve in 24 amplitudes with guarded exports."""
    from quchip.utils import memory as _memory

    # A fixed host memory keeps the export guard active on every platform.
    monkeypatch.setattr(_memory, "available_memory_bytes", lambda: 2**33)
    devices = [Resonator(freq=0.25, levels=3, label=f"r{i}", **({"T1": 20} if loss else {})) for i in range(24)]
    chip = Chip(
        devices,
        couplings=[Capacitive(a, devices[(i + 1) % 24], g=0.01) for i, a in enumerate(devices)],
        approximation=RWA(),
        frame=frame,
    )
    original_embed = array_kernel().embed

    def guarded_embed(operator, target, dims):
        assert np.prod(dims, dtype=object) < 1000, "Full tensor embedding reached the kernel."
        return original_embed(operator, target, dims)

    monkeypatch.setattr(array_kernel(), "embed", guarded_embed)
    problem = QuantumSequence(chip).build_problem(
        np.linspace(0, 2, 11), initial_state=chip.compact_state({"r0": 1}, dressed=False), dissipation=loss
    )
    assert problem.engine_result.dims == (25 if loss else 24,)
    result = QuantumSequence(chip).simulate(
        tlist=np.linspace(0, 2, 11),
        initial_state=chip.compact_state({"r0": np.array([0, 1, 0])}, dressed=False),
        dissipation=loss,
    )
    from scipy.linalg import expm

    graph = 0.25 * np.eye(24)
    for i in range(24):
        graph[i, (i + 1) % 24] = graph[(i + 1) % 24, i] = 0.01
    expected = expm(-2j * np.pi * graph * 2)[:, 0]
    # The matrix exponential is exact, and QuTiP diagonalizes this static compact generator.
    for i in range(24):
        np.testing.assert_allclose(
            result.population(f"r{i}", 1)[-1], abs(expected[i]) ** 2 * (np.exp(-2 / 20) if loss else 1), atol=2e-6
        )
    saved = result.compact_state()
    indices = [saved.space.rows[tuple(int(j == i) for j in range(24))] for i in range(24)]
    values = np.asarray(saved.values)
    density = values @ values.conj().T if values.shape[-1] == 1 else values
    # The same exact reference and propagation as the populations.
    np.testing.assert_allclose(
        density[np.ix_(indices, indices)],
        np.outer(expected, expected.conj()) * (np.exp(-2 / 20) if loss else 1),
        atol=2e-6,
    )
    with pytest.raises(MemoryError):
        _ = result.final_state
    assert result.compact_state().values.shape == ((25, 25) if loss else (24, 1))


@pytest.mark.unit
def test_jump_no_jump_product_prevents_false_vacuum_closure():
    """A jump preserving the vacuum can still move it through L dagger L."""
    from quchip.declarative import CollapseChannel

    class NonNormal(Resonator):
        _type_prefix = "non_normal"

        def dissipation(self, op, p):
            return (CollapseChannel(np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), 0.1, "mixed"),)

    q = NonNormal(freq=0.25, levels=3, label="q")
    chip = Chip([q], frame="lab")
    problem = QuantumSequence(chip).build_problem([0, 1], initial_state={})
    assert problem.engine_result.excitation_space is None
    result = chip.solve(problem)
    assert abs(chip.backend.to_array(result.final_state)[0, 1]) > 0.01


@pytest.mark.unit
def test_truncated_basis_product_keeps_paths_through_discarded_levels():
    """A product on a truncated energy basis carries the changes of its complete matrix."""
    from quchip import EigenbasisDevice, Exact
    from quchip.declarative import CouplingModel, Scalar, parameter

    class ChargeSquaredNumber(CouplingModel):
        k: Scalar = parameter(unit="GHz")

        def interaction(self, a, b, p):
            return p.k * (a.charge @ a.charge) * b.n

    # The kept block of C has adjacent elements only. Level 3 gives C @ C a 0-1 element.
    C = np.array([[0, 1, 0, 0.5], [1, 0, 1, 0.7], [0, 1, 0, 0], [0.5, 0.7, 0, 0]])
    q = EigenbasisDevice([0.0, 0.2, 0.5, 0.9], charge_operator=C, levels=3, label="q")
    r = Resonator(freq=0.3, levels=3, label="r")
    chip = Chip([q, r], [ChargeSquaredNumber(q, r, k=0.05, label="qr")], approximation=Exact(), frame="lab")
    problem = QuantumSequence(chip).build_problem([0, 1], initial_state={"q": 1, "r": 1}, dissipation=False)
    assert problem.engine_result.excitation_space is None


@pytest.mark.validation
@pytest.mark.optional_backend
def test_jitted_parameter_gradient_matches_exchange_solution():
    """Differentiation through assembly and the native compact solver matches analytic exchange."""
    pytest.importorskip("dynamiqs")
    import jax
    import jax.numpy as jnp

    chip = pair(backend="dynamiqs")
    edge = chip.couplings[0].label

    @jax.jit
    @jax.value_and_grad
    def objective(g):
        bound = chip.with_params({f"{edge}.g": g})
        result = QuantumSequence(bound).simulate(
            tlist=jnp.linspace(0, 3, 11), initial_state=bound.bare_state(a=1), dissipation=False
        )
        return result.population("b", 1)[-1]

    g = 0.02
    value, gradient = objective(jnp.asarray(g))
    # Analytic exchange. The default Dopri8 rtol of 1e-9 keeps both values far inside these bounds.
    np.testing.assert_allclose(value, np.sin(2 * np.pi * g * 3) ** 2, atol=2e-6)
    np.testing.assert_allclose(gradient, 2 * np.pi * 3 * np.sin(4 * np.pi * g * 3), atol=2e-4)


@pytest.mark.validation
@pytest.mark.optional_backend
def test_zero_thermal_occupation_keeps_the_relaxation_gradient():
    """An explicit zero occupation on an energy-basis transmon keeps dP1/dT1 at its analytic value."""
    pytest.importorskip("dynamiqs")
    import jax
    import jax.numpy as jnp

    from quchip import ChargeBasisTransmon

    def population(T1):
        # The analytic decay does not depend on the charge cutoff, so fifteen charge states keep the solve short.
        device = ChargeBasisTransmon(E_C=0.25, E_J=12.5, levels=3, num_basis=15, coupling_channel="charge",
                                     label="q", T1=T1, thermal_occupation=0.0)
        chip = Chip([device], frame="rotating", backend="dynamiqs")
        result = QuantumSequence(chip).simulate(tlist=jnp.linspace(0, 4, 9), initial_state={"q": 1})
        return result.population("q", 1)[-1]

    gradient = jax.jit(jax.grad(population))(jnp.asarray(20.0))
    # Level 1 decays only to level 0, so P1 = exp(-t/T1) and dP1/dT1 = t exp(-t/T1) / T1**2.
    # The default Dopri8 rtol of 1e-9 keeps the gradient far inside 1e-6.
    np.testing.assert_allclose(gradient, 4 / 20**2 * np.exp(-4 / 20), rtol=1e-6)


def test_native_energy_maps_preserve_local_queries_and_exports(monkeypatch):
    """A non-Fock native basis projects and lifts through captured isolated eigenvectors."""
    from quchip import ChargeBasisTransmon

    q = ChargeBasisTransmon(E_C=0.25, E_J=12, n_g=0.1, num_basis=7, basis="native", label="q")
    r = Resonator(freq=5.3, levels=3, label="r")
    chip = Chip([q, r], [Capacitive(q, r, g=0.03)], frame="lab", approximation=RWA())
    seq = QuantumSequence(chip)
    kwargs = dict(
        tlist=np.linspace(0, 0.2, 11),
        initial_state={"q": 1},
        dissipation=False,
        e_ops={"q": q.charge_coupling_operator()},
        options={"atol": 1e-11, "rtol": 1e-10},
    )
    actual = seq.simulate(**kwargs)
    assert actual.stats["excitation_reduction"]["dimension"] == 2
    monkeypatch.setattr("quchip.engine.pulse_space.plan_pulse_space",
                        lambda *a, **k: (None, "full test reference", None))
    reference = seq.simulate(**kwargs)
    # Both solves integrate at rtol 1e-10. Errors come only from integration.
    np.testing.assert_allclose(actual.population("q", 1), reference.population("q", 1), atol=2e-7)
    np.testing.assert_allclose(actual.expect("q"), reference.expect("q"), atol=2e-7)
    np.testing.assert_allclose(actual.measure("q").probabilities, reference.measure("q").probabilities, atol=2e-7)
    np.testing.assert_allclose(
        chip.backend.to_array(actual.reduced_state(0.2, "q")),
        chip.backend.to_array(reference.reduced_state(0.2, "q")),
        atol=2e-7,
    )
    np.testing.assert_allclose(
        chip.backend.to_array(actual.final_state), chip.backend.to_array(reference.final_state), atol=2e-7
    )


def test_counter_rotating_explicit_state_uses_parity_not_low_excitation_cutoff(monkeypatch):
    """Exact pair terms reach every odd sector, including three excitations from one."""
    from quchip import Exact

    chip = pair()
    chip = Chip(chip.devices, chip.couplings, approximation=Exact(), frame="lab")
    seq = QuantumSequence(chip)
    actual = seq.simulate(tlist=np.linspace(0, 3, 31), initial_state=chip.bare_state(a=1), dissipation=False)
    assert actual.stats["excitation_reduction"]["totals"] == (1, 3)
    assert np.max(actual.population("b", 2)) > 1e-5
    monkeypatch.setattr("quchip.engine.pulse_space.plan_pulse_space",
                        lambda *a, **k: (None, "full test reference", None))
    reference = seq.simulate(tlist=np.linspace(0, 3, 31), initial_state=chip.bare_state(a=1), dissipation=False)
    # QuTiP diagonalizes both static generators, so only round-off separates the routes.
    np.testing.assert_allclose(
        chip.backend.to_array(actual.final_state), chip.backend.to_array(reference.final_state), atol=2e-6
    )


def test_per_point_batch_proves_one_space_from_all_initial_states(monkeypatch):
    """Duration and initial-state points share one exact space and match the product route."""
    from quchip import DuffingTransmon, FluxDrive, Square

    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.1, anharmonicity=-0.25, levels=3, label="q1")
    chip = Chip([q0, q1], couplings=[Capacitive(q0, q1, g=0.01)], approximation=RWA(), frame="rotating")
    chip.wire(FluxDrive(q0, label="z"))
    sequence = QuantumSequence(chip)
    pulse = sequence.schedule("z", envelope=Square(duration=2.0, amplitude=0.01))
    axis = sequence.zip(
        pulse.vary("duration", [2.0, 4.0]), sequence.vary("initial_state", [{"q0": 1}, {"q0": 1, "q1": 1}])
    )
    options = {"atol": 1e-11, "rtol": 1e-10}
    batch = sequence.build_batch(axis, dissipation=False, options=options)
    assert [problem.engine_result.excitation_space.totals for problem in batch] == [(1, 2), (1, 2)]
    actual = chip.solve_many(batch, progress=False)
    monkeypatch.setattr("quchip.engine.pulse_space.plan_pulse_space",
                        lambda *a, **k: (None, "full test reference", None))
    reference = chip.solve_many(sequence.build_batch(axis, dissipation=False, options=options), progress=False)
    assert len(actual) == 2
    for compact, full in zip(actual, reference, strict=True):
        # Automatic grids can differ, but each pulse ends at the same time. Both routes integrate
        # the same equations at rtol 1e-10, so 2e-7 bounds their difference.
        assert compact.times[-1] == full.times[-1]
        for label in ("q0", "q1"):
            np.testing.assert_allclose(compact.population(label, 1)[-1], full.population(label, 1)[-1], atol=2e-7)


@pytest.mark.unit
def test_large_nonconserving_pulse_refuses_before_global_allocation(monkeypatch):
    """An ineligible large drive raises a memory error before full tensor materialization."""
    from quchip import ChargeDrive, Square
    from quchip.utils import memory as _memory

    # A fixed host memory keeps the assembly guard active on every platform.
    monkeypatch.setattr(_memory, "available_memory_bytes", lambda: 2**33)
    devices = [Resonator(freq=0.25, levels=3, label=f"r{i}") for i in range(24)]
    chip = Chip(devices)
    chip.wire(ChargeDrive(devices[0], label="xy"))
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=Square(duration=1, amplitude=0), freq=0.25)
    with pytest.raises(MemoryError, match="Product-space operator assembly"):
        sequence.build_problem([0, 1], initial_state={})


def test_large_partitioned_pulse_keeps_local_results_and_guards_joint_export(monkeypatch):
    """Independent components remain exact without allocating their full joint vacuum."""
    from quchip.utils import memory as _memory

    # A fixed host memory keeps the export guard active on every platform.
    monkeypatch.setattr(_memory, "available_memory_bytes", lambda: 2**33)
    chip = Chip([Resonator(freq=0.25, levels=3, label=f"r{i}") for i in range(24)])
    result = QuantumSequence(chip).simulate(tlist=[0, 1])
    assert len(result.components) == 24
    np.testing.assert_allclose(result.population("r0", 0), 1, atol=1e-10)
    with pytest.raises(MemoryError):
        _ = result.final_state


@pytest.mark.parametrize("full", [False, True])
def test_compact_replay_and_overlap_reject_changed_energy_bases(full, monkeypatch):
    """Saved compact coordinates cannot silently change meaning after local model edits."""
    from quchip import ChargeBasisTransmon

    def model(energy):
        q = ChargeBasisTransmon(E_C=0.25, E_J=energy, n_g=0.1, num_basis=7, basis="native", label="q")
        r = Resonator(freq=5.3, levels=3, label="r")
        return Chip([q, r], [Capacitive(q, r, g=0.03)], frame="lab", approximation=RWA())

    original, changed = model(12), model(13)
    state = original.compact_state({"q": 1})
    if full:
        monkeypatch.setattr("quchip.engine.pulse_space.plan_pulse_space",
                            lambda *a, **k: (None, "full test reference", None))
    result = QuantumSequence(original).simulate(tlist=[0, 0.01], initial_state=state, dissipation=False)
    np.testing.assert_allclose(result.overlap(state)[0], 1, atol=1e-10)
    with pytest.raises(ValueError, match="energy bases changed"):
        result.overlap(changed.compact_state({"q": 1}))
    with pytest.raises(ValueError, match="energy bases changed"):
        QuantumSequence(changed).build_problem([0, 0.01], initial_state=state, dissipation=False)


def _native_transmon_pair():
    from quchip import ChargeBasisTransmon

    q = ChargeBasisTransmon(E_C=0.25, E_J=12, n_g=0.1, num_basis=7, basis="native", label="q")
    r = Resonator(freq=5.3, levels=3, label="r")
    return Chip([q, r], [Capacitive(q, r, g=0.03)], frame="lab", approximation=RWA())


@pytest.mark.unit
@pytest.mark.parametrize("kind, lifts", [("ket", 0), ("density", 0), ("rotated", 11)])
def test_populations_of_a_compact_history_lift_a_state_only_in_a_rotated_basis(monkeypatch, kind, lifts):
    """Where the energy and the solver labels coincide, the population dictionary reads the saved diagonals."""
    from quchip.engine.pulse_space import PulseSpace

    loss = kind == "density"
    chip = _native_transmon_pair() if kind == "rotated" else pair(loss=loss)
    start = {"q": 1} if kind == "rotated" else chip.compact_state({"a": 1}, dressed=False)
    result = QuantumSequence(chip).simulate(tlist=np.linspace(0, 0.2 if kind == "rotated" else 20, 11),
                                            initial_state=start, dissipation=loss)
    assert result.stats["excitation_reduction"]["dimension"] == (3 if loss else 2)
    calls = []
    lift = PulseSpace.lift
    monkeypatch.setattr(PulseSpace, "lift", lambda *args: calls.append(1) or lift(*args))
    populations = result.populations
    assert len(calls) == lifts
    states = np.stack([np.asarray(chip.backend.to_array(state)) for state in result.states])
    expected = np.abs(states[..., 0]) ** 2 if states.shape[-1] == 1 else np.real(np.diagonal(states, axis1=1, axis2=2))
    assert list(populations) == [(i, j) for i in range(chip.dims[0]) for j in range(chip.dims[1])]
    np.testing.assert_allclose(np.stack(list(populations.values()), axis=1), expected, rtol=1e-14, atol=1e-18)
