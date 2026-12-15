"""Native method and storage parity across status-bearing batch integration."""


import numpy as np
import pytest

from quchip import Chip, DuffingTransmon, QuantumSequence
from quchip.backend import BatchSolveError
from quchip.dynamics.problems import SolveBatch


@pytest.mark.unit
def test_batch_error_keeps_the_input_after_grad_unwinds():
    import jax
    import jax.numpy as jnp

    def failed(angle):
        ket = jnp.array([jnp.cos(angle), 1j * jnp.sin(angle)])
        raise BatchSolveError(2, "step limit", {"initial_state": ket, "angle": angle})

    with pytest.raises(BatchSolveError) as exc:
        jax.grad(failed)(np.pi / 4)
    assert exc.value.parameters["angle"] == pytest.approx(np.pi / 4)
    np.testing.assert_allclose(exc.value.parameters["initial_state"], np.array([1, 1j]) / np.sqrt(2))


def test_stationary_kets_do_not_dilute_the_phase_error_of_one_fast_ket():
    import dynamiqs as dq

    q = DuffingTransmon(freq=3.83, anharmonicity=-0.25, levels=2, label="q")
    seq = QuantumSequence(Chip([q], backend="dynamiqs", frame="lab"))
    fast = 11
    inputs = [{"q": int(i == fast)} for i in range(16)]
    axis = seq.vary("initial_state", inputs)
    times = np.array([0., 0.84, 1.92])
    kwargs = dict(tlist=times, states="all", e_ops={"q": q.number_operator()}, dissipation=False)
    options = {"method": dq.method.Dopri8(rtol=1e-9, atol=1e-11)}
    batch = seq.simulate_batch(axis, progress=False, options=options, **kwargs)
    single = seq.simulate(initial_state=inputs[fast], partition=False, options=options, **kwargs)
    expected = np.exp(-2j * np.pi * 3.83 * times)
    actual = [state.to_jax()[1, 0] for state in batch.results[fast].states]
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-7)
    # A single RMS over all 16 kets would relax this ket's tolerance fourfold.
    isolated = single.final_state.to_jax()[1, 0]
    assert abs(actual[-1] - isolated) < 2e-10 + 0.2 * abs(isolated - expected[-1])
    np.testing.assert_allclose(batch.expect("q", reduce="last"), np.arange(16) == fast, atol=1e-7)

    # Allow stationary kets to cross the interval even from a 1e-6 ns initial step.
    limited = {"method": dq.method.Dopri8(rtol=1e-9, atol=1e-11, max_steps=16)}
    with pytest.raises(BatchSolveError) as exc:
        seq.simulate_batch(axis, progress=False, options=limited, **kwargs)
    assert exc.value.index == fast


@pytest.mark.validation
def test_traced_initial_labels_preserve_the_excited_state_phase_gradient():
    import jax

    def amplitude(freq):
        q = DuffingTransmon(freq=freq, anharmonicity=-0.25, levels=2, label="q")
        r = DuffingTransmon(freq=1.7, anharmonicity=-0.22, levels=2, label="r")
        chip = Chip([q, r], frame="lab", backend="dynamiqs")
        chip.set_state_order(q, r)
        seq = QuantumSequence(chip)
        axis = seq.vary("initial_state", [{}, "eg", {q: 0, "r": 1}])
        batch = seq.simulate_batch(axis, tlist=[0., 0.25], states="final", progress=False)
        return batch.results[1].final_state.to_jax()[2, 0].real

    # d cos(2π f t)/df at 1 GHz and 0.25 ns.
    assert jax.jit(jax.grad(amplitude))(1.) == pytest.approx(-np.pi / 2, abs=1e-7)


@pytest.mark.validation
@pytest.mark.parametrize("gradient_name", ["Direct", "Forward"])
def test_native_gradient_modes_keep_decay_derivative(gradient_name):
    import dynamiqs as dq
    import jax
    import jax.numpy as jnp
    from quchip.dynamics.solve import solve_batch
    gradient = getattr(dq.gradient, gradient_name)()

    def objective(t1):
        q = DuffingTransmon(freq=5.0, anharmonicity=-0.2, levels=2, T1=t1, label="q")
        chip = Chip([q], backend="dynamiqs", frame="rotating")
        problem = QuantumSequence(chip).build_problem([0.0, 0.1, 1.0], initial_state={"q": 1},
            e_ops={"q": q.number_operator()}, states="none", options={"gradient": gradient})
        results = solve_batch(SolveBatch(chip=chip, problems=(problem, problem)),
                              progress=False)
        return jnp.real(results.expect("q", reduce="last").sum())

    derivative = jax.jacfwd(objective) if gradient_name == "Forward" else jax.grad(objective)
    assert jax.jit(derivative)(jnp.asarray(10.0)) == pytest.approx(0.02 * np.exp(-0.1), abs=2e-7)


@pytest.mark.parametrize("batched", [False, True])
def test_expm_rejects_nonfinite_native_output(batched):
    import dynamiqs as dq
    from quchip.dynamics.solve import solve_batch, solve_problem
    problems = []
    for frequency in (5.0, 1e8):
        q = DuffingTransmon(freq=frequency, anharmonicity=-0.2, levels=2, label="q")
        chip = Chip([q], backend="dynamiqs", frame="lab")
        problems.append(QuantumSequence(chip).build_problem([0.0, 1.0], initial_state={"q": 1},
            states="none", options={"method": dq.method.Expm()}))
    with pytest.raises(RuntimeError, match="Nonfinite"):
        if batched:
            solve_batch(SolveBatch(chip=problems[0].chip, problems=tuple(problems)),
                         progress=False)
        else:
            solve_problem(problems[1])
