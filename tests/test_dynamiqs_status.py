"""Native method and storage parity across status-bearing batch integration."""


import numpy as np
import pytest

from quchip import Chip, DuffingTransmon, QuantumSequence
from quchip.dynamics.problems import SolveBatch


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
