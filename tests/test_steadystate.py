"""Stationary Lindblad solves through the public chip API."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from quchip import Chip, Resonator, Sweep


@pytest.mark.validation
def test_requested_stationary_diagnostic_keeps_native_gradient():
    import jax
    import jax.numpy as jnp

    @jax.jit
    @jax.value_and_grad
    def minimum(occupation):
        mode = Resonator(freq=6.0, levels=2, T1=20.0,
                         thermal_occupation=occupation, label="r")
        return Chip([mode], frame="rotating", backend="dynamiqs").steadystate().minimum_eigenvalue

    value, derivative = minimum(jnp.asarray(0.1))
    assert value == pytest.approx(1 / 12, abs=1e-10)
    assert derivative == pytest.approx(1 / 1.2**2, abs=1e-10)


@pytest.mark.optional_backend
def test_dynamiqs_traced_nonunique_solve_returns_invalid_state() -> None:
    """A traced non-unique solve cannot silently expose an arbitrary density matrix."""
    pytest.importorskip("dynamiqs")
    import jax
    import jax.numpy as jnp

    mode = Resonator(freq=6.0, levels=2, label="r", T2=10.0)
    chip = Chip([mode], frame="rotating", backend="dynamiqs")

    with pytest.raises(ValueError, match="unique stationary state"):
        chip.steadystate()

    @jax.jit
    def traced_trace_error(scale):
        shifted = chip.with_params({"r.T2": 10.0 * scale})
        return shifted.steadystate().trace_error

    assert jnp.isnan(traced_trace_error(jnp.asarray(1.0)))


def test_thermal_mode_matches_truncated_bose_distribution() -> None:
    """A thermal occupation produces the Bose distribution after finite-level truncation."""
    from quchip.utils.constants import k_B

    frequency = 5.0
    temperature = 300.0
    levels = 12
    nbar = 1.0 / np.expm1(frequency / (k_B * temperature))
    mode = Resonator(freq=frequency, levels=levels, T1=20.0, thermal_occupation=nbar, label="r")
    chip = Chip([mode], frame="rotating", backend="qutip")

    result = chip.steadystate(e_ops={mode: mode.number_operator()})

    ratio = nbar / (nbar + 1.0)
    probabilities = ratio ** np.arange(levels)
    probabilities /= probabilities.sum()
    expected = float(probabilities @ np.arange(levels))
    assert float(np.real(result.expect(mode))) == pytest.approx(expected, abs=1e-10)


def test_steady_state_batch_preserves_sweep_shape_and_expectations() -> None:
    """Stationary parameter sweeps use the same named grid shape as other quchip batches."""
    mode = Resonator(freq=6.0, levels=6, label="r", T1=20.0, thermal_occupation=0.0)
    chip = Chip([mode], frame="rotating", backend="qutip")
    thermal = Sweep([0.0, 0.1, 0.2], name="r.thermal_occupation")

    result = chip.steadystate_batch(thermal, e_ops={mode: mode.number_operator()}, progress=False)

    assert result.shape == (3,)
    assert result.axes[0][0] == "r.thermal_occupation"
    np.testing.assert_allclose(np.real(result.expect(mode)), [0.0, 0.09998, 0.19936], atol=8e-4)
    with pytest.raises(FrozenInstanceError):
        result._shape = (99,)


def test_conserving_chip_above_the_diagnostic_cap_matches_a_dense_stationary_solve() -> None:
    """A lossy, thermal, dephased chip conserving excitations matches a dense trace-constrained solve."""
    from quchip import RWA, Capacitive, DuffingTransmon
    from quchip.dynamics.steady_state import build_steadystate_problem

    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, T1=300.0, T2=200.0, label="q")
    readout = Resonator(freq=5.3, levels=7, internal_quality_factor=500, thermal_occupation=0.3, label="r")
    chip = Chip([qubit, readout], [Capacitive(qubit, readout, g=0.08)], approximation=RWA(), backend="qutip")
    problem = build_steadystate_problem(chip)
    constrained = problem.backend.prepare_stationary(problem.engine_result).liouvillian.full()
    constrained[0] += np.eye(21).reshape(-1)
    reference = np.linalg.solve(constrained, np.eye(21 * 21)[0]).reshape(21, 21, order="F")

    result = chip.steadystate(e_ops={"r": "n"})

    np.testing.assert_allclose(result.state.full(), reference, rtol=0, atol=1e-12)
    assert float(np.real(result.expect("r"))) > 0.1
    assert result.residual < 1e-12


@pytest.mark.parametrize("bit_flip", [False, True])
def test_non_unique_stationary_system_above_the_diagnostic_cap_is_reported_singular(bit_flip) -> None:
    """Pure dephasing, or bit flips leaving only a coherence stationary, give no state rather than an arbitrary one."""
    import qutip
    from scipy.sparse.linalg import MatrixRankWarning

    from quchip.backend.qutip import _direct_steady_state

    mode = qutip.destroy(9)
    liouvillian = qutip.liouvillian(qutip.tensor(qutip.qeye(2), mode.dag() * mode),
                                    [qutip.tensor(qutip.sigmax(), qutip.qeye(9)), qutip.tensor(qutip.qeye(2), mode)])
    with pytest.warns(MatrixRankWarning, match="singular"):
        state = (_direct_steady_state(liouvillian.to("csr").data_as("csr_matrix"), [2, 9]) if bit_flip else
                 Chip([Resonator(freq=6.0, levels=17, label="r", T2=10.0)], frame="rotating",
                      backend="qutip").steadystate().state)
    assert np.isnan(state.full()).all()


@pytest.mark.filterwarnings("error::numpy.exceptions.ComplexWarning")
def test_drive_entries_couple_the_stationary_blocks_without_a_complex_cast() -> None:
    """A real drive enters the generator only as purely imaginary entries, and they still couple its blocks."""
    import qutip

    from quchip.backend.qutip import _direct_steady_state

    mode = qutip.destroy(12)
    hamiltonian, collapse = 0.1 * (mode + mode.dag()), [mode]
    liouvillian = qutip.liouvillian(hamiltonian, collapse)

    state = _direct_steady_state(liouvillian.to("csr").data_as("csr_matrix"), [12])

    np.testing.assert_allclose(state.full(), qutip.steadystate(hamiltonian, collapse).full(), rtol=0, atol=1e-12)
    assert complex(qutip.expect(mode, state)) == pytest.approx(-0.2j, abs=1e-12)  # the coherent state -2iΩ/κ
