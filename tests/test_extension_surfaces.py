"""Tests for declarative device, dissipation, and batch-handle extensions."""

from __future__ import annotations

from quchip.approximations import RWA

import numpy as np
import pytest

from quchip import (
    Chip, ChargeDrive, CouplingModel, CustomSpace, DuffingTransmon,
    Exact, Gaussian, QuantumSequence, Resonator, eliminate,
)
from tests.extension_guide import SpinHalf as ReferenceSpin
from quchip.declarative.models import DeviceModel
from quchip.declarative.parameters import Scalar, parameter


def _sequence_with_pulse():
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3)
    chip = Chip([q], frame="rotating", approximation=RWA())
    drive = ChargeDrive(target=q)
    chip.wire(drive)
    seq = QuantumSequence(chip)
    handle = seq.schedule(drive, envelope=Gaussian(duration=20.0, amplitude=0.02, sigmas=3.0), freq=5.0)
    return q, drive, seq, handle


def test_stale_handle_is_rejected_not_silently_misapplied():
    """A batch handle raises once its owning sequence has been mutated out from under it."""
    q, drive, seq, handle = _sequence_with_pulse()
    seq.delay(q, 5.0)
    seq._entries.pop(0)  # shifts entry indices out from under the handle
    with pytest.raises(RuntimeError, match="modified after the handle"):
        handle.vary("amplitude", [0.01, 0.02])


# No oscillator or circuit aliases: these names are the model's vocabulary.
class AtomicSpin(ReferenceSpin):
    def local_space(self):
        operators = super().local_space().operators
        return CustomSpace(2, {name: value for name, value in operators.items()
                               if name.startswith('sigma_') or name == 'I'})


class AtomCavityExchange(CouplingModel):
    g: Scalar = parameter(unit="GHz")

    def interaction(self, a, b, p):
        return p.g * (a.sigma_minus * b.adag + a.sigma_plus * b.a)


@pytest.mark.parametrize("method", ["sw", "exact"])
def test_alias_free_atoms_retain_cavity_mediated_exchange(method):
    """Generic mediated edges preserve the retained matrix and serialize with the chip."""
    a = AtomicSpin(5.0, label="a")
    b = AtomicSpin(5.1, label="b")
    cavity = Resonator(7.0, levels=3, label="c")
    chip = Chip([a, b, cavity], [AtomCavityExchange(a, cavity, g=0.02),
                               AtomCavityExchange(b, cavity, g=0.03)])
    result = eliminate(chip, cavity, method=method)
    h = np.asarray(result.chip.hamiltonian().matrix())
    j = result.effective_params["exchange"]["j_eff"]
    np.testing.assert_allclose(h[1, 2], j, atol=1e-12)
    if method == "sw":
        np.testing.assert_allclose(j, .02 * .03 / 2 * (1 / -2 + 1 / -1.9), atol=1e-12)
    else:
        projected = result.mapping.project_operator(chip.resolve(approximation=Exact()).hamiltonian().matrix())
        np.testing.assert_allclose(h, chip.backend.to_array(projected), atol=1e-12)
    restored = Chip.from_dict(result.chip.to_dict())
    np.testing.assert_allclose(restored.hamiltonian().matrix(), h, atol=1e-12)


class ThreeLevelAtom(DeviceModel):
    """Unequal dipole elements in an authored basis ordered excited, upper, ground."""

    freq: Scalar = parameter(positive=True)
    dipole: Scalar = parameter(default=0.4)

    def local_space(self):
        from quchip import qnp

        down = qnp.asarray([[0., self.dipole, 0.], [0., 0., 0.], [1., 0., 0.]])
        return CustomSpace(3, {"I": np.eye(3), "energy": np.diag([1., 1.7, 0.]),
                               "dipole": down, "excitation": np.diag([1., 2., 0.])})

    def local_hamiltonian(self, op, p):
        return p.freq * op["energy"]

    def lowering_operator(self):
        return self.local_operator("dipole")

    def number_operator(self):
        return self.local_operator("excitation")


@pytest.mark.validation
@pytest.mark.optional_backend
def test_multilevel_dipole_rates_and_gradients_keep_declared_matrix_elements():
    """Energy ordering does not replace a multilevel dipole with an oscillator ladder."""
    import jax
    import jax.numpy as jnp

    pytest.importorskip("dynamiqs")

    def rates(dipole, basis="native"):
        atom = ThreeLevelAtom(1.0, dipole=dipole, levels=3, T1=100, label="atom")
        resolved = Chip([atom], basis=basis, backend="dynamiqs").resolve()
        channel = resolved.collapse_terms[0]
        vectors = resolved.bases["atom"].energy_to_solver()
        matrix = channel.operator.to_dense()
        if vectors is not None:
            matrix = vectors.conj().T @ matrix @ vectors
        return channel.rate * jnp.abs(matrix) ** 2

    for basis in ("native", "eigen"):
        expected = np.zeros((3, 3))
        expected[0, 1], expected[1, 2] = .01, .0016
        np.testing.assert_allclose(rates(.4, basis), expected, atol=1e-14)
    derivative = jax.jit(jax.grad(lambda dipole: rates(dipole)[1, 2]))(.4)
    np.testing.assert_allclose(derivative, 2 * .4 / 100, rtol=1e-12)

    # Compiled batches must rebind the dipole, while built problems retain it.
    from quchip.dynamics.solve import solve_problem
    atom = ThreeLevelAtom(1.0, levels=3, T1=100, label="atom")
    sequence = QuantumSequence(Chip([atom], basis="eigen", frame="rotating", backend="dynamiqs"))
    problem = sequence.build_problem([0., 10.], initial_state={"atom": 2})
    results = sequence.simulate_batch(sequence.vary("atom.dipole", [.4, .8]),
                                     tlist=[0., 10.], initial_state={"atom": 2}, progress=False)
    np.testing.assert_allclose(results.population("atom", level=2, reduce="last"),
                               np.exp(-10 * np.array([.4, .8]) ** 2 / 100), atol=2e-7)
    atom.dipole = .9
    np.testing.assert_allclose(solve_problem(problem).population("atom", 2)[-1],
                               np.exp(-10 * .4 ** 2 / 100), atol=2e-7)
