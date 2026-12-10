"""The phase pivot of the local eigenvectors treats nearly equal largest components as tied."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from quchip import ChargeBasisTransmon, ChargeDrive, Chip  # noqa: E402
from quchip.engine.basis import _PIVOT_TIE_WINDOW, _fix_phases, lowest_eigenpairs  # noqa: E402


def _charge_element(E_J, num_basis: int):
    pytest.importorskip("dynamiqs")
    qubit = ChargeBasisTransmon(E_C=0.2, E_J=E_J, n_g=0.5, num_basis=num_basis, levels=3, label="q")
    chip = Chip([qubit], backend="dynamiqs")
    chip.wire(ChargeDrive(qubit, label="xy"))
    return jnp.real(chip.drive_matrix_elements("q")["xy"])


@pytest.mark.e2e
@pytest.mark.parametrize("num_basis", [25, 31])
@pytest.mark.parametrize(("E_J", "element"), [(15.0, -1.21042734), (20.0, -1.30478755)])
def test_charge_element_at_half_offset_has_one_sign(E_J: float, element: float, num_basis: int) -> None:
    """At n_g = 0.5 the charge drive element has one sign eagerly, compiled and differentiated, at 25 and 31 states."""
    assert float(_charge_element(E_J, num_basis)) == pytest.approx(element, abs=2e-8)
    traced, slope = jax.jit(jax.value_and_grad(lambda value: _charge_element(value, num_basis)))(E_J)
    assert float(traced) == pytest.approx(element, abs=2e-8)
    assert np.isfinite(float(slope))


@pytest.mark.parametrize("xp", [pytest.param(np, marks=pytest.mark.unit), pytest.param(jnp, marks=pytest.mark.e2e)])
def test_first_component_inside_the_window_is_the_pivot(xp) -> None:
    """A component within the relative window of the largest one takes the pivot when it comes first."""
    inside, outside = 1.0 - 0.5 * _PIVOT_TIE_WINDOW, 1.0 - 2.0 * _PIVOT_TIE_WINDOW
    vectors = xp.asarray([[-inside, -1.0, -outside, 0.6], [1.0, inside, 1.0, -0.8]]) / np.sqrt(2.0)
    fixed = np.asarray(_fix_phases(vectors, xp))
    np.testing.assert_array_equal(np.sign(fixed[0]), [1.0, 1.0, -1.0, -1.0])
    np.testing.assert_array_equal(np.sign(fixed[1]), [-1.0, -1.0, 1.0, 1.0])
    np.testing.assert_array_equal(np.abs(fixed), np.abs(np.asarray(vectors)))


@pytest.mark.parametrize("xp", [pytest.param(np, marks=pytest.mark.unit), pytest.param(jnp, marks=pytest.mark.e2e)])
def test_complex_eigenvector_phase_does_not_depend_on_the_solver_phase(xp) -> None:
    """A complex eigenvector with tied components gives the same column for every phase the solver returns."""
    matrix = np.array([[0.0, 1.0j, 0.2], [-1.0j, 0.0, 0.2j], [0.2, -0.2j, 1.0]])
    _, vectors = np.linalg.eigh(matrix)
    magnitudes = np.sort(np.abs(vectors[:, 0]))
    assert magnitudes[-1] - magnitudes[-2] < 1e-12
    reference = np.asarray(_fix_phases(xp.asarray(vectors), xp))
    for angle in (0.3, 1.7, np.pi, 4.4):
        rotated = xp.asarray(vectors * np.exp(1j * angle * np.arange(1, 4)))
        np.testing.assert_allclose(np.asarray(_fix_phases(rotated, xp)), reference, atol=1e-14)
    pivots = np.argmax(np.abs(reference) >= (1.0 - _PIVOT_TIE_WINDOW) * np.abs(reference).max(axis=0), axis=0)
    np.testing.assert_allclose(reference[pivots, np.arange(3)].imag, 0.0, atol=1e-15)
    assert np.all(reference[pivots, np.arange(3)].real > 0.0)


@pytest.mark.e2e
def test_component_derivative_follows_the_pivot_inside_the_window() -> None:
    """Inside the window a component's derivative follows the first pivot; energy and projector derivatives do not."""
    ratio = 1.0 - 5e-9
    weight = 1.0 / np.sqrt(1.0 + ratio**2)

    def state(phi):
        return jnp.asarray([ratio * weight, weight * jnp.exp(1j * phi)])

    def outputs(phi):
        vector = state(phi)
        values, vectors = lowest_eigenpairs(jnp.outer(vector, jnp.conj(vector)), 2)
        kept = vectors[:, 1]
        projector = jnp.outer(kept, jnp.conj(kept))
        return jnp.imag(kept[1]), jnp.real(kept[1]), values[1], jnp.real(projector), jnp.imag(projector)

    first = jax.jacfwd(outputs)(0.0)
    second = jax.jacfwd(jax.jacfwd(outputs))(0.0)
    assert float(first[0]) == pytest.approx(weight, abs=1e-9)
    assert float(second[1]) == pytest.approx(-weight, abs=1e-9)
    assert weight == pytest.approx(0.707107, abs=1e-6)
    assert float(first[2]) == pytest.approx(0.0, abs=1e-12)
    slope = jax.jacfwd(lambda phi: jnp.outer(state(phi), jnp.conj(state(phi))))(0.0)
    np.testing.assert_allclose(np.asarray(first[3]) + 1j * np.asarray(first[4]), np.asarray(slope), atol=1e-9)
