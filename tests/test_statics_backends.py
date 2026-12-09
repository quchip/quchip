"""Statics for chips on QuTiP and on dynamiqs: one kernel eigensystem, with the numbers and kets of each backend."""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import quchip
from quchip import Capacitive, Chip, DuffingTransmon, Exact
from quchip.algebra import ArrayAlgebra, algebra_context
from quchip.algebra.array import array_kernel
from tests.physics_sentinel.test_refactor_references import assert_matches
from tools.write_refactor_references import (
    decode,
    degenerate_spectrum,
    dressed_operators,
    load_references,
    readout_pair,
    resonator_ring,
    ring_spectrum,
)

pytestmark = [
    pytest.mark.filterwarnings("ignore::quchip.AccuracyWarning"),
    pytest.mark.filterwarnings("ignore:A sparse data array has been converted to dense:UserWarning"),
]

DYNAMIQS = pytest.mark.optional_backend


@pytest.mark.validation
@pytest.mark.parametrize("options", [{}, {"backend": "qutip"}], ids=["default", "qutip"])
@pytest.mark.parametrize(("name", "coupled"), [("uncoupled_pair", False), ("symmetric_pair", True)])
def test_degenerate_pair_keeps_its_saved_dressed_operators_and_labels(
    name: str, coupled: bool, options: dict[str, str]
) -> None:
    """On the default backend, operator_in_dressed_basis and the labels of a degenerate pair equal the saved ones."""
    saved = load_references()
    assert_matches(dressed_operators(coupled=coupled, **options), saved[f"{name}/dressed_operators"], name)
    assert_matches(degenerate_spectrum(coupled=coupled, **options), saved[f"{name}/spectrum"], name)


@pytest.mark.validation
@pytest.mark.parametrize("selection", ["kernel", pytest.param("dynamiqs", marks=DYNAMIQS)])
def test_degenerate_energies_and_projectors_equal_the_saved_ones(selection: str) -> None:
    """On the kernel and on a dynamiqs chip, the energies and the equal-energy projectors equal the saved ones."""
    saved = load_references()
    if selection == "dynamiqs":
        pytest.importorskip("dynamiqs")

    def computed(compute: Callable[..., dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        if selection == "dynamiqs":
            return compute(backend="dynamiqs", **kwargs)
        with algebra_context(array_kernel()):
            return compute(**kwargs)

    for name, coupled in (("uncoupled_pair", False), ("symmetric_pair", True)):
        assert_matches(computed(degenerate_spectrum, coupled=coupled), saved[f"{name}/spectrum"], name)
    assert_matches(computed(ring_spectrum), saved["resonator_ring/spectrum"], "resonator_ring")


@pytest.mark.unit
def test_kernel_basis_of_a_degenerate_ring_is_the_basis_of_qutip() -> None:
    """In the twofold levels of a coupled ring, the kernel returns the eigenvectors that QuTiP returns here."""
    import qutip

    chip = resonator_ring(approximation=Exact())
    matrix = np.asarray(chip.analysis.engine_result().hamiltonian().matrix(t=0.0), dtype=complex)
    assert np.count_nonzero(matrix - np.diag(np.diag(matrix))) > 0

    kernel = array_kernel().eigensystem_data(array_kernel().from_array(matrix))
    energies, states = qutip.Qobj(matrix).eigenstates()

    assert np.min(np.diff(energies)) < 1e-12
    assert np.array_equal(np.asarray(kernel.eigenvalues), energies)
    assert np.array_equal(np.asarray(kernel.eigenvector_matrix), np.hstack([state.full() for state in states]))


@pytest.mark.unit
@DYNAMIQS
def test_tied_label_takes_the_same_level_on_dynamiqs() -> None:
    """A dynamiqs chip assigns the tied label (1, 2) of two identical transmons to the level at 14.730020534 GHz."""
    pytest.importorskip("dynamiqs")
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="a")
    b = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="b")
    chip = Chip([a, b], [Capacitive(a, b, g=0.01, label="g")], approximation=Exact(), backend="dynamiqs")

    energy = chip.energy({"a": 1, "b": 2})

    assert isinstance(energy, jax.Array)
    assert float(energy) == pytest.approx(14.730020534, abs=5e-10)


@pytest.mark.unit
@DYNAMIQS
def test_one_diagonalization_serves_two_default_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    """dress() with QuTiP and then with dynamiqs as the default diagonalizes once, and each result keeps its kets."""
    pytest.importorskip("dynamiqs")
    import qutip

    solved = []
    solve = ArrayAlgebra.eigensystem_data
    monkeypatch.setattr(ArrayAlgebra, "eigensystem_data", lambda self, op: solved.append(1) or solve(self, op))
    chip = readout_pair(approximation=Exact())

    quchip.set_default_backend("qutip")
    on_qutip = chip.dress()
    first_ket = on_qutip.eigenstates[1]
    quchip.set_default_backend("dynamiqs")
    on_dynamiqs = chip.dress()

    assert len(solved) == 1
    assert isinstance(first_ket, qutip.Qobj) and first_ket.dims == [[3, 3], [1]]
    assert type(on_dynamiqs.eigenstates[1]).__name__ == "MaterializedQArray"
    assert on_qutip.eigenstates[1] is first_ket
    assert isinstance(on_qutip.eigenvalues, np.ndarray) and isinstance(on_dynamiqs.eigenvalues, jax.Array)
    np.testing.assert_array_equal(np.asarray(on_dynamiqs.eigenvector_matrix), on_qutip.eigenvector_matrix)
    np.testing.assert_array_equal(np.asarray(on_dynamiqs.eigenstates[1].to_jax()), first_ket.full())


@pytest.mark.validation
@DYNAMIQS
def test_default_chip_gradients_equal_the_dynamiqs_gradients() -> None:
    """jax.jacrev of freq and dispersive_shift on a chip with no backend equals the dynamiqs one to 1e-9."""
    pytest.importorskip("dynamiqs")
    paths = ("q.freq", "q.anharmonicity", "r.freq", "qr.g")

    def jacobian(chip: Chip) -> np.ndarray:
        def observables(values: jax.Array) -> jax.Array:
            rebound = chip.with_params(dict(zip(paths, values)))
            return jnp.stack([jnp.asarray(rebound.freq("q")), jnp.asarray(rebound.dispersive_shift("q", "r"))])

        point = jnp.asarray([chip.parameters[path] for path in paths], dtype=float)
        return np.asarray(jax.jacrev(observables)(point), dtype=float)

    default = jacobian(readout_pair(approximation=Exact()))
    np.testing.assert_allclose(default, jacobian(readout_pair(approximation=Exact(), backend="dynamiqs")), atol=1e-9)
    saved = load_references()["readout_pair/statics_gradient/dynamiqs"]
    np.testing.assert_allclose(default, [decode(saved["frequency"]), decode(saved["dispersive_shift"])], atol=1e-9)
