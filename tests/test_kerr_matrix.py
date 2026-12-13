"""Public dressed self-Kerr and cross-Kerr matrix API."""


import jax.numpy as jnp
import pytest

from quchip import Chip, CrossKerr, DuffingTransmon, KerrCavity, Resonator


pytestmark = pytest.mark.unit


def test_kerr_matrix_uses_duffing_and_kerr_cavity_diagonal_conventions() -> None:
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    cavity = KerrCavity(freq=6.0, kerr=0.012, levels=4, label="cavity")

    assert Chip([q]).kerr_matrix()[q, q] == pytest.approx(-0.25)
    assert Chip([cavity]).kerr_matrix()[cavity, cavity] == pytest.approx(-0.024)


def test_two_level_device_has_nan_only_on_its_kerr_diagonal() -> None:
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=2, label="q")
    r = Resonator(freq=7.0, levels=3, label="r")
    chip = Chip([q, r], [CrossKerr(q, r, chi=-0.001)])

    matrix = chip.kerr_matrix()

    assert jnp.isnan(matrix[q, q])
    assert matrix[q, r] == pytest.approx(-0.001, abs=1e-13)
    assert matrix[r, r] == pytest.approx(0.0, abs=1e-13)
