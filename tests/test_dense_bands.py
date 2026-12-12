"""The band decomposition of dense operators against the scan over every level-change vector."""

from __future__ import annotations

from itertools import product
from math import prod

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quchip import RWA, Capacitive, ChargeDrive, Chip, DuffingTransmon, Gaussian, QuantumSequence, eliminate
from quchip.engine import bands


def _scan_every_vector(matrix, dims, total_changes=None):
    """The decomposition of quchip 0.5.0: one mask over the whole operator for each level-change vector."""
    traced = isinstance(matrix, jax.core.Tracer)
    xp = jnp if traced else np
    matrix = matrix if traced else np.asarray(matrix)
    states = np.stack(np.unravel_index(np.arange(prod(dims)), dims), axis=-1)
    changes = states[None, :, :] - states[:, None, :]
    zero = xp.zeros_like(matrix)
    parent_norm = None if traced else float(np.linalg.norm(matrix)) if matrix.size else 0.0
    result = {}
    for weights in product(*(range(-(dim - 1), dim) for dim in dims)):
        if total_changes is not None and sum(weights) not in total_changes:
            continue
        mask = np.all(changes == weights, axis=-1)
        band = matrix * mask if traced else np.where(mask, matrix, zero)
        if parent_norm is not None and float(np.linalg.norm(band)) <= bands._BAND_NORM_RTOL * parent_norm:
            continue
        result[weights] = band
    return result


def _assert_same_bands(new, reference) -> None:
    """Same labels in the same order, and a largest difference of 0 on every band."""
    assert list(new) == list(reference)
    assert all(type(value) is int for weights in new for value in weights)
    for weights, band in reference.items():
        assert new[weights].dtype == band.dtype
        assert np.max(np.abs(np.asarray(new[weights]) - np.asarray(band))) == 0.0


def _reduced_chip_drive_operators(levels: tuple[int, ...]) -> list[tuple]:
    """The dense operators that resolve() decomposes for a chain of transmons with eliminated couplers."""
    qubits = [
        DuffingTransmon(freq=5.0 + 0.2 * i, anharmonicity=-0.3, levels=level, label=f"q{i}")
        for i, level in enumerate(levels)
    ]
    couplers = [
        DuffingTransmon(freq=7.0 + 0.1 * i, anharmonicity=-0.3, levels=3, label=f"c{i}")
        for i in range(len(levels) - 1)
    ]
    couplings = []
    for i, coupler in enumerate(couplers):
        couplings += [Capacitive(qubits[i], coupler, g=0.08), Capacitive(coupler, qubits[i + 1], g=0.08)]
    chip = Chip(qubits + couplers, couplings, approximation=RWA())
    for coupler in couplers:
        chip = eliminate(chip, coupler.label, local=True).chip
    kept = {device.label: device for device in chip.devices}
    chip.wire(*(ChargeDrive(kept[f"q{i}"], label=f"d{i}") for i in range(len(levels))))
    sequence = QuantumSequence(chip)
    sequence.schedule("d0", envelope=Gaussian(duration=20.0, amplitude=0.02, sigmas=3), freq=5.0)

    calls = []
    decompose = bands._decompose_dense_bands

    def record(matrix, dims, total_changes=None):
        calls.append((np.array(matrix), tuple(dims), total_changes))
        return decompose(matrix, dims, total_changes)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bands, "_decompose_dense_bands", record)
        sequence.resolve()
    return [call for call in calls if len(call[1]) == len(levels)]


@pytest.mark.parametrize("levels", [(3, 3), (4, 3), (3, 3, 3)])
def test_dense_bands_of_reduced_chip_drives_match_the_scan_over_every_vector(levels) -> None:
    """The drive operators of reduced chips give the bands, order and labels of the scan over every vector."""
    operators = _reduced_chip_drive_operators(levels)
    assert operators
    for matrix, dims, total_changes in operators:
        reference = _scan_every_vector(matrix, dims, total_changes)
        assert len(reference) > 1
        _assert_same_bands(bands._decompose_dense_bands(matrix, dims, total_changes), reference)
        _assert_same_bands(bands._decompose_dense_bands(matrix, dims), _scan_every_vector(matrix, dims))


@pytest.mark.unit
def test_dense_bands_of_concrete_operators_match_the_scan_over_every_vector() -> None:
    """Random, sparse, zero, tiny and single-mode operators give the bands of the scan over every vector."""
    rng = np.random.default_rng(7)
    dims = (3, 2, 4)
    dense = rng.normal(size=(24, 24)) + 1j * rng.normal(size=(24, 24))
    sparse = np.where(rng.random((24, 24)) < 0.1, dense, 0.0)
    tiny = sparse.copy()
    tiny[0, 1] = 1e-20
    cases = [
        (dense, dims, None),
        (sparse, dims, None),
        (sparse.real, dims, frozenset({-1, 1})),
        (tiny, dims, None),
        (np.zeros((24, 24)), dims, None),
        (dense[:5, :5], (5,), None),
    ]
    nan = sparse.copy()
    nan[0, 0] = np.nan
    assert list(bands._decompose_dense_bands(nan, dims)) == list(_scan_every_vector(nan, dims))
    for matrix, case_dims, total_changes in cases:
        _assert_same_bands(
            bands._decompose_dense_bands(matrix, case_dims, total_changes),
            _scan_every_vector(matrix, case_dims, total_changes),
        )


@pytest.mark.unit
def test_dense_bands_of_a_concrete_operator_skip_the_scan_over_every_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    """A concrete operator is grouped by the level changes of its entries, with no loop over candidate vectors."""
    matrix = np.diag(np.sqrt(np.arange(1.0, 9.0)), 1)

    def no_scan(*ranges):
        raise AssertionError("the concrete route scanned every level-change vector")

    monkeypatch.setattr(bands, "product", no_scan)
    assert list(bands._decompose_dense_bands(matrix, (3, 3))) == [(0, 1), (1, -2)]


@pytest.mark.unit
def test_dense_bands_of_a_traced_operator_keep_every_candidate_band() -> None:
    """A traced operator keeps every candidate band, with the values of the scan over every vector."""
    rng = np.random.default_rng(3)
    matrix = jnp.asarray(rng.normal(size=(6, 6)))
    dims = (2, 3)

    def decompose(values):
        return bands._decompose_dense_bands(values, dims, frozenset({-1, 0, 1}))

    def reference(values):
        return _scan_every_vector(values, dims, frozenset({-1, 0, 1}))

    _assert_same_bands(jax.jit(decompose)(matrix), jax.jit(reference)(matrix))
    assert len(jax.jit(decompose)(matrix)) == 9
