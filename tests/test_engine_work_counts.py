"""Counts of the work that one call of the sweep, the engine and the kernel does."""

from __future__ import annotations

import numpy as np
import pytest

from quchip import Capacitive, Chip, DuffingTransmon, Resonator
from quchip.algebra.array import ArrayAlgebra
from quchip.algebra.canonical import CanonicalOperator
from quchip.engine.bands import decompose_canonical_bands
from quchip.engine.ir import CollapseTerm, HamiltonianProgram, ResolvedSLH, SLHChannel
from quchip.sweep import SpectrumSweep, Sweep

pytestmark = pytest.mark.filterwarnings("ignore::quchip.AccuracyWarning")


@pytest.mark.unit
def test_sweep_builds_only_the_requested_kets(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sweep that stores the first two states builds two kets at each point, and assigns with all states."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    chip = Chip([q, r], [Capacitive(q, r, g=0.05)])
    kets = []
    from_array = ArrayAlgebra.from_array

    def counted(self, data, dims=None):
        if np.ndim(data) == 2 and np.shape(data)[1] == 1:
            kets.append(np.shape(data))
        return from_array(self, data, dims)

    monkeypatch.setattr(ArrayAlgebra, "from_array", counted)
    result = SpectrumSweep(chip, [Sweep([6.8, 7.0], name="r.freq")], evals_count=2,
                           store_eigenstates=True).run(progress=False)

    assert kets == [(12, 1)] * 4
    full = chip.with_params({"r.freq": 6.8}).dress()
    for index, ket in enumerate(result.eigenstates[0]):
        np.testing.assert_array_equal(ket.to_array(), full.eigenstates[index].to_array())
    # The label (0, 1) is the third dressed state, the first one outside the two that the sweep stores.
    assert full.state_map[(0, 1)] == 2
    assert np.all(np.isnan(result.dressed_index(q=0, r=1)))
    np.testing.assert_array_equal(result.dressed_index(q=1, r=0), [1.0, 1.0])


def _thermal_multiport(occupations: tuple[float | None, ...]) -> tuple[ResolvedSLH, list[np.ndarray]]:
    """Three channels of one mode behind a complex scattering matrix, with a thermal input where an occupation is set."""
    lowering = np.diag(np.sqrt(np.arange(1, 4)), 1).astype(complex)
    matrices = [lowering, lowering @ lowering, lowering.conj().T @ lowering]
    mix = 0.7
    scattering = np.array([[np.cos(mix), 1j * np.sin(mix), 0], [1j * np.sin(mix), np.cos(mix), 0],
                           [0, 0, np.exp(0.4j)]])
    channels = tuple(
        SLHChannel(key=f"c{index}", accessibility="exposed", input_occupation=occupation,
                   collapse=CollapseTerm(
                       operator=CanonicalOperator.from_dense(matrix, dims=(4,), subsystem_labels=("m",)),
                       rate=0.1 * (index + 1), source="m", channel=f"c{index}", phase=0.3 * index,
                       frame_frequency=5.0))
        for index, (matrix, occupation) in enumerate(zip(matrices, occupations)))
    couplings = [np.exp(0.3j * index) * np.sqrt(0.1 * (index + 1)) * matrix for index, matrix in enumerate(matrices)]
    slh = ResolvedSLH(scattering=scattering, hamiltonian=HamiltonianProgram(static_terms=(), dynamic_terms=()),
                      channels=channels)
    return slh, couplings


@pytest.mark.unit
def test_thermal_channels_build_each_coupling_operator_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The collapse terms of a thermal multiport scale and densify each coupling once, and keep K_j = (S†L)_j."""
    slh, couplings = _thermal_multiport((0.3, None, 0.0))
    calls = {"scaled": 0, "to_dense": 0}
    scaled, to_dense = CanonicalOperator.scaled, CanonicalOperator.to_dense

    def counted_scaled(self, factor, **options):
        calls["scaled"] += 1
        return scaled(self, factor, **options)

    def counted_to_dense(self):
        calls["to_dense"] += 1
        return to_dense(self)

    monkeypatch.setattr(CanonicalOperator, "scaled", counted_scaled)
    monkeypatch.setattr(CanonicalOperator, "to_dense", counted_to_dense)
    terms = slh.collapse_terms
    monkeypatch.undo()

    assert calls == {"scaled": 3, "to_dense": 3}
    assert [(term.source, term.channel) for term in terms] == [
        ("m", "c0"), ("m", "c1"), ("m", "c2"), ("c0", "thermal_emission"), ("c0", "thermal_absorption"),
        ("c2", "thermal_emission"), ("c2", "thermal_absorption")]
    assert [term.rate for term in terms[3:]] == [0.3, 0.3, 0.0, 0.0]
    for index, emission, absorption in ((0, terms[3], terms[4]), (2, terms[5], terms[6])):
        through = sum(np.conj(slh.S[row, index]) * couplings[row] for row in range(3))
        np.testing.assert_allclose(emission.operator.to_dense(), through, atol=1e-15)
        np.testing.assert_allclose(absorption.operator.to_dense(), through.conj().T, atol=1e-15)
        assert emission.operator.tag == f"thermal:c{index}:emission"


def _csr(matrix: np.ndarray) -> CanonicalOperator:
    """The nonzero entries of a single-mode matrix as a CSR operator."""
    mask = matrix != 0
    return CanonicalOperator(layout="csr", values=matrix[mask].astype(complex), indices=np.nonzero(mask)[1],
                             indptr=np.concatenate(([0], np.cumsum(mask.sum(axis=1)))), shape=matrix.shape,
                             dims=(matrix.shape[0],), subsystem_labels=("m",))


@pytest.mark.unit
def test_band_grouping_scans_the_entries_once_for_any_number_of_bands(monkeypatch: pytest.MonkeyPatch) -> None:
    """The band decomposition sorts the entries of an operator once, for three bands and for thirty-nine."""
    dim = 20
    rng = np.random.default_rng(5)
    full = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    row, column = np.indices((dim, dim))
    scanned: list[int] = []
    sorts: list[int] = []
    test_all, test_any, lexsort = np.all, np.any, np.lexsort

    def counted(function):
        def wrapper(array, *args, **options):
            if np.ndim(array) == 2:
                scanned.append(np.shape(array)[0])
            return function(array, *args, **options)
        return wrapper

    def counted_lexsort(keys, *args, **options):
        sorts.append(len(keys[0]))
        return lexsort(keys, *args, **options)

    for reach in (1, dim - 1):
        matrix = np.where(abs(column - row) <= reach, full, 0)
        canonical = _csr(matrix)
        scanned.clear()
        sorts.clear()
        with monkeypatch.context() as patch:
            patch.setattr(np, "all", counted(test_all))
            patch.setattr(np, "any", counted(test_any))
            patch.setattr(np, "lexsort", counted_lexsort)
            bands = decompose_canonical_bands(canonical, dim)
        entries = int(np.count_nonzero(matrix))
        assert sorts == [entries]
        assert sum(scanned) <= entries
        assert list(bands) == list(range(-reach, reach + 1))
        for weight, band in bands.items():
            np.testing.assert_array_equal(band.to_dense(), np.where(column - row == weight, matrix, 0))
    # A band whose norm is under 1e-12 of the norm of the operator is no band.
    faint = _csr(np.eye(dim) + np.where(column - row == 1, 1e-13, 0))
    assert list(decompose_canonical_bands(faint, dim)) == [0]
