"""Warnings of dressed values that can depend on which dressed states carry their labels."""

from __future__ import annotations

import warnings

import jax
import numpy as np
import pytest

from quchip import (
    AccuracyWarning, Capacitive, Chip, DuffingTransmon, EffectiveTerms, Exact, ExcitationCutoff, Resonator,
)
from quchip.devices.transmon.charge_basis import ChargeBasisTransmon
from quchip.analysis import chip_analysis as ca
from quchip.engine.dressing import compute_overlaps, label_weights

pytestmark = pytest.mark.unit

MESSAGE = "can depend on which dressed states carry its labels"


def _pair(freq_b: float, *, anharmonicity: float = -0.3, approximation=None, space=None) -> Chip:
    a = DuffingTransmon(freq=5.0, anharmonicity=anharmonicity, levels=3, label="a")
    b = DuffingTransmon(freq=freq_b, anharmonicity=anharmonicity, levels=3, label="b")
    options = {} if approximation is None else {"approximation": approximation}
    return Chip([a, b], couplings=[Capacitive(a, b, g=0.01)], space=space, **options)


def _label_warnings(record) -> list[str]:
    return [str(item.message) for item in record if MESSAGE in str(item.message)]


def test_values_near_a_11_20_resonance_name_label_weight_and_competitor() -> None:
    """At f_b = 4.70 GHz, freq(a, when={b: 1}) and static_zz() name (1, 1), its outside weight and (2, 0)."""
    chip = _pair(4.70)
    with pytest.warns(AccuracyWarning, match=MESSAGE) as record:
        frequency = chip.freq("a", when={"b": 1})
    assert frequency == pytest.approx(5.01463882, abs=1e-8)
    (message,) = _label_warnings(record)
    assert "label (1, 1) has 0.494381 outside, the largest single outside weight is in the state of (2, 0)" in message
    assert "chip.dress()" not in message
    assert record[0].filename == __file__
    with pytest.warns(AccuracyWarning, match=r"E\(1, 1\) - E\(1, 0\) - E\(0, 1\) \+ E\(0, 0\): label \(1, 1\)"):
        assert chip.static_zz("a", "b") == pytest.approx(0.014305858, abs=1e-9)


def test_values_far_from_a_resonance_give_no_label_warning() -> None:
    """At f_b = 5.5 GHz no labelled value gives the label warning."""
    chip = _pair(5.5)
    with warnings.catch_warnings():
        # Labels with a level 2 can still give the truncation warning of a 3-level device.
        warnings.simplefilter("error")
        chip.freq()
        chip.freq("a", when={"b": 1})
        chip.static_zz("a", "b")
        chip.kerr_matrix()
        chip.energy({"a": 1, "b": 1})


def test_zz_at_the_10_01_tie_does_not_warn_and_freq_raises_first() -> None:
    """At f_a = f_b, static_zz() returns the exact RWA value without a warning, and freq(a) raises as before."""
    chip = _pair(5.0)
    alpha, g = 0.3, 0.01
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        zz = chip.static_zz("a", "b")
    assert zz == pytest.approx((np.sqrt(alpha**2 + 16 * g**2) - alpha) / 2, abs=1e-12)
    assert zz == pytest.approx(1.3274595e-3, abs=1e-10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="unreliable for bare label"):
            chip.freq("a")


def test_kerr_matrix_warns_once_with_the_entries_that_mix() -> None:
    """At the identical-transmon resonance kerr_matrix() names K[a, a] and K[b, b] in one warning, and not K[a, b]."""
    chip = _pair(5.0)
    with pytest.warns(AccuracyWarning, match=MESSAGE) as record:
        chip.kerr_matrix()
    (message,) = _label_warnings(record)
    assert "K['a', 'a']" in message and "K['b', 'b']" in message
    assert "K['a', 'b']" not in message


def test_tied_two_excitation_energies_warn_with_the_weight_of_the_returned_level() -> None:
    """energy() of the tied labels (0, 2) and (2, 0) warns with the outside weight of the level that it returns."""
    # Either tied level can take either label, depending on the eigensolver, so the test accepts both.
    weights = {9.75: "0.5", 9.748410111: "0.50314"}
    chip = _pair(5.0, anharmonicity=-0.25)
    returned = []
    for label in ((0, 2), (2, 0)):
        with pytest.warns(AccuracyWarning, match=MESSAGE) as record:
            energy = float(chip.energy({"a": label[0], "b": label[1]}))
        level = min(weights, key=lambda value: abs(value - energy))
        assert energy == pytest.approx(level, abs=1e-9)
        assert f"label {label} has {weights[level]} outside" in _label_warnings(record)[0]
        returned.append(level)
    assert sorted(returned) == sorted(weights)
    with pytest.warns(AccuracyWarning, match="overlap_threshold"):
        dressed = chip.dress()
    levels = [float(dressed.dressed_eigenvalues[label]) for label in ((0, 2), (2, 0))]
    assert sorted(levels) == pytest.approx(sorted(weights), abs=1e-9)


def test_cutoff_calculation_warns_without_naming_dress() -> None:
    """Under ExcitationCutoff(2) the 4.70 GHz pair warns from its sector, and the text names no call that raises."""
    chip = _pair(4.70, space=ExcitationCutoff(2))
    with pytest.warns(AccuracyWarning, match=MESSAGE) as record:
        assert chip.freq("a", when={"b": 1}) == pytest.approx(5.01463882, abs=1e-8)
    (message,) = _label_warnings(record)
    assert "label (1, 1) has 0.494381 outside" in message
    assert "chip.dress()" not in message
    with pytest.raises(ValueError):
        chip.dress()


@pytest.mark.parametrize(("exchange", "warns"), [
    (0.2, False), (0.37289522188158625 + 0.039675603308363325j, None), (0.5, True)])
def test_the_check_and_its_shortcut_read_the_stored_overlap(exchange: complex, warns: bool | None) -> None:
    """An energy warns exactly when its stored overlap leaves more than the limit outside, also next to 0.9."""
    a = Resonator(freq=4.0, levels=2, label="a")
    b = Resonator(freq=5.0, levels=2, label="b")
    matrix = np.zeros((4, 4), complex)
    matrix[1, 2] = exchange
    matrix[2, 1] = np.conj(exchange)
    chip = Chip([a, b], effective_terms=[EffectiveTerms(("a", "b"), (2, 2), matrix)], frame="lab",
                approximation=Exact())
    lookup, weights = chip.analysis._labeled_calculation()
    _, overlap, _ = lookup((1, 0))
    # The second exchange puts the overlap within one rounding of 0.9, on a side that the eigensolver decides.
    expected = 1.0 - float(overlap) > 0.1
    assert warns is None or expected == warns
    assert weights.inside((1, 0), [(1, 0)]) == 0.0
    assert bool(ca._label_dependence({(1, 0): 1}, {(1, 0): overlap}, weights)) == expected
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        chip.energy({"a": 1})
    assert bool(_label_warnings(record)) == expected


def test_equal_coefficients_add_their_weights_before_testing_the_limit() -> None:
    """The outside weight is one minus the group sum, independent of which state owns the label."""
    a, b, c = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    for total, warns in [(np.nextafter(.9, 0.), True), (.9, False), (np.nextafter(.9, 1.), False)]:
        # At total = 0.9, sequential subtraction can put the outside weight just above 0.1.
        first = .450000000000004
        second = float(total) - first
        for x, y in ((first, second), (second, first)):
            assert x + y == total
            rows = {a: [x, y, 1. - total], b: [y / total, x / total, 0.]}
            weights = ca._LabelWeights(
                lambda label, others: rows[label][1 if label == a else 0],
                lambda label: (np.array(rows[label]), [a, b, c]),
            )
            notes = ca._label_dependence({a: -1, b: -1}, {a: x, b: rows[b][1]}, weights)
            assert len(notes) == int(warns)
            if warns:
                assert notes[0].startswith("label (1, 0, 0) has ")


def test_a_mixing_across_excitation_numbers_cancels_in_zz() -> None:
    """With |00> and |11> mixed alone under a cutoff, each energy warns at 0.235001 and ZZ stays zero without one."""
    a = Resonator(freq=0.2, levels=3, label="a")
    b = Resonator(freq=0.3, levels=3, label="b")
    mixing = np.zeros((9, 9))
    mixing[0, 4] = mixing[4, 0] = 0.4
    chip = Chip([a, b], approximation=Exact(), effective_terms=[EffectiveTerms(("a", "b"), (3, 3), mixing)],
                space=ExcitationCutoff(2))
    for label in ({}, {"a": 1, "b": 1}):
        with pytest.warns(AccuracyWarning, match=r"has 0\.235001 outside"):
            chip.energy(label)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        zz = chip.static_zz("a", "b")
    assert abs(zz) < 2e-15
    assert not _label_warnings(record)


def test_traced_values_do_not_warn() -> None:
    """A traced static_zz() near the |11>-|20> resonance gives the eager value without a warning."""
    chip = _pair(4.70)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        traced = jax.jit(lambda freq: chip.with_params({"b.freq": freq}).static_zz("a", "b"))(4.70)
    with pytest.warns(AccuracyWarning, match=MESSAGE):
        eager = chip.static_zz("a", "b")
    assert float(traced) == pytest.approx(float(eager), abs=1e-12)


def test_label_weights_match_the_overlap_matrix() -> None:
    """label_weights() gives each row of compute_overlaps() on a chip with local eigenvectors."""
    q = ChargeBasisTransmon(E_C=0.2, E_J=15.0, n_g=0.25, num_basis=11, levels=3, label="q")
    r = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3, label="r")
    chip = Chip([q, r], couplings=[Capacitive(q, r, g=0.02)], approximation=Exact())
    result = chip.analysis.engine_result()
    _, vectors, _ = chip.analysis._compute_array_labeled(result)
    reference = result._dressing_reference
    assert reference is not None
    assert any(vectors is not None for vectors in reference.local_vectors)
    overlaps = np.asarray(compute_overlaps(reference, vectors))
    for row in range(overlaps.shape[0]):
        np.testing.assert_allclose(label_weights(reference, vectors, row), overlaps[row], atol=1e-14)
