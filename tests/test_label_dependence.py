"""Warnings of dressed values that can depend on which dressed states carry their labels."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from quchip import (
    AccuracyWarning, Capacitive, Chip, DuffingTransmon, EffectiveTerms, Exact, ExcitationCutoff, Resonator,
)
from quchip.analysis import chip_analysis as ca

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
