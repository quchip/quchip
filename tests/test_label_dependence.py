"""Warnings of dressed values that can depend on which dressed states carry their labels."""

from __future__ import annotations

import warnings

import jax
import numpy as np
import pytest

from quchip import AccuracyWarning, Capacitive, Chip, DuffingTransmon, Exact
from quchip.devices.transmon.charge_basis import ChargeBasisTransmon
from quchip.engine.dressing import compute_overlaps, label_weights

pytestmark = pytest.mark.unit

MESSAGE = "can depend on which dressed states carry its labels"


def _pair(freq_b: float, *, anharmonicity: float = -0.3, approximation=None) -> Chip:
    a = DuffingTransmon(freq=5.0, anharmonicity=anharmonicity, levels=3, label="a")
    b = DuffingTransmon(freq=freq_b, anharmonicity=anharmonicity, levels=3, label="b")
    options = {} if approximation is None else {"approximation": approximation}
    return Chip([a, b], couplings=[Capacitive(a, b, g=0.01)], **options)


def _label_warnings(record) -> list[str]:
    return [str(item.message) for item in record if MESSAGE in str(item.message)]


def test_values_near_a_11_20_resonance_name_label_weight_and_competitor() -> None:
    """At f_b = 4.70 GHz, freq(a, when={b: 1}) and static_zz() name (1, 1), its outside weight and (2, 0)."""
    chip = _pair(4.70)
    with pytest.warns(AccuracyWarning, match=MESSAGE) as record:
        frequency = chip.freq("a", when={"b": 1})
    assert frequency == pytest.approx(5.01463882, abs=1e-8)
    (message,) = _label_warnings(record)
    assert "label (1, 1) has 0.494381 outside, most in the state of (2, 0)" in message
    assert record[0].filename == __file__
    with pytest.warns(AccuracyWarning, match=r"E\(1, 1\) - E\(1, 0\) - E\(0, 1\) \+ E\(0, 0\): label \(1, 1\)"):
        assert chip.static_zz("a", "b") == pytest.approx(0.014305858, abs=1e-9)


def test_values_far_from_a_resonance_do_not_warn() -> None:
    """At f_b = 5.5 GHz no labelled value warns."""
    chip = _pair(5.5)
    with warnings.catch_warnings():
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


def test_tied_two_excitation_energies_warn_and_dress_is_unchanged() -> None:
    """energy() of the tied labels (0, 2) and (2, 0) warns with each outside weight, and dress() keeps its result."""
    chip = _pair(5.0, anharmonicity=-0.25)
    with pytest.warns(AccuracyWarning, match=r"label \(0, 2\) has 0\.50314 outside"):
        assert chip.energy({"a": 0, "b": 2}) == pytest.approx(9.748410111, abs=1e-9)
    with pytest.warns(AccuracyWarning, match=r"label \(2, 0\) has 0\.5 outside"):
        assert chip.energy({"a": 2, "b": 0}) == pytest.approx(9.75, abs=1e-9)
    with pytest.warns(AccuracyWarning, match="overlap_threshold"):
        dressed = chip.dress()
    assert dressed.dressed_eigenvalues[(0, 2)] == pytest.approx(9.75, abs=1e-9)
    assert dressed.dressed_eigenvalues[(2, 0)] == pytest.approx(9.748410111, abs=1e-9)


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
    reference = result._dressing_context.reference
    assert any(vectors is not None for vectors in reference.local_vectors)
    overlaps = np.asarray(compute_overlaps(reference, vectors))
    for row in range(overlaps.shape[0]):
        np.testing.assert_allclose(label_weights(reference, vectors, row), overlaps[row], atol=1e-14)
