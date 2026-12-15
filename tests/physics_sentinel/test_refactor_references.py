"""Reference numbers for refactors of the statics, resolve and solve paths.

tools/write_refactor_references.py defines the chips and the results, and writes
refs/refactor_references.json. Each test here computes one result again and
compares it with the stored one. The tolerance of each array is stored with it:
1e-10 times the scale of the array for energies and matrix entries, and 1e-8
for populations and the other outputs of a solve. A matrix in a dressed basis
whose vector signs the model does not define is compared up to the sign of
each dressed state. A change that moves a number on purpose writes that
reference again with the tool.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tools.write_refactor_references import ENTRIES, decode, is_numbers, load_references, matrix, up_to_state_signs

# The chips use automatic carriers and frames and three-level transmons on purpose.
pytestmark = [
    pytest.mark.filterwarnings("ignore::quchip.AutoChoiceWarning"),
    pytest.mark.filterwarnings("ignore::quchip.AccuracyWarning"),
    pytest.mark.filterwarnings("ignore:A sparse data array has been converted to dense:UserWarning"),
]

# Results on dynamiqs whose compilation takes longer than a second. The same results on QuTiP run daily.
VALIDATION = {
    "transmon_resonator/pulse/dynamiqs",
    "transmon_resonator/steady_state/dynamiqs",
    "ported_resonator/drive_output/dynamiqs",
    "readout_pair/statics_gradient/dynamiqs",
}


def _state_signs(
    computed: dict[str, np.ndarray], reference: dict[str, np.ndarray], atol: dict[str, float]
) -> np.ndarray:
    """Return the sign of each dressed state that maps the reference matrices onto the computed ones."""
    size = next(iter(reference.values())).shape[0]
    signs = np.zeros(size, dtype=int)
    for start in range(size):
        if signs[start]:
            continue
        signs[start] = 1
        pending = [start]
        while pending:
            state = pending.pop()
            for name, stored in reference.items():
                new = computed[name]
                # Entry (i, j) carries the product of the signs of states i and j.
                for old_line, new_line in ((stored[state], new[state]), (stored[:, state], new[:, state])):
                    for other in np.flatnonzero(np.abs(old_line) > 100 * atol[name]):
                        if not signs[other]:
                            same = np.real(new_line[other] * np.conj(old_line[other])) > 0
                            signs[other] = signs[state] if same else -signs[state]
                            pending.append(int(other))
    return signs


def assert_matches(computed: Any, reference: Any, path: str) -> None:
    """Compare an encoded result with its reference, field by field."""
    if is_numbers(reference):
        new, stored = decode(computed), decode(reference)
        assert new.shape == stored.shape, path
        error = float(np.max(np.abs(new - stored))) if stored.size else 0.0
        assert error <= reference["atol"], f"{path}: largest deviation {error:.3e} exceeds {reference['atol']:.3e}"
    elif isinstance(reference, dict) and reference.get("state_signs") == "free":
        stored = {name: decode(node) for name, node in reference["matrices"].items()}
        new = {name: decode(node) for name, node in computed["matrices"].items()}
        assert new.keys() == stored.keys(), path
        atol = {name: node["atol"] for name, node in reference["matrices"].items()}
        signs = _state_signs(new, stored, atol)
        for name in stored:
            error = float(np.max(np.abs(new[name] - np.outer(signs, signs) * stored[name])))
            assert error <= atol[name], f"{path}/{name}: largest deviation {error:.3e} up to state signs"
    elif isinstance(reference, dict):
        assert isinstance(computed, dict) and computed.keys() == reference.keys(), path
        for key in reference:
            assert_matches(computed[key], reference[key], f"{path}/{key}")
    elif isinstance(reference, list):
        assert isinstance(computed, list) and len(computed) == len(reference), path
        for index, (new_item, stored_item) in enumerate(zip(computed, reference)):
            assert_matches(new_item, stored_item, f"{path}[{index}]")
    else:
        assert computed == reference, path


def _parameter(name: str) -> Any:
    marks = [pytest.mark.optional_backend] if ENTRIES[name].needs_dynamiqs else []
    if name in VALIDATION:
        marks.append(pytest.mark.validation)
    return pytest.param(name, marks=marks)


@pytest.mark.parametrize("name", [_parameter(name) for name in ENTRIES])
def test_result_matches_its_reference(name: str) -> None:
    """Each result equals its stored reference within the stored tolerances, up to state signs where marked."""
    entry = ENTRIES[name]
    if entry.needs_dynamiqs:
        pytest.importorskip("dynamiqs")
    assert_matches(entry.compute(), load_references()[entry.reference], name)


@pytest.mark.unit
def test_every_reference_is_stored_and_computed() -> None:
    """The reference file holds exactly the references that the entries name."""
    assert set(load_references()) == {entry.reference for entry in ENTRIES.values()}
    assert VALIDATION <= set(ENTRIES)


@pytest.mark.unit
def test_stored_cascade_exchange_has_the_analytic_value_and_sign() -> None:
    """The stored <01|H|10> of a zero-phase cascade from a to b is -i sqrt(rate_a rate_b) / (4 pi) in GHz."""
    stored = decode(load_references()["cascade_pair/generated_exchange"]["element_01_10"])
    # The series product gives H = (L_b^dag L_a - L_a^dag L_b) / 2i with L = sqrt(rate) a, and GHz divides by 2 pi.
    np.testing.assert_allclose(stored, [-1j * np.sqrt(0.04 * 0.03) / (4 * np.pi)], rtol=1e-12)


@pytest.mark.unit
def test_stored_statics_gradient_matches_an_independent_value() -> None:
    """The stored coupling derivatives of the readout pair equal values from an independent calculation."""
    stored = load_references()["readout_pair/statics_gradient/dynamiqs"]
    coupling = stored["parameter_paths"].index("qr.g")
    # The independent values hold eight decimals.
    assert decode(stored["frequency"])[coupling] == pytest.approx(-0.13058222, abs=5e-9)
    assert decode(stored["dispersive_shift"])[coupling] == pytest.approx(-0.04659428, abs=5e-9)


@pytest.mark.unit
def test_comparison_allows_state_signs_and_nothing_else() -> None:
    """A flipped dressed state passes the comparison, and a changed or rotated entry fails it."""
    lowering = np.diag(np.sqrt([1.0, 2.0, 3.0]), 1)
    number = np.diag([0.0, 1.0, 2.0, 3.0])
    reference = up_to_state_signs({"a": matrix(lowering), "n": matrix(number)})
    flip = np.diag([1.0, -1.0, 1.0, -1.0])
    assert_matches(up_to_state_signs({"a": matrix(flip @ lowering @ flip), "n": matrix(number)}), reference, "signs")

    changed = lowering.copy()
    changed[0, 1] *= 1.0 + 1e-9
    with pytest.raises(AssertionError, match="up to state signs"):
        assert_matches(up_to_state_signs({"a": matrix(changed), "n": matrix(number)}), reference, "magnitude")
    with pytest.raises(AssertionError, match="up to state signs"):
        assert_matches(up_to_state_signs({"a": matrix(1j * lowering), "n": matrix(number)}), reference, "phase")
