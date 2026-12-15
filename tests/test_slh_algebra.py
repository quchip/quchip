"""SLH series products, feedback and thermal inputs follow their analytic composition laws."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from quchip.engine import concatenate, feedback_reduce, series_product
from quchip.engine.ir import CollapseTerm, HamiltonianProgram, ResolvedSLH, SLHChannel, StaticTerm
from quchip.algebra.canonical import CanonicalOperator

_DIM = 3


def _operator(matrix: np.ndarray, tag: str) -> CanonicalOperator:
    return CanonicalOperator.from_dense(
        np.asarray(matrix, dtype=complex), dims=(_DIM,), subsystem_labels=("m",), tag=tag
    )


def _lowering() -> np.ndarray:
    return np.diag(np.sqrt(np.arange(1, _DIM)), 1).astype(complex)


def _system(
    label: str,
    scattering: np.ndarray,
    couplings: list[np.ndarray],
    hamiltonian: np.ndarray | None,
    *,
    dims: tuple[int, ...] = (_DIM,),
    labels: tuple[str, ...] = ("m",),
    carrier: float = 5.0,
    accessibility: str = "exposed",
) -> ResolvedSLH:
    channels = []
    for index, coupling in enumerate(couplings):
        key = f"{label}.{index}"
        operator = CanonicalOperator.from_dense(
            np.asarray(coupling, dtype=complex), dims=dims, subsystem_labels=labels, tag=key
        )
        collapse = CollapseTerm(operator=operator, rate=1.0, source=key, channel="port", frame_frequency=carrier)
        channels.append(
            SLHChannel(key=key, accessibility=accessibility, collapse=collapse, coupling_operator=operator)  # type: ignore[arg-type]
        )
    static = () if hamiltonian is None else (StaticTerm(operator=_operator(hamiltonian, f"{label}.H")),)
    return ResolvedSLH(
        scattering=np.asarray(scattering, dtype=complex),
        hamiltonian=HamiltonianProgram(static_terms=static),
        channels=tuple(channels),
    )


def _dense_h(slh: ResolvedSLH) -> np.ndarray:
    total = np.zeros((_DIM, _DIM), dtype=complex)
    for term in slh.H.static_terms:
        total = total + term.coefficient * np.asarray(term.operator.to_dense())
    return total


def _dense_l(slh: ResolvedSLH) -> list[np.ndarray]:
    return [np.asarray(op.to_dense()) for op in slh.L]


def _dag(matrix: np.ndarray) -> np.ndarray:
    return matrix.conj().T


@pytest.mark.unit
def test_series_product_matches_textbook_rule() -> None:
    """G1 ▷ G2 = (S2 S1, L2 + S2 L1, H1 + H2 + (L2† S2 L1 − h.c.) / 2i)."""
    a = _lowering()
    number = _dag(a) @ a
    s1 = np.array([[0.0, 1.0], [1.0, 0.0]])
    s2 = np.array([[np.exp(0.3j), 0.0], [0.0, 1.0]])
    l1 = [0.2 * a, 0.1 * number]
    l2 = [0.3 * a, 0.05 * a @ a]
    first = _system("g1", s1, l1, 0.7 * number)
    second = _system("g2", s2, l2, 0.2 * a @ a + 0.2 * _dag(a @ a))

    combined = series_product(first, second)

    np.testing.assert_allclose(combined.S, s2 @ s1)
    expected_l = [l2[i] + sum(s2[i, j] * l1[j] for j in range(2)) for i in range(2)]
    for got, want in zip(_dense_l(combined), expected_l, strict=True):
        np.testing.assert_allclose(got, want, atol=1e-12)
    cross = sum(_dag(l2[i]) @ (s2[i, j] * l1[j]) for i in range(2) for j in range(2))
    expected_h = _dense_h(first) + _dense_h(second) + (cross - _dag(cross)) / 2j
    np.testing.assert_allclose(_dense_h(combined), expected_h, atol=1e-12)
    assert [channel.key for channel in combined.channels] == ["g2.0", "g2.1"]


@pytest.mark.unit
def test_feedback_reduce_matches_textbook_rule() -> None:
    """Closing output x into input y follows the Gough-James reduction formulas."""
    a = _lowering()
    theta = 0.4
    s = np.array([[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, np.exp(0.2j)]])
    ops = [0.2 * a, 0.1 * a @ a, 0.3 * _dag(a) @ a]
    h = 0.5 * _dag(a) @ a
    system = _system("g", s, ops, h)
    x, y = 1, 0
    keep_rows = [0, 2]
    keep_cols = [1, 2]

    reduced = feedback_reduce(system, output="g.1", input="g.0")

    gain = 1.0 / (1.0 - s[x, y])
    expected_s = s[np.ix_(keep_rows, keep_cols)] + np.outer(s[keep_rows, y], s[x, keep_cols]) * gain
    np.testing.assert_allclose(reduced.S, expected_s, atol=1e-12)
    expected_l = [ops[r] + s[r, y] * gain * ops[x] for r in keep_rows]
    for got, want in zip(_dense_l(reduced), expected_l, strict=True):
        np.testing.assert_allclose(got, want, atol=1e-12)
    coupling = sum(_dag(ops[j]) * s[j, y] for j in range(3)) @ (gain * ops[x])
    np.testing.assert_allclose(_dense_h(reduced), h + (coupling - _dag(coupling)) / 2j, atol=1e-12)
    assert [channel.key for channel in reduced.channels] == ["g.1->g.0", "g.2"]


@pytest.mark.unit
@pytest.mark.parametrize("operation", ["series", "feedback"])
def test_weak_slh_correction_accumulates_finite_phase(operation):
    """A quarter-turn scatterer gives γ n in series and γ n / 2 in a closed loop."""
    gamma = 1.e-12
    jump = np.sqrt(gamma) * _lowering()
    shifted = _system("s", np.array([[1j]]), [jump], None)
    if operation == "series":
        result = series_product(_system("g", np.eye(1), [jump], None), shifted)
        expected = 1.
    else:
        result = feedback_reduce(shifted, output="s.0", input="s.0")
        expected = .5
    phase = _dense_h(result) / gamma
    np.testing.assert_allclose(phase, expected * np.diag(np.arange(_DIM)), rtol=2.e-15, atol=0.)


@pytest.mark.unit
def test_joins_require_matching_accessibility_and_carrier() -> None:
    """Joined legs must agree on visibility and carrier before their metadata can be merged."""
    a = _lowering()
    exposed = _system("g", np.eye(1), [a], None)
    hidden = _system("h", np.eye(1), [a], None, accessibility="hidden")
    detuned = _system("d", np.eye(1), [a], None, carrier=5.5)
    with pytest.raises(ValueError, match="accessibility"):
        series_product(exposed, hidden)
    with pytest.raises(ValueError, match="carrier"):
        series_product(exposed, detuned)
    pair = concatenate(exposed, detuned)
    with pytest.raises(ValueError, match="carrier"):
        feedback_reduce(pair, output="g.0", input="d.0")


@pytest.mark.unit
def test_thermal_input_survives_series_and_feedback_at_its_input_column() -> None:
    """SLH composition retains a surviving external bath and rejects an overwritten one."""
    first = _system("first", np.eye(2), [_lowering(), _lowering()], None)
    first = replace(first, channels=(replace(first.channels[0], input_occupation=0.3), first.channels[1]))
    second = _system("second", np.eye(2), [_lowering(), _lowering()], None)
    cascaded = series_product(first, second)
    assert [channel.input_occupation for channel in cascaded.channels] == [0.3, None]
    combined = concatenate(first, second)
    assert [channel.input_occupation for channel in combined.channels] == [0.3, None, None, None]
    reduced = feedback_reduce(first, output="first.0", input="first.1")
    assert reduced.channels[0].input_occupation == 0.3
    with pytest.raises(ValueError, match="independent thermal"):
        series_product(second, first)
