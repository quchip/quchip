"""The default order of a chain of eliminations keeps transported operators small and its folds accurate."""

import warnings

import jax
import pytest

from quchip import (
    Capacitive,
    ChargeDrive,
    Chip,
    CrossKerr,
    DuffingTransmon,
    QuantumSequence,
    Resonator,
    RWA,
    Square,
    eliminate_spectators,
)
from quchip.chip.effective import retained_support
from quchip.transformations.elimination_order import EliminationOrder


def _ring(n, keep=(), g=0.03, fc=6.30):
    """n transmons in a ring, a coupling resonator between neighbours, a drive line on each kept transmon."""
    qs = [DuffingTransmon(freq=5.32 - 0.07 * i, anharmonicity=-0.26, levels=4, label=f"q{i}") for i in range(n)]
    cs = [Resonator(freq=fc + 0.02 * i, levels=3, label=f"c{i}") for i in range(n)]
    couplings = []
    for i in range(n):
        j = (i + 1) % n
        couplings += [Capacitive(qs[i], cs[i], g=g, label=f"q{i}_c{i}"),
                      Capacitive(qs[j], cs[i], g=g, label=f"q{j}_c{i}")]
    chip = Chip(qs + cs, couplings, frame=5.2, approximation=RWA())
    if keep:
        chip.wire(*[ChargeDrive(target=qs[k], label=f"d{k}") for k in keep])
    return chip


def _largest_fold(result):
    return max(abs(float(entry["g_over_delta"])) for step in result.steps for entry in step.validity.values()
               if "g_over_delta" in entry)


def _kuv(f_v=5.1, scale=1.0, **options):
    """A kept transmon k, a far-detuned mediator u and a spectator v near k."""
    k = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="k")
    u = Resonator(freq=7.0, levels=2, label="u")
    v = DuffingTransmon(freq=f_v, anharmonicity=-0.25, levels=3, label="v")
    return Chip([k, u, v], [Capacitive(k, u, g=0.05 * scale, label="ku"), Capacitive(u, v, g=0.05 * scale, label="uv")],
                approximation=RWA(), **options)


@pytest.mark.parametrize("f_c2, g_left, g_right", [(7.22, 0.075, 0.075), (7.22, 0.19, 0.01), (7.20, 0.075, 0.075)])
def test_a_spectator_waits_while_its_step_would_couple_two_near_degenerate_spectators(f_c2, g_left, g_right):
    """Removing q first gives c1 and c2 an exchange that is large against their gap after the step.

    With legs of 0.19 and 0.01 GHz, the step also moves c1 18 MHz towards c2. With both couplers at
    7.20 GHz, the later fold of the pair is undefined.
    """
    k1 = DuffingTransmon(freq=4.0, anharmonicity=-0.25, levels=3, label="k1")
    c1 = Resonator(freq=7.20, levels=2, label="c1")
    q = DuffingTransmon(freq=5.2, anharmonicity=-0.25, levels=3, label="q")
    c2 = Resonator(freq=f_c2, levels=2, label="c2")
    k2 = DuffingTransmon(freq=6.4, anharmonicity=-0.25, levels=3, label="k2")
    chip = Chip([k1, c1, q, c2, k2], [Capacitive(k1, c1, g=0.075), Capacitive(c1, q, g=g_left),
                                      Capacitive(q, c2, g=g_right), Capacitive(c2, k2, g=0.04)],
                frame=5.2, approximation=RWA())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = eliminate_spectators(chip, ["k1", "k2"], local=True)
    assert result.eliminated_labels.index("q") > min(result.eliminated_labels.index("c1"),
                                                     result.eliminated_labels.index("c2"))
    assert _largest_fold(result) < 0.1
    if f_c2 == 7.20:
        with pytest.raises(ValueError, match="degenerate levels with nonzero coupling"):
            eliminate_spectators(chip, ["k1", "k2"], order=["q", "c1", "c2"], local=True)
        return
    # The second-order exchange and shifts that the rule compares predict the fold of the pair.
    exchange = g_left * g_right * (1 / (7.20 - 5.2) + 1 / (f_c2 - 5.2)) / 2
    gap = 7.20 + g_left**2 / (7.20 - 5.2) - f_c2 - g_right**2 / (f_c2 - 5.2)
    with pytest.warns(UserWarning, match="poor Schrieffer-Wolff validity"):
        other = eliminate_spectators(chip, ["k1", "k2"], order=["q", "c1", "c2"], local=True)
    assert _largest_fold(other) == pytest.approx(abs(exchange / gap), rel=1e-2)
    assert _largest_fold(other) > 0.1


@pytest.mark.parametrize("case", ["cross-Kerr chain", "six-transmon ring"])
def test_the_order_model_follows_the_supports_of_the_local_chain(case):
    """Removing v makes the shift of a depend on the level of b, so the later step of x reaches b."""
    if case == "six-transmon ring":
        chip, keep = _ring(6, (1, 2, 4, 5)), ("q1", "q2", "q4", "q5")
    else:
        k = DuffingTransmon(freq=5.1, anharmonicity=-0.25, levels=3, label="k")
        x = Resonator(freq=8.0, levels=2, label="x")
        a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="a")
        v = Resonator(freq=7.0, levels=2, label="v")
        b = Resonator(freq=4.0, levels=2, label="b")
        chip = Chip([k, x, a, v, b], [Capacitive(k, x, g=0.02), Capacitive(x, a, g=0.02), Capacitive(a, v, g=0.05),
                                      CrossKerr(v, b, chi=0.01)], approximation=RWA())
        keep = ("k", "b")
    result = eliminate_spectators(chip, keep, local=True)
    model = EliminationOrder(chip, keep)
    for target, step in zip(result.eliminated_labels, result.steps):
        model.remove(target)
        assert model.supports() == {label: frozenset(retained_support(step.chip, (label,))) for label in keep}
    if case == "cross-Kerr chain":
        assert result.eliminated_labels == ("v", "x", "a")
        assert set(retained_support(result.steps[1].chip, ("k",))) == {"k", "a", "b"}


def _kept_coupler(f_v=5.04, scale=1.0, *, direct=0.0, second=False):
    """A driven transmon k, a coupler u next to it, and a spectator v near k that couples to u."""
    k = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="k")
    v = DuffingTransmon(freq=f_v, anharmonicity=-0.25, levels=3, label="v")
    mediators = [Resonator(freq=7.0, levels=2, label="u")]
    if second:
        mediators.append(Resonator(freq=7.4, levels=2, label="u2"))
    couplings = [Capacitive(k, m, g=0.05 * scale) for m in mediators] + [
        Capacitive(m, v, g=0.05 * scale) for m in mediators]
    if direct:
        couplings.append(Capacitive(k, v, g=direct))
    chip = Chip([k, *mediators, v], couplings, approximation=RWA())
    chip.wire(ChargeDrive(target=k, label="dk"))
    sequence = QuantumSequence(chip)
    sequence.schedule("dk", envelope=Square(duration=20.0, amplitude=0.01), freq=float(chip.freq("k")))
    return chip, sequence


def test_the_paths_of_two_kept_couplers_add_before_squaring():
    chip, sequence = _kept_coupler(second=True)
    patch = sequence.active_patch(hops=1)
    error = float(patch.chip.freq("k")) - float(chip.freq("k"))
    paths = [0.05**2 / 2 * (1 / (5.0 - f_u) + 1 / (5.04 - f_u)) for f_u in (7.0, 7.4)]
    assert -patch.omitted_shifts["k"] == pytest.approx(error, rel=0.1)
    assert abs(-sum(path**2 for path in paths) / (5.0 - 5.04) - error) > 0.3 * abs(error)


@pytest.mark.parametrize("f_v, scale, direct, reason", [
    (5.0, 1.0, 0.0, "two of these transitions are degenerate"),
    (5.04, 1.0, 0.002, "'k' and 'v' also exchange directly"),
    (5.005, 1.0, 0.0, "|J/Δ| = 0.25 between 'k' and 'v' is not small, so the two are near resonance"),
    (5.04, 6.0, 0.0, "the leg through 'u' has g/Δ = 0.15, which is not small"),
])
def test_the_shift_estimate_is_unavailable_outside_the_dispersive_regime(f_v, scale, direct, reason):
    """Near resonance, the estimate is 6% too large at |J/Δ_kv| = 0.25 and diverges as v reaches k."""
    chip, _ = _kept_coupler(f_v, scale, direct=direct)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*poor Schrieffer-Wolff validity")
        result = eliminate_spectators(chip, ["k"], order=["v"])
    assert result.omitted_shifts == {"k": None}
    assert [note for note in result.notes if note.startswith("Eliminating ")] == [
        f"Eliminating 'v' can omit a fourth-order exchange shift of the kept 'k' through 'u'. It is not "
        f"estimated, because {reason}. method='exact' with local=False keeps it."]


def _reduced_frequency(base, f_v, order=None):
    return eliminate_spectators(base.with_params({"v.freq": f_v}), ["k"], order=order, local=True).chip.freq("k")


@pytest.mark.optional_backend
def test_the_default_order_needs_concrete_values():
    pytest.importorskip("dynamiqs")
    with pytest.raises(ValueError, match=r"compares transition frequencies .* are traced\. Pass order="):
        jax.grad(lambda f_v: _reduced_frequency(_kuv(backend="dynamiqs"), f_v))(5.1)


@pytest.mark.validation
def test_the_order_gap_is_fourth_order_in_the_legs_and_follows_the_sign_of_the_detuning():
    """The two orders of the k-u-v chain differ by the k-v exchange shift, which scales as g⁴ and as 1/Δ_kv."""
    gaps = {}
    for f_v in (5.1, 4.9):
        for scale in (1.0, 0.5):
            chip = _kuv(f_v, scale)
            default = eliminate_spectators(chip, ["k"], local=True)
            assert default.eliminated_labels == ("u", "v")
            other = eliminate_spectators(chip, ["k"], order=["v", "u"], local=True)
            gaps[f_v, scale] = float(other.chip.freq("k")) - float(default.chip.freq("k"))
    for f_v in (5.1, 4.9):
        assert gaps[f_v, 1.0] / gaps[f_v, 0.5] == pytest.approx(16.0, rel=0.02)
    assert gaps[5.1, 1.0] > 0 > gaps[4.9, 1.0]
