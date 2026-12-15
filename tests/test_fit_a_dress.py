"""Tests for fit_a_dress: parameter packing, target fitting, and result introspection."""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

from quchip import Exact, Capacitive, Chip, DuffingTransmon, Resonator, RWA, fit_a_dress
from quchip.inverse_design.fit import _estimate_bare_g
from quchip.inverse_design import fit as fit_module
from quchip.inverse_design.observables import TargetSpec


def test_unbracketed_default_coupling_target_names_the_declared_value_and_overrides() -> None:
    """An unreachable target read from a declared coupling strength names that source and both overrides."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    desired = Chip([q, r], [Capacitive(q, r, g=0.05, label="qr")])

    with pytest.raises(ValueError, match=r"bare g=0\.05 of 'qr' as a dressed cross_kerr target") as exc_info:
        fit_a_dress(desired, constraints={"q": {"freq": 4.95}})

    message = str(exc_info.value)
    assert "seed_strength_bounds=(1e-06, 0.25)" in message
    assert "constraints={'qr': {'cross_kerr': <GHz>}}" in message
    assert "constraints={'qr': {'cross_kerr': None}}" in message

    explicit = TargetSpec("cross_kerr", "qr", 0.05, "explicit")
    with pytest.raises(ValueError, match="not bracketed") as explicit_info:
        _estimate_bare_g(desired, desired.couplings[0], explicit)
    assert "declared" not in str(explicit_info.value)


def _negative_zz_pair(q2_freq: float) -> tuple[Chip, Capacitive]:
    """Two transmons with direct coupling g = 0.01 GHz, whose cross-Kerr is negative at q2_freq = 5.4 GHz."""
    q1 = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=4, label="q1")
    q2 = DuffingTransmon(freq=q2_freq, anharmonicity=-0.3, levels=4, label="q2")
    coupling = Capacitive(q1, q2, g=0.01, label="q1-q2")
    return Chip([q1, q2], couplings=[coupling]), coupling


def test_fit_a_dress_fits_a_negative_cross_kerr_that_the_bounds_do_not_bracket() -> None:
    """A negative cross-Kerr that turns positive before the strong bound fits back to its bare g."""
    chip, _ = _negative_zz_pair(5.4)
    targets = {}
    for label in ("q1", "q2"):
        f01 = float(chip.freq(label))
        targets[f"{label}.freq"] = f01
        targets[f"{label}.anharmonicity"] = float(chip.transition_frequency(label, 1, 2)) - f01
    targets["q1-q2.g"] = float(chip.static_zz("q1", "q2"))
    assert targets["q1-q2.g"] < 0.0

    result = fit_a_dress(chip.with_params(targets))

    assert result.converged
    assert float(result.chip.coupling("q1-q2").g) == pytest.approx(0.01, rel=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("g", [0.044, 0.068])
def test_estimate_bare_g_finds_a_negative_cross_kerr_near_the_strong_end(g: float) -> None:
    """A three-level pair reaches both targets above the last sample of the old logarithmic grid."""
    a, b = (DuffingTransmon(freq=f, anharmonicity=-.3, levels=3, label=s) for f, s in [(5., "a"), (5.4, "b")])
    edge = Capacitive(a, b, g=.006, label="ab")
    chip = Chip([a, b], [edge], approximation=RWA())
    # The one-excitation trace is 10.4 GHz. Relative to it, |11> connects to the middle eigenvalue
    # in the order |20>, |11>, |02>, with a matrix element sqrt(2) g to each neighbour.
    t = np.sqrt(2.) * g
    target = np.linalg.eigvalsh([[-.7, t, 0.], [t, 0., t], [0., t, .1]])[1]
    seed = _estimate_bare_g(chip, edge, TargetSpec("cross_kerr", edge.label, target))
    assert seed == pytest.approx(g, abs=2e-12)  # scipy.optimize.brentq has a 2e-12 GHz absolute tolerance


@pytest.mark.unit
def test_estimate_bare_g_keeps_the_seed_of_a_bracketed_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """A target that the bounds bracket gets the seed of 0.5.0 from the same 15 evaluations."""
    chip, coupling = _negative_zz_pair(5.2)
    target = float(chip.static_zz("q1", "q2"))
    calls = []
    static_zz = Chip.static_zz

    def counted(self, *devices, **kwargs):
        calls.append(devices)
        return static_zz(self, *devices, **kwargs)

    monkeypatch.setattr(Chip, "static_zz", counted)
    seed = _estimate_bare_g(chip, coupling, TargetSpec("cross_kerr", coupling.label, target))

    assert len(calls) == 15
    assert seed == pytest.approx(0.009999999999868925, rel=1e-12)


@pytest.mark.unit
def test_estimate_bare_g_raises_the_bracket_message_when_no_strength_reaches_the_target() -> None:
    """A target below the observable at every strength of the bounds raises the bracket message."""
    chip, coupling = _negative_zz_pair(5.4)

    with pytest.raises(ValueError) as exc_info:
        _estimate_bare_g(chip, coupling, TargetSpec("cross_kerr", coupling.label, -0.5, "explicit"))

    assert str(exc_info.value).startswith(
        "Cannot seed a bare coupling strength for 'q1-q2''s target cross_kerr=-0.5: not bracketed by the "
        "observable at seed_strength_bounds=(1e-06, 0.25) (observable(lo)="
    )


def test_automatic_desired_chip_fit_rejects_a_rank_deficient_jacobian(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Equal target/parameter counts do not make an automatic flat direction safe."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    desired = Chip([q], frame="rotating")

    def only_freq(candidate, spec):
        del spec
        return candidate["q"].freq

    monkeypatch.setattr(fit_module, "_evaluate_spec", only_freq)

    with pytest.raises(ValueError, match=r"Jacobian rank 1 for 2 free parameters"):
        fit_a_dress(desired)


def test_manual_rank_deficient_fit_returns_diagnostics_with_a_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit vary plan may return ambiguity, but it cannot hide it."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    desired = Chip([q], frame="rotating")

    def only_freq(candidate, spec):
        del spec
        return candidate["q"].freq

    monkeypatch.setattr(fit_module, "_evaluate_spec", only_freq)

    with pytest.warns(UserWarning, match=r"Jacobian rank 1 for 2 free parameters"):
        fit = fit_a_dress(desired, vary={q: ("freq", "anharmonicity")})

    assert fit.solver_info["jacobian_rank"] == 1
    assert fit.solver_info["rank_deficient"] is True
    assert np.isinf(fit.solver_info["jacobian_condition_number"])
    weak = fit.solver_info["weak_parameter_directions"]
    assert weak
    assert abs(weak[0]["relative_weights"]["q.anharmonicity"]) == pytest.approx(1.0)


def test_fit_dimension_limit_cannot_overflow_for_many_devices():
    devices = [Resonator(freq=5.0, levels=2, label=f"r{i}") for i in range(64)]
    # Counter-rotating terms force the full-space dimension check. Uncoupled Exact models conserve N.
    chip = Chip(devices, [Capacitive(devices[0], devices[1], g=0.01)], approximation=Exact())
    assert chip.total_dim == 2**64
    with pytest.raises(ValueError, match=str(2**64)):
        fit_a_dress(chip)


def test_fit_retains_nonconverged_candidate_and_explains_status():
    from dataclasses import replace

    desired = Chip([DuffingTransmon(freq=5.1, anharmonicity=-0.25, levels=3, label="q")])
    fit = fit_a_dress(desired, vary={"q": ("freq",)}, start={"q.freq": 4.8}, max_nfev=1)
    assert fit.converged is False
    assert "maximum" in fit.message.lower()
    assert fit.chip["q"].freq == pytest.approx(4.8)
    assert fit.loss > 0
    assert fit.history[-1] == pytest.approx(fit.loss)
    unknown = replace(fit, solver_info={})
    assert unknown.converged is None
    assert unknown.message is None


def test_fit_a_dress_respects_signed_exchange_target_for_direct_qq_system() -> None:
    """fit_a_dress preserves the sign of a targeted direct qubit-qubit exchange coupling."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.18, anharmonicity=-0.24, levels=3, label="q1")
    coupling = Capacitive(q0, q1, g=-0.0015, label="qq")
    chip = Chip([q0, q1], [coupling], frame="rotating")

    result = fit_a_dress(
        chip,
        vary={q0: ("freq", "anharmonicity"), q1: ("freq", "anharmonicity"), coupling: ("g",)},
        constraints={
            coupling: {"cross_kerr": None},
            q0: {"freq": 5.0, "anharmonicity": -0.25},
            q1: {"freq": 5.18, "anharmonicity": -0.24},
            (q0, q1): {"exchange": -0.0015},
        },
    )

    fitted_q0 = result.chip["q0"]
    fitted_q1 = result.chip["q1"]
    exchange_h = result.chip.effective_subspace_hamiltonian(
        ({fitted_q0: 1, fitted_q1: 0}, {fitted_q0: 0, fitted_q1: 1})
    )
    assert exchange_h[0, 1] == pytest.approx(-0.0015, abs=5e-5)


def test_jax_fits_follow_each_chips_fixed_values() -> None:
    """Fits of equal-structure JAX chips, and of one chip after a fixed field changes, use their own values."""
    pytest.importorskip("dynamiqs")
    from quchip import FluxTunableTransmon

    def pair(g: float) -> Chip:
        q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
        r = Resonator(freq=7.0, levels=3, label="r")
        return Chip([q, r], [Capacitive(q, r, g=g, label="qr")], backend="dynamiqs")

    constraints = {"q": {"anharmonicity": None}, "qr": {"cross_kerr": None}}
    plan = {"vary": {"q": ("freq",), "r": ("freq",)}, "constraints": constraints}
    fits = [fit_a_dress(pair(g), **plan).chip for g in (0.08, 0.15)]
    changed = pair(0.08)
    fit_a_dress(changed, **plan)
    changed.coupling("qr").g = 0.15
    fits.append(fit_a_dress(changed, **plan).chip)
    for fitted in fits:
        assert float(fitted.freq("q")) == pytest.approx(5.0, abs=1e-8)
        assert float(fitted.freq("r")) == pytest.approx(7.0, abs=1e-8)
    assert float(fits[0]["q"].freq) != pytest.approx(float(fits[1]["q"].freq), abs=1e-5)
    assert float(fits[2]["q"].freq) == pytest.approx(float(fits[1]["q"].freq), abs=1e-8)

    for anchor in (5.0, 5.2):  # flux_bias retunes freq from each chip's own calibration anchor
        q = FluxTunableTransmon(freq=anchor, anharmonicity=-0.2, flux_bias=0.1, levels=3, label="q")
        chip = Chip([q], backend="dynamiqs")
        fitted = fit_a_dress(chip, vary={"q": ("flux_bias",)}, constraints={"q": {"freq": anchor - 0.05}}).chip
        assert float(fitted.freq("q")) == pytest.approx(anchor - 0.05, abs=1e-8)


def test_jax_fit_keeps_no_chip_alive() -> None:
    """Neither the fitted chip, its input nor a copy of either outlives the caller's references."""
    pytest.importorskip("dynamiqs")
    label = "fit_liveness_probe"
    chip = Chip([DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label=label)], backend="dynamiqs")
    fitted = fit_a_dress(chip, vary={label: ("freq",)}, constraints={label: {"freq": 5.1}}).chip
    refs = [weakref.ref(chip), weakref.ref(fitted)]
    del chip, fitted
    gc.collect()
    assert [ref() for ref in refs] == [None, None]
    assert not [obj for obj in gc.get_objects() if isinstance(obj, DuffingTransmon) and obj.label == label]
