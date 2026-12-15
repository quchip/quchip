"""Tests for fit_a_dress: parameter packing, target fitting, and result introspection."""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

from quchip import (
    Exact,
    Capacitive,
    ChargeBasisTransmon,
    Chip,
    CrossKerr,
    DuffingTransmon,
    Resonator,
    RWA,
    TunableCapacitive,
    fit_a_dress,
)
from quchip.chip.coupling_base import BaseCoupling
from quchip.devices.base import BaseDevice
from quchip.inverse_design.fit import _estimate_bare_g
from quchip.inverse_design import fit as fit_module
from quchip.inverse_design.observables import (
    TargetSpec,
    build_dressed_target_specs,
)
from quchip.inverse_design.subsystems import build_local_subsystem, device_labels_for_local_eval


class _StrengthOnlyCoupling(BaseCoupling):
    """A coupling whose scalar strength lives on ``.strength``, not ``.g``.

    Declares ``coupling_strength_name`` explicitly (unlike the default
    ``"g"``), so this is the general case ``set_coupling_strength`` must
    route through rather than assuming ``.g``.
    """

    _type_prefix = "strength_only"

    def __init__(self, device_a, device_b, *, strength, label=None) -> None:
        super().__init__(device_a, device_b, label=label)
        self.strength = strength

    @property
    def coupling_strength(self) -> float:
        return self.strength

    @property
    def coupling_strength_name(self) -> str:
        return "strength"

    def interaction_hamiltonian(self):
        from typing import cast

        from quchip.algebra.array import array_kernel

        backend = array_kernel()
        a = cast(BaseDevice, self.device_a)
        b = cast(BaseDevice, self.device_b)
        return self.strength * backend.tensor(a.number_operator(), b.number_operator())


def test_fit_a_dress_writes_custom_coupling_strength_through_its_own_attribute() -> None:
    """fit_a_dress moves a custom coupling's declared coupling_strength_name attribute, not a stray .g."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    coupling = _StrengthOnlyCoupling(q, r, strength=0.01, label="custom")
    chip = Chip([q, r], [coupling], frame="rotating")

    result = fit_a_dress(
        chip,
        constraints={coupling: {"cross_kerr": None, "coupling_strength": 0.05}},
        vary={coupling: (coupling.coupling_strength_name,)},
    )

    fitted_coupling = result.chip.couplings[0]
    assert fitted_coupling.strength == pytest.approx(0.05, abs=5e-4)
    assert not hasattr(fitted_coupling, "g")
    assert "custom.strength" in result.final_params
    assert "custom.g" not in result.final_params


def test_fit_a_dress_moves_tunable_capacitive_g0_with_no_stray_g_attribute() -> None:
    """fit_a_dress writes a TunableCapacitive's g_0 (not a stray .g) and reproduces the target."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    coupling = TunableCapacitive(q, r, g_0=0.01, label="tc")
    chip = Chip([q, r], [coupling], frame="rotating")

    result = fit_a_dress(
        chip,
        constraints={coupling: {"cross_kerr": None, "coupling_strength": 0.03}},
        vary={coupling: (coupling.coupling_strength_name,)},
    )

    fitted_coupling = result.chip.couplings[0]
    assert fitted_coupling.g_0 == pytest.approx(0.03, abs=5e-4)
    assert not hasattr(fitted_coupling, "g")
    assert "tc.g_0" in result.final_params
    assert "tc.g" not in result.final_params


def test_fit_a_dress_moves_crosskerr_chi_with_no_stray_g_attribute() -> None:
    """fit_a_dress writes a CrossKerr's chi (not a stray .g) and reproduces the target."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    coupling = CrossKerr(q, r, chi=0.001, label="ck")
    chip = Chip([q, r], [coupling], frame="rotating")

    result = fit_a_dress(
        chip,
        constraints={coupling: {"cross_kerr": None, "coupling_strength": 0.003}},
        vary={coupling: (coupling.coupling_strength_name,)},
    )

    fitted_coupling = result.chip.couplings[0]
    assert fitted_coupling.chi == pytest.approx(0.003, abs=5e-4)
    assert not hasattr(fitted_coupling, "g")
    assert "ck.chi" in result.final_params
    assert "ck.g" not in result.final_params


@pytest.mark.parametrize("backend", ["qutip", pytest.param("dynamiqs", marks=pytest.mark.optional_backend)])
@pytest.mark.parametrize("approximation", [Exact(), RWA()])
def test_estimate_bare_g_seed_roots_the_chip_cross_kerr(backend: str, approximation) -> None:
    """The coupling seed roots the chip's own cross-Kerr in its frame, basis and approximation."""
    if backend == "dynamiqs":
        pytest.importorskip("dynamiqs")
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=4, label="q")
    r = Resonator(freq=7.0, levels=10, label="r")
    coupling = Capacitive(q, r, g=0.01, label="c")
    chip = Chip([q, r], [coupling], frame="rotating", basis="eigen", backend=backend, approximation=approximation)

    seed = _estimate_bare_g(chip, coupling, TargetSpec("cross_kerr", coupling.label, -2e-4))

    assert float(chip.with_params({"c.g": seed}).static_zz("q", "r")) == pytest.approx(-2e-4, rel=1e-8)


@pytest.mark.optional_backend
def test_fit_a_dress_on_dynamiqs_matches_qutip() -> None:
    """A seeded cross-Kerr fit converges to the same bare parameters on dynamiqs and QuTiP."""
    pytest.importorskip("dynamiqs")
    params = {}
    for backend in ("qutip", "dynamiqs"):
        q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
        r = Resonator(freq=7.0, levels=5, label="r")
        chip = Chip([q, r], [Capacitive(q, r, g=-0.0004, label="qr")], backend=backend)
        result = fit_a_dress(chip)
        assert result.converged
        params[backend] = result.final_params
    assert params["dynamiqs"] == pytest.approx(params["qutip"], rel=1e-8)


def test_local_fit_subsystem_inherits_chip_basis_policy() -> None:
    """Local fit evaluation retains an inherited energy-basis projection."""
    q = ChargeBasisTransmon(E_C=0.25, E_J=12.0, num_basis=9, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    chip = Chip([q, r], [Capacitive(q, r, g=0.02)], basis="eigen")

    local = build_local_subsystem(chip, ("q", "r"))
    resolved = local.resolve(frame="lab")

    assert local.basis == "eigen"
    assert resolved.dims == (3, 4)
    assert resolved.bases["q"].kind == "eigen"


def test_estimate_bare_g_raises_when_target_is_not_bracketed() -> None:
    """_estimate_bare_g raises ValueError (never a saturated endpoint) when the target is unreachable."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=4, label="q")
    r = Resonator(freq=7.0, levels=10, label="r")
    coupling = Capacitive(q, r, g=0.001, label="c")
    chip = Chip([q, r], [coupling], frame="rotating")

    huge_target = 1000.0
    with pytest.raises(ValueError, match=r"1000\.0") as exc_info:
        _estimate_bare_g(chip, coupling, TargetSpec("cross_kerr", coupling.label, huge_target))

    message = str(exc_info.value)
    assert "1e-06, 0.25" in message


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


def test_estimate_bare_g_solves_correct_root_for_a_decreasing_observable(monkeypatch: pytest.MonkeyPatch) -> None:
    """_estimate_bare_g finds the true root even when the observable DECREASES with coupling strength.

    A bisection loop that always assumes "observable increases with
    strength" converges to the wrong endpoint on a decreasing
    observable (it moves the bracket in the wrong direction every
    iteration). The synthetic cross-Kerr below is monotonically
    decreasing on ``seed_strength_bounds`` with a known root, so any
    direction-dependent solver is caught red-handed; a direction-
    independent root solve (``scipy.optimize.brentq``) is not.
    """
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=4, label="q")
    r = Resonator(freq=7.0, levels=10, label="r")
    coupling = Capacitive(q, r, g=0.01, label="c")
    chip = Chip([q, r], [coupling], frame="rotating")

    def decreasing_chi(sub_chip, *devices):
        sub_coupling = sub_chip.couplings[0]
        # chi(strength) = 0.5 - strength: root at strength=0.2 for target=0.3,
        # strictly decreasing and strictly positive over (1e-6, 0.25).
        return 0.5 - sub_coupling.coupling_strength

    monkeypatch.setattr(Chip, "static_zz", decreasing_chi)

    seed = _estimate_bare_g(chip, coupling, TargetSpec("cross_kerr", coupling.label, 0.3))

    assert seed == pytest.approx(0.2, abs=1e-8)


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


@pytest.mark.unit
def test_estimate_bare_g_raises_the_bracket_message_for_a_zero_lower_bound() -> None:
    """With a lower bound of zero, a target that the two ends do not bracket raises the bracket message."""
    chip, coupling = _negative_zz_pair(5.4)

    with pytest.raises(ValueError, match="^Cannot seed a bare coupling strength for 'q1-q2'"):
        _estimate_bare_g(chip, coupling, TargetSpec("cross_kerr", coupling.label, -0.5, "explicit"), (0.0, 0.25))


def test_dressed_target_compilation_never_evaluates_the_desired_chip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The desired chip is a numeric specification, not a runnable seed model."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    edge = Capacitive(q, r, g=-0.00025, label="qr")
    desired = Chip([q, r], [edge], frame="rotating")

    def forbidden(*args, **kwargs):
        raise AssertionError("desired chip was evaluated")

    monkeypatch.setattr(desired, "freq", forbidden)
    monkeypatch.setattr(desired, "dressed_anharmonicity", forbidden)
    monkeypatch.setattr(desired, "static_zz", forbidden)

    specs = build_dressed_target_specs(desired)

    assert [(spec.kind, spec.label, spec.target) for spec in specs] == [
        ("freq", "q", 5.0),
        ("anharmonicity", "q", -0.25),
        ("freq", "r", 7.0),
        ("cross_kerr", "qr", -0.00025),
    ]
    assert [spec.source for spec in specs] == [
        "component default",
        "component default",
        "component default",
        "component default",
    ]


def test_fit_a_dress_treats_a_capacitive_scalar_as_a_cross_kerr_target() -> None:
    """The desired edge number is a dressed constraint, not the fitted bare g."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=4, label="q")
    r = Resonator(freq=7.0, levels=5, label="r")
    edge = Capacitive(q, r, g=-0.00025, label="qr")
    desired = Chip([q, r], [edge], frame="rotating")

    fit = fit_a_dress(desired, max_nfev=300)

    assert fit.chip.static_zz("q", "r") == pytest.approx(-0.00025, abs=2e-6)
    assert fit.final_params["qr.g"] > 0.0
    assert fit.solver_info["n_free_parameters"] == 4
    assert fit.solver_info["n_target_residuals"] == 4
    assert fit.solver_info["input_contract"] == "desired-chip"
    assert {(report.kind, report.label): report.source for report in fit.final_targets}[
        ("cross_kerr", "qr")
    ] == "component default"
    coupling_report = next(report for report in fit.parameter_reports if report.name == "qr.g")
    assert coupling_report.seed_source == "isolated-pair root solve"
    assert coupling_report.sign_choice == "positive convention"
    assert coupling_report.lower_bound < 0.0 < coupling_report.upper_bound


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


def test_stopped_automatic_fit_retains_rank_deficient_candidate(monkeypatch):
    desired = Chip([DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")])
    monkeypatch.setattr(fit_module, "_evaluate_spec", lambda candidate, spec: candidate["q"].freq)

    with pytest.warns(UserWarning, match="Jacobian rank 1 for 2 free parameters"):
        fit = fit_a_dress(desired, max_nfev=1)

    assert fit.converged is False
    assert "maximum" in fit.message.lower()
    assert fit.chip["q"].freq == pytest.approx(5.0)
    assert fit.history[-1] == pytest.approx(fit.loss)
    assert fit.solver_info["jacobian_rank"] == 1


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
        fit = fit_a_dress(
            desired,
            vary={q: ("freq", "anharmonicity")},
        )

    assert fit.solver_info["jacobian_rank"] == 1
    assert fit.solver_info["rank_deficient"] is True
    assert np.isinf(fit.solver_info["jacobian_condition_number"])
    weak = fit.solver_info["weak_parameter_directions"]
    assert weak
    assert abs(weak[0]["relative_weights"]["q.anharmonicity"]) == pytest.approx(1.0)


def test_automatic_desired_chip_fit_rejects_an_underdetermined_target_plan() -> None:
    """Removing a default target cannot leave an automatic free parameter floating."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    desired = Chip([q], frame="rotating")

    with pytest.raises(ValueError, match=r"2 free parameters but only 1 target residual"):
        fit_a_dress(desired, constraints={q: {"anharmonicity": None}})


def test_fit_a_dress_retains_scipy_jacobian_on_qutip() -> None:
    """A QuTiP-backed chip retains SciPy's numerical Jacobian."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    chip = Chip([q], frame="rotating")

    result = fit_a_dress(chip)

    assert result.solver_info["jacobian"] == "finite-difference"


def test_fit_a_dress_recovers_qr_target_chi_from_declared_coupling_value() -> None:
    """fit_a_dress recovers qubit-resonator chi from a coupling's declared g."""
    q = DuffingTransmon(freq=5.241031326, anharmonicity=-0.261031326, levels=4, label="q")
    r = Resonator(freq=6.653024480, levels=10, label="r")
    coupling = Capacitive(q, r, g=-646019e-9)
    chip = Chip([q, r], [coupling], frame="rotating")

    result = fit_a_dress(chip, constraints={coupling: {"cross_kerr": 2 * coupling.g}}, max_hilbert_dim=10_000)

    assert result.chip is not chip
    fitted_chip = result.chip
    fitted_q = fitted_chip["q"]
    fitted_r = fitted_chip["r"]
    fitted_c = fitted_chip.couplings[0]

    chi = (fitted_chip.freq(fitted_r, when={fitted_q: 1}) - fitted_chip.freq(fitted_r, when={fitted_q: 0})) / 2.0
    assert fitted_chip.freq(fitted_q) == pytest.approx(5.241031326, abs=5e-4)
    assert fitted_chip.freq(fitted_r) == pytest.approx(6.653024480, abs=5e-4)
    assert fitted_chip.dressed_anharmonicity(fitted_q) == pytest.approx(-0.261031326, abs=5e-4)
    assert chi == pytest.approx(-646019e-9, abs=5e-6)
    assert np.isfinite(fitted_c.g)


def test_fit_a_dress_recovers_qq_target_zz_from_declared_coupling_value() -> None:
    """fit_a_dress recovers static ZZ between two qubits from a coupling's declared g."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.18, anharmonicity=-0.24, levels=3, label="q1")
    coupling = Capacitive(q0, q1, g=0.0015)
    chip = Chip([q0, q1], [coupling], frame="rotating")

    result = fit_a_dress(chip, max_hilbert_dim=10_000)

    fitted_chip = result.chip
    fitted_q0 = fitted_chip["q0"]
    fitted_q1 = fitted_chip["q1"]
    assert fitted_chip.freq(fitted_q0) == pytest.approx(5.0, abs=5e-4)
    assert fitted_chip.freq(fitted_q1) == pytest.approx(5.18, abs=5e-4)
    assert fitted_chip.static_zz(fitted_q0, fitted_q1) == pytest.approx(0.0015, abs=5e-5)


def test_fit_a_dress_does_not_mutate_input_chip() -> None:
    """fit_a_dress leaves the input chip's device and coupling parameters unmutated."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=4, label="q")
    r = Resonator(freq=7.0, levels=10, label="r")
    coupling = Capacitive(q, r, g=-1.2e-4)
    chip = Chip([q, r], [coupling], frame="rotating")

    original = (q.freq, q.anharmonicity, coupling.g)
    _ = fit_a_dress(chip)

    assert (q.freq, q.anharmonicity, coupling.g) == original


def test_fit_a_dress_respects_coupling_target_override_to_g() -> None:
    """fit_a_dress fits a coupling's raw g directly when the target kind is 'g'."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=4, label="q")
    r = Resonator(freq=7.0, levels=10, label="r")
    chip = Chip([q, r], [Capacitive(q, r, g=0.04)], frame="rotating")

    result = fit_a_dress(
        chip,
        constraints={chip.couplings[0]: {"cross_kerr": None, "coupling_strength": 0.04}},
        vary={chip.couplings[0]: ("g",)},
    )

    assert result.final_params[f"{chip.couplings[0].label}.g"] == pytest.approx(0.04, abs=5e-4)


def test_fit_a_dress_stops_at_its_dimension_limit() -> None:
    """A resource ceiling stops the full fit before it diagonalizes the product space."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.24, levels=3, label="q1")
    r0 = Resonator(freq=7.0, levels=3, label="r0")
    r1 = Resonator(freq=7.3, levels=3, label="r1")
    chip = Chip(
        [q0, q1, r0, r1],
        [
            Capacitive(q0, r0, g=-1.0e-4),
            Capacitive(q1, r1, g=-1.2e-4),
            Capacitive(q0, q1, g=0.001),
        ],
        frame="rotating",
        # Exact() keeps counter-rotating bands, so the full fit diagonalizes all 81 product states.
        approximation=Exact(),
    )

    with pytest.raises(ValueError, match="dimension.*81.*50"):
        fit_a_dress(chip, max_hilbert_dim=50)


@pytest.mark.parametrize("evaluator", ["bad", None])
def test_fit_rejects_unknown_evaluator(evaluator):
    chip = Chip([Resonator(freq=5.0, levels=2, label="r")])
    with pytest.raises(ValueError, match="evaluator"):
        fit_a_dress(chip, evaluator=evaluator)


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


def test_fit_history_records_the_parameters_and_residuals_of_each_point():
    """Each history entry keeps its parameter vector and target residuals."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=5.6, levels=3, label="r")
    desired = Chip([q, r], [Capacitive(q, r, g=0.1, label="qr")], approximation=RWA())
    plan = {"constraints": {"qr": {"cross_kerr": None}}, "vary": {"q": ("freq", "anharmonicity"), "r": ("freq",)}}
    fit = fit_a_dress(desired, **plan)

    assert fit.history_residuals.shape == (len(fit.history), len(fit.final_targets))
    assert len(fit.history_params) == len(fit.history)
    assert fit.history_params[0] == fit.initial_params
    assert fit.history_params[-1] == fit.final_params
    np.testing.assert_allclose(fit.history_residuals[-1], [report.residual for report in fit.final_targets],
                               rtol=0, atol=1e-15)
    scales = np.maximum(np.abs([report.target for report in fit.final_targets]), 1e-9)
    np.testing.assert_allclose(np.sum((fit.history_residuals / scales) ** 2, axis=1), fit.history, rtol=1e-12, atol=0)


def test_fit_rebind_returns_fitted_clones_for_seed_devices() -> None:
    """fit.rebind(*seeds) shortcircuits the ``chip.device_map[qb.label]`` ritual."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=4, label="q")
    r = Resonator(freq=7.0, levels=10, label="r")
    chip = Chip([q, r], [Capacitive(q, r, g=-1.2e-4)], frame="rotating")

    result = fit_a_dress(chip)

    q_f, r_f = result.rebind(q, r)
    assert q_f is result.chip.device_map["q"]
    assert r_f is result.chip.device_map["r"]

    assert result.rebind(q) is result.chip.device_map["q"]
    assert result.rebind("r") is result.chip.device_map["r"]

    assert q_f is not q
    assert r_f is not r

    import pytest as _pytest

    with _pytest.raises(ValueError):
        result.rebind()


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


@pytest.mark.validation
def test_fit_a_dress_recovers_explicit_pair_zz_target_for_direct_qq_system() -> None:
    """fit_a_dress recovers an explicit pair-level zz target for a direct qubit-qubit system."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.18, anharmonicity=-0.24, levels=3, label="q1")
    coupling = Capacitive(q0, q1, g=0.0015, label="qq")
    chip = Chip([q0, q1], [coupling], frame="rotating")

    result = fit_a_dress(
        chip,
        vary={q0: ("freq", "anharmonicity"), q1: ("freq", "anharmonicity"), coupling: ("g",)},
        constraints={
            coupling: {"cross_kerr": None},
            q0: {"freq": 5.0, "anharmonicity": -0.25},
            q1: {"freq": 5.18, "anharmonicity": -0.24},
            (q0, q1): {"zz": 0.0015},
        },
    )

    fitted_q0 = result.chip["q0"]
    fitted_q1 = result.chip["q1"]
    assert result.chip.static_zz(fitted_q0, fitted_q1) == pytest.approx(0.0015, abs=5e-5)


def test_device_labels_for_local_eval_stays_one_hop_for_pair_targets() -> None:
    """device_labels_for_local_eval expands only one hop beyond single or pair targets."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.1, anharmonicity=-0.25, levels=3, label="q1")
    q2 = DuffingTransmon(freq=5.2, anharmonicity=-0.25, levels=3, label="q2")
    q3 = DuffingTransmon(freq=5.3, anharmonicity=-0.25, levels=3, label="q3")
    chip = Chip(
        [q0, q1, q2, q3],
        [Capacitive(q0, q1, g=0.001), Capacitive(q1, q2, g=0.001), Capacitive(q2, q3, g=0.001)],
        frame="rotating",
    )

    assert device_labels_for_local_eval(chip, "q1") == ("q0", "q1", "q2")
    assert device_labels_for_local_eval(chip, ("q1", "q2")) == ("q0", "q1", "q2", "q3")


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
