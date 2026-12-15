"""Tests for fit_a_dress's vary free-parameter selection."""

from __future__ import annotations

import numpy as np
import pytest

from quchip import Capacitive, Chip, DuffingTransmon, Resonator, fit_a_dress
from quchip.chip.coupling_base import BaseCoupling


class _KappaCoupling(BaseCoupling):
    """Coupling whose scalar strength lives on ``.kappa``, not ``.g``.

    Declares ``coupling_strength_name`` explicitly, so selecting or
    freezing it through ``vary`` exercises the generic
    ``coupling_strength_name`` / ``set_coupling_strength`` seam rather than
    an assumed ``.g`` attribute.
    """

    _type_prefix = "kappa_coupling"

    def __init__(self, device_a, device_b, *, kappa, label=None) -> None:
        super().__init__(device_a, device_b, label=label)
        self.kappa = kappa

    @property
    def coupling_strength(self) -> float:
        return self.kappa

    @property
    def coupling_strength_name(self) -> str:
        return "kappa"

    def interaction_hamiltonian(self):
        from quchip.algebra.array import array_kernel

        backend = array_kernel()
        return self.kappa * backend.tensor(self.device_a.number_operator(), self.device_b.number_operator())


def test_custom_coupling_declared_strength_name_can_be_selected_or_frozen() -> None:
    """vary selects or freezes a custom coupling's own coupling_strength_name, not a stray '.g'."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    coupling = _KappaCoupling(q, r, kappa=0.01, label="kc")
    chip = Chip([q, r], [coupling], frame="rotating")

    frozen = fit_a_dress(chip, vary={q: ("freq",)})
    assert "kc.kappa" not in frozen.final_params
    assert frozen.chip.couplings[0].kappa == coupling.kappa

    selected = fit_a_dress(
        chip,
        constraints={coupling: {"cross_kerr": None, "coupling_strength": 0.05}},
        vary={coupling: ("kappa",)},
    )
    assert set(selected.final_params) == {"kc.kappa"}
    assert selected.chip.couplings[0].kappa == pytest.approx(0.05, abs=5e-4)


@pytest.mark.validation
@pytest.mark.optional_backend
def test_jax_backed_selection_gets_exact_jacobian_sized_to_the_reduced_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A JAX-native backend keeps the exact Jacobian path, sized to the vary-reduced vector."""
    pytest.importorskip("dynamiqs")
    import scipy.optimize
    from scipy.optimize import least_squares as scipy_least_squares

    from quchip.backend.dynamiqs import DynamiqsBackend

    checked = False

    def recording_least_squares(fun, *args, **kwargs):
        nonlocal checked
        x0 = np.asarray(kwargs["x0"], dtype=float)
        jacobian = np.asarray(kwargs["jac"](x0), dtype=float)
        step = 1e-6
        finite_difference = np.column_stack(
            [
                (fun(x0 + step * np.eye(x0.size)[column]) - fun(x0 - step * np.eye(x0.size)[column])) / (2.0 * step)
                for column in range(x0.size)
            ]
        )
        np.testing.assert_allclose(jacobian, finite_difference, rtol=2e-4, atol=2e-6)
        assert jacobian.shape[1] == 2
        checked = True
        return scipy_least_squares(fun, *args, **kwargs)

    monkeypatch.setattr(scipy.optimize, "least_squares", recording_least_squares)

    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=3, label="r")
    coupling = Capacitive(q, r, g=0.02, label="qr")
    chip = Chip([q, r], [coupling], frame="rotating", backend=DynamiqsBackend())

    result = fit_a_dress(
        chip,
        constraints={q: {"freq": 5.01, "anharmonicity": -0.25}, r: {"freq": 7.01}, coupling: {"cross_kerr": None}},
        vary={q: ("freq", "anharmonicity")},
    )

    assert checked
    assert set(result.final_params) == {"q.freq", "q.anharmonicity"}
    assert result.solver_info["jacobian"] == "jax"


def test_summary_flags_targets_the_selection_cannot_meet() -> None:
    """A frequency-only vary cannot meet a 500 MHz cross-Kerr target; the summary says so."""
    from quchip import Capacitive, Chip, DuffingTransmon, Resonator, fit_a_dress

    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=4, label="r")
    desired = Chip([q, r], [Capacitive(q, r, g=0.02, label="qr")], frame="rotating")
    fit = fit_a_dress(
        desired,
        constraints={"q": {"freq": 5.0, "anharmonicity": None}, "r": {"freq": None}, "qr": {"cross_kerr": 0.5}},
        vary={"q": ("freq",)},
        max_nfev=20,
    )
    text = fit.summary()
    assert "targets remain unmet" in text
    assert "qr.cross_kerr" in text and "<- unmet" in text
    assert "q.freq" in text.split("targets (GHz):")[1].splitlines()[1]
