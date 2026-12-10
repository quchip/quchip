r"""Duffing transmon: a weakly anharmonic oscillator with ``H/h = f n + (alpha/2) n (n - 1)``.

The model expands the cosine potential of the transmon to quartic order (Koch et
al. 2007, Eq. 2.6). It holds in the transmon regime, :math:`E_J / E_C \gtrsim 50`,
for the low-lying levels, with :math:`\alpha \approx -E_C` and
:math:`\omega_{01} \approx \sqrt{8 E_J E_C} - E_C` (Eqs. 2.11 and 2.12). It has
no charge dispersion, no term above quartic order and no flux tuning.
"""

from __future__ import annotations


from typing import Any, ClassVar

from quchip.declarative.expr import PhysicsExpr
from quchip.declarative.ops import LocalOps
from quchip.declarative.parameters import UNBOUND, Scalar, parameter
from quchip.devices.fock import FockDevice


def duffing_expr(op: LocalOps, freq: Scalar, anharmonicity: Scalar) -> PhysicsExpr:
    """Shared Duffing local Hamiltonian ``H = omega n + (alpha/2) n (n - I)``.
    """
    # Both `DuffingTransmon` and `FluxTunableTransmon` build their static local
    # Hamiltonian from this single expression, so both produce the identical
    # declarative term.
    n = op.n
    return freq * n + (0.5 * anharmonicity) * (n @ (n - op.I))


class DuffingTransmon(FockDevice, type_key="quchip.devices.transmon.duffing.DuffingTransmon"):
    """Transmon modelled as a weakly anharmonic Duffing oscillator.

    Parameters
    ----------
    freq : float
        Bare ``0 -> 1`` transition frequency ω in GHz. Must be positive. Can be
        a JAX tracer for sweeps / gradients.
    anharmonicity : float
        Anharmonicity α in GHz. Usually negative for superconducting transmons
        (for example ``-0.25`` GHz). Can be a JAX tracer.
    levels : int, default 3
        Fock-space truncation. Three levels suffice for leakage-aware
        single-qubit modelling. Increase it for higher-level physics (for
        example iSWAP-family gates through the ``|02>-|11>`` crossing).
    label : str | None, default None
        If omitted, auto-generated as ``duffing_{idx}`` with the shared
        labeling counter.
    T1 : float or None, default None
        Energy-relaxation time in ns. ``None`` disables T1 relaxation.
    T2 : float or None, default None
        Total 0-1 coherence time in ns, not a pure-dephasing time. If both are
        set, it must satisfy ``T2 <= 2*T1``. ``None`` disables T2 noise.
    thermal_occupation : float or None, default None
        Dimensionless mean bath occupation. ``None`` disables thermal
        absorption.

    References
    ----------
    Koch et al., *Phys. Rev. A* 76, 042319 (2007),
    https://doi.org/10.1103/PhysRevA.76.042319.

    Example
    -------
    >>> from quchip.devices import DuffingTransmon
    >>> q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, T1=30_000.0, T2=20_000.0)
    >>> len(q.collapse_operators()) >= 1
    True
    """

    _type_prefix: ClassVar[str] = "duffing"
    _default_levels: ClassVar[int] = 3
    tunable_param_names = ("freq", "anharmonicity")
    dressed_fit_target_fields = (
        ("freq", "freq"),
        ("anharmonicity", "anharmonicity"),
    )
    dressed_fit_param_names = ("freq", "anharmonicity")
    approximation = "Duffing expansion: cosine Josephson potential truncated at 4th order."
    computational = True

    freq: Scalar = parameter(default=UNBOUND, positive=True, unit="GHz", symbol=r"\omega")
    anharmonicity: Scalar = parameter(default=UNBOUND, unit="GHz", symbol=r"\alpha")

    def local_hamiltonian(self, op: LocalOps, p: Any) -> PhysicsExpr:
        """Return the local Duffing Hamiltonian.

        Parameters
        ----------
        op : LocalOps
            Fock operator namespace.
        p : ParameterNamespace
            Symbolic ``freq`` and ``anharmonicity`` values.
        """
        return duffing_expr(op, p.freq, p.anharmonicity)

    def physics_notes(self) -> list[str]:
        """Return the validity notes of the Duffing approximation."""
        notes = super().physics_notes()
        notes.append("Validity: transmon regime E_J/E_C ≳ 50; higher-order cosine terms dropped")
        return notes
