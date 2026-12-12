"""Transmon defined in a finite integer-charge basis."""

from __future__ import annotations

import warnings
from typing import Any, Literal

import jax.numpy as jnp

from quchip.declarative.expr import PhysicsExpr
from quchip.declarative.ops import LocalOps
from quchip.declarative.parameters import UNBOUND, Scalar, parameter
from quchip.devices.energy_basis import CircuitBasisDevice
from quchip.devices.spaces import ChargeSpace
from quchip.utils.jax_utils import maybe_concrete_scalar
from quchip.utils.stack import user_stacklevel
from quchip.utils.warning_categories import AccuracyWarning


class ChargeBasisTransmon(CircuitBasisDevice, type_key="quchip.devices.transmon.charge_basis.ChargeBasisTransmon"):
    r"""Transmon with its Hamiltonian defined in the integer-charge basis.

    Its Hamiltonian is :math:`4E_C(n-n_g)^2-E_J\cos\varphi` in
    ordinary GHz.

    Some charge elements between levels that are not neighbours, such as
    ``0 <-> 3``, are small in the transmon regime and are not zero, and
    ``RWA()`` drops their bands in a coupling to an oscillator. Use
    ``Exact()`` when a coupled mode is near such a transition or when
    :math:`E_J/E_C` is small.

    Parameters
    ----------
    E_C, E_J : float
        Positive charging and Josephson energies in GHz.
    n_g : float, default 0.0
        Offset charge in Cooper-pair units.
    levels : int or None, default None
        Number of projected eigenstates, required when ``basis="eigen"``.
        ``None`` uses the native dimension for the native basis.
    label : str or None, default None
        Device label.
    num_basis : int, keyword-only, default 61
        Odd integer-charge basis size, at least 3.
    basis : {None, "native", "eigen"}, keyword-only
        Requested solver basis. ``None`` inherits the chip policy and uses
        native basis for standalone resolution. ``native`` keeps the charge
        basis, and ``eigen`` projects onto ``levels`` energy states.
    collapse_model : {"fermi_golden", "ladder"}, default "fermi_golden"
        Relaxation construction. When ``T1`` is set, Fermi-golden-rule
        relaxation requires ``coupling_channel="charge"``.
    coupling_channel : {None, "charge"}, default None
        Physical operator for matrix-element relaxation. Only ``"charge"``
        is supported and selects the device's own charge operator :math:`n`.
    collapse_rate_threshold : float, default 1e-8
        Non-negative dimensionless cutoff on squared matrix-element ratios
        relative to the selected ``0 -> 1`` transition.
    T1, T2 : float or None
        Relaxation and dephasing times in ns. ``None`` disables each channel.
    thermal_occupation : float or None
        Mean thermal occupation (dimensionless). ``None`` disables thermal
        absorption.
    noise : keyword arguments
        The concrete constructor accepts inherited noise fields as keyword
        arguments.

    References
    ----------
    See Koch et al., *Phys. Rev. A* 76, 042319 (2007),
    https://doi.org/10.1103/PhysRevA.76.042319.
    """

    _type_prefix = "charge_basis_transmon"
    tunable_param_names = ("E_C", "E_J", "n_g")
    approximation = (
        "Exact diagonalization in a finite integer-charge basis; "
        "accuracy is governed by num_basis."
    )
    coupling_channels = ("charge",)
    _odd_basis = True
    _grid_note = "Integer-charge basis: {num_basis} states"
    E_C: Scalar = parameter(default=UNBOUND, positive=True, unit="GHz", symbol="E_C")
    E_J: Scalar = parameter(default=UNBOUND, positive=True, unit="GHz", symbol="E_J")
    n_g: Scalar = parameter(default=0.0, symbol="n_g")

    def __init__(
        self,
        E_C: Scalar,
        E_J: Scalar,
        n_g: Scalar = 0.0,
        levels: int | None = None,
        label: str | None = None,
        *,
        num_basis: int = 61,
        basis: Literal["native", "eigen"] | None = None,
        collapse_model: Literal["fermi_golden", "ladder"] = "fermi_golden",
        coupling_channel: Literal["charge"] | None = None,
        collapse_rate_threshold: float = 1e-8,
        **noise: Any,
    ) -> None:
        self._set_basis(levels, num_basis, basis, collapse_model, coupling_channel, collapse_rate_threshold,
                        noise.get("T1"))
        super().__init__(
            levels=num_basis,
            label=label,
            E_C=E_C,
            E_J=E_J,
            n_g=n_g,
            **noise,
        )

    def local_space(self) -> ChargeSpace:
        """Return the integer-charge space that the device defines."""
        return ChargeSpace(self.num_basis)

    def local_hamiltonian(self, op: LocalOps, p: Any) -> PhysicsExpr:
        """Return the charge-basis transmon Hamiltonian.

        Parameters
        ----------
        op : LocalOps
            Charge-space operator namespace.
        p : ParameterNamespace
            Symbolic ``E_C``, ``E_J`` and ``n_g`` values.
        """
        shifted_charge = op.n - p.n_g * op.I
        return 4.0 * p.E_C * (shifted_charge @ shifted_charge) - p.E_J * op.cos_phi

    def phase_coupling_operator(self) -> Any:
        """Return sin(phi) in the charge basis that the device defines."""
        return jnp.asarray(self.local_space().matrix("sin_phi"))

    def tunable_param_bounds(self, name: str, value: float) -> tuple[float, float]:
        """Return physical bounds for a tunable parameter.

        Parameters
        ----------
        name : str
            Tunable parameter name.
        value : float
            Concrete optimizer seed.
        """
        if name == "n_g":
            return (-0.5, 0.5)
        return super().tunable_param_bounds(name, value)

    def physics_notes(self) -> list[str]:
        notes = super().physics_notes()
        cutoff = (self.num_basis - 1) // 2
        notes.append(f"Integer charge basis: n in [-{cutoff}, +{cutoff}]")
        notes.append("The phase channel is sin(phi); phi itself is not single-valued in this basis")
        return notes

    @classmethod
    def from_frequency(
        cls,
        freq: float,
        anharmonicity: float,
        n_g: float = 0.0,
        levels: int | None = None,
        label: str | None = None,
        *,
        num_basis: int = 61,
        basis: Literal["native", "eigen"] | None = None,
        **kwargs: Any,
    ) -> "ChargeBasisTransmon":
        """Construct from the leading transmon-regime inversion.

        Parameters
        ----------
        freq, anharmonicity : float
            Calibrated transition and anharmonicity in GHz.
        n_g : float, default 0.0
            Offset charge in Cooper-pair units.
        levels : int or None, default None
            Projected eigenstate count.
        label : str or None, default None
            Device label.
        num_basis : int, keyword-only, default 61
            Odd charge-basis dimension.
        basis : {None, "native", "eigen"}, keyword-only
            Basis policy.
        **kwargs : Any
            Noise and other constructor keyword arguments.
        """
        E_C = -anharmonicity
        E_J = (freq + E_C) ** 2 / (8.0 * E_C)
        ratio = maybe_concrete_scalar(E_J / E_C)
        if ratio is not None and ratio < 20.0:
            warnings.warn(f"from_frequency() gives E_J/E_C = {ratio:.1f}, below the transmon regime (20), where its "
                          "formulas lose accuracy. Pass E_C and E_J instead.", AccuracyWarning,
                          stacklevel=user_stacklevel())
        return cls(
            E_C=E_C,
            E_J=E_J,
            n_g=n_g,
            levels=levels,
            label=label,
            num_basis=num_basis,
            basis=basis,
            **kwargs,
        )
