"""Fluxonium defined on a finite phase grid."""

from __future__ import annotations

from math import pi
from typing import Any, ClassVar, Literal

import jax.numpy as jnp

from quchip.declarative.expr import PhysicsExpr
from quchip.declarative.ops import LocalOps
from quchip.declarative.parameters import UNBOUND, Scalar, parameter
from quchip.devices.energy_basis import CircuitBasisDevice
from quchip.devices.spaces import PhaseGridSpace


class Fluxonium(CircuitBasisDevice, type_key="quchip.devices.fluxonium.Fluxonium"):
    r"""Fluxonium in a finite phase-grid basis.

    The native Hamiltonian is
    :math:`4E_C n^2 + E_L(\varphi+2\pi\varphi_{ext})^2/2
    -E_J\cos\varphi` in ordinary GHz.

    The chip's default ``RWA()`` keeps bands whose energy-level index weights
    sum to zero, so it can discard near-resonant transitions of this uneven
    spectrum. Compare with ``Exact()``, or list every band to keep in
    ``RWA(keep_bands=...)``, which replaces the default selection. A chip that
    couples a fluxonium and sets no approximation warns about this default.

    Parameters
    ----------
    E_C, E_J, E_L : float
        Positive charging, Josephson, and inductive energies in GHz.
    phi_ext : float, default 0.0
        External reduced flux :math:`\Phi_{ext}/\Phi_0`.
    levels : int or None, default None
        Number of eigenstates projected into the chip, required when
        ``basis="eigen"``. ``None`` uses the native dimension for the native
        basis.
    label : str or None, default None
        Device label.
    num_basis : int, keyword-only, default 400
        Odd-or-even phase-grid size, at least 3.
    phi_max : float, keyword-only, default 5*pi
        Positive half-width of the phase grid.
    basis : {None, "native", "eigen"}, keyword-only
        Requested solver basis. ``None`` inherits the chip policy and uses the
        native basis for standalone resolution. ``native`` keeps the phase
        grid, and ``eigen`` projects onto ``levels`` energy states.
    collapse_model : {"fermi_golden", "ladder"}, default "fermi_golden"
        Relaxation construction. If ``T1`` is set, the Fermi-golden-rule option
        requires a ``coupling_channel``.
    coupling_channel : {None, "charge", "flux"}, default None
        Physical operator used for matrix-element relaxation: ``"charge"``
        selects :math:`n`, and ``"flux"`` selects :math:`\varphi`.
    collapse_rate_threshold : float, default 1e-8
        Non-negative dimensionless cutoff on squared matrix-element ratios
        relative to the selected ``0 -> 1`` transition.
    T1, T2 : float or None
        Relaxation and dephasing times in ns. ``None`` disables each channel.
    thermal_occupation : float or None
        Mean thermal occupation (dimensionless). ``None`` disables thermal
        absorption.
    noise : keyword arguments
        The constructor also accepts these inherited noise fields as keyword
        arguments for compatibility with the declarative device API.

    References
    ----------
    See Manucharyan et al., *Science* 326, 113 (2009),
    https://doi.org/10.1126/science.1175552, for the fluxonium Hamiltonian.
    """

    _type_prefix = "fluxonium"
    tunable_param_names = ("E_C", "E_J", "E_L", "phi_ext")
    approximation = (
        "Finite phase-grid model with a second-order charge kinetic operator; "
        "accuracy is governed by num_basis and phi_max."
    )
    _warn_on_default_rwa: ClassVar[bool] = True
    structural_setting_names = (*CircuitBasisDevice.structural_setting_names, "phi_max")
    _grid_fields = ("num_basis", "phi_max")
    _grid_note = "Phase grid: {num_basis} points over [-{phi_max:.3g}, {phi_max:.3g})"
    E_C: Scalar = parameter(default=UNBOUND, positive=True, unit="GHz", symbol="E_C")
    E_J: Scalar = parameter(default=UNBOUND, positive=True, unit="GHz", symbol="E_J")
    E_L: Scalar = parameter(default=UNBOUND, positive=True, unit="GHz", symbol="E_L")
    phi_ext: Scalar = parameter(default=0.0, symbol=r"\varphi_{\mathrm{ext}}")

    def __init__(
        self,
        E_C: Scalar,
        E_J: Scalar,
        E_L: Scalar,
        phi_ext: Scalar = 0.0,
        levels: int | None = None,
        label: str | None = None,
        *,
        num_basis: int = 400,
        phi_max: float = 5.0 * pi,
        basis: Literal["native", "eigen"] | None = None,
        collapse_model: Literal["fermi_golden", "ladder"] = "fermi_golden",
        coupling_channel: Literal["charge", "flux"] | None = None,
        collapse_rate_threshold: float = 1e-8,
        **noise: Any,
    ) -> None:
        self._set_basis(levels, num_basis, basis, collapse_model, coupling_channel, collapse_rate_threshold,
                        noise.get("T1"))
        if phi_max <= 0:
            raise ValueError(f"phi_max must be positive, got {phi_max}")
        self.phi_max = phi_max
        super().__init__(
            levels=num_basis,
            label=label,
            E_C=E_C,
            E_J=E_J,
            E_L=E_L,
            phi_ext=phi_ext,
            **noise,
        )

    def local_space(self) -> PhaseGridSpace:
        """Return the device's own finite phase-grid space."""
        return PhaseGridSpace(points=self.num_basis, extent=self.phi_max)

    def local_hamiltonian(self, op: LocalOps, p: Any) -> PhysicsExpr:
        """Return the native fluxonium Hamiltonian in ordinary GHz.

        Parameters
        ----------
        op : LocalOps
            Phase-grid operator namespace.
        p : ParameterNamespace
            Symbolic ``E_C``, ``E_J``, ``E_L`` and ``phi_ext`` values.
        """
        shifted_phase = op.phi + (2.0 * pi) * p.phi_ext * op.I
        return (
            4.0 * p.E_C * op.n2
            + 0.5 * p.E_L * (shifted_phase @ shifted_phase)
            - p.E_J * op.cos_phi
        )

    def phase_coupling_operator(self) -> Any:
        """Return the phase operator that the device defines."""
        return jnp.asarray(self.local_space().matrix("phi"))

    def flux_coupling_operator(self) -> Any:
        """Return the flux-line phase operator that the device defines."""
        return self.phase_coupling_operator()

    def _validate_param_write(self, name: str, value: Any) -> None:
        super()._validate_param_write(name, value)
        if name == "phi_max" and value <= 0:
            raise ValueError(f"phi_max must be positive, got {value}")

    def physics_notes(self) -> list[str]:
        notes = super().physics_notes()
        notes.append("Charge kinetic term uses a second-order centered finite difference")
        return notes
