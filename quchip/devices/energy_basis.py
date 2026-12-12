"""Devices that relax between, and couple through, the isolated energy states of their own Hamiltonian."""

from __future__ import annotations

from abc import abstractmethod
from operator import index
from typing import Any, ClassVar, Literal, Self

import jax.numpy as jnp

from quchip.declarative.dissipation import CollapseChannel
from quchip.declarative.models import DeviceModel
from quchip.devices.base import BaseDevice
from quchip.devices.spaces import LocalSpace
from quchip.utils.jax_utils import maybe_concrete_scalar, squared_magnitude

RELAXATION_FIELDS = ("collapse_model", "coupling_channel", "collapse_rate_threshold")


def _validate_relaxation(
    collapse_model: Any, coupling_channel: Any, T1: Any, collapse_rate_threshold: Any = 0.0,
    channels: tuple[str, ...] | None = None,
) -> None:
    """Check the relaxation options of an energy-basis device. ``channels=None`` skips the channel names."""
    if collapse_model not in ("fermi_golden", "ladder"):
        raise ValueError(f"collapse_model must be 'fermi_golden' or 'ladder', got {collapse_model!r}.")
    if channels is not None and coupling_channel not in (None, *channels):
        raise ValueError(f"coupling_channel must be one of {channels} or None, got {coupling_channel!r}.")
    if collapse_model == "fermi_golden" and T1 is not None and coupling_channel is None:
        raise ValueError("coupling_channel is required when T1 uses matrix-element relaxation.")
    if collapse_rate_threshold < 0:
        raise ValueError("collapse_rate_threshold must be non-negative.")


class EnergyBasisRelaxation(BaseDevice):
    """Base of a device whose relaxation and dephasing act between its isolated energy states.

    ``collapse_model="fermi_golden"`` gives each downward transition the rate
    ``|<l|O|u>|^2 / |<0|O|1>|^2 / T1`` for the operator ``O`` that
    ``coupling_channel`` selects, and drops ratios below
    ``collapse_rate_threshold``. ``"ladder"`` uses an ideal ladder operator in
    the energy basis.
    """

    coupling_channels: ClassVar[tuple[str, ...]] = ("charge", "flux")
    collapse_model: Literal["fermi_golden", "ladder"]
    coupling_channel: Literal["charge", "flux"] | None
    collapse_rate_threshold: float

    def _set_relaxation(self, collapse_model: Any, coupling_channel: Any, collapse_rate_threshold: Any,
                        T1: Any) -> None:
        _validate_relaxation(collapse_model, coupling_channel, T1, collapse_rate_threshold, self.coupling_channels)
        self.collapse_model = collapse_model
        self.coupling_channel = coupling_channel
        self.collapse_rate_threshold = collapse_rate_threshold

    def _validate_param_write(self, name: str, value: Any) -> None:
        super()._validate_param_write(name, value)
        if name in ("T1", *RELAXATION_FIELDS):
            current = {"T1": self.T1, **{field: getattr(self, field) for field in RELAXATION_FIELDS}, name: value}
            _validate_relaxation(current["collapse_model"], current["coupling_channel"], current["T1"],
                                current["collapse_rate_threshold"], self.coupling_channels)

    def dissipation(self, op: Any, p: Any) -> tuple[CollapseChannel, ...]:
        """Return the relaxation and dephasing channels between the retained energy states.

        Parameters
        ----------
        op : LocalOps
            Local operator namespace, unused because the energy basis defines the channels.
        p : ParameterNamespace
            Symbolic noise parameters.
        """
        del op
        ladder = self.collapse_model == "ladder"
        relaxation = self.T1 is not None or (ladder and self.thermal_occupation is not None)
        dephasing = self._dephasing_rate(self.T1, self.T2) is not None
        if not relaxation and not dephasing:
            return ()
        record = self._eigen_basis(self.projection_levels or self.local_space().dimension)
        vectors = record.energy_vectors
        transitions: list[tuple[Any, Any]] = []
        if relaxation and ladder:
            lower = jnp.diag(jnp.sqrt(jnp.arange(1, record.resolved_dim)), 1).astype(jnp.complex128)
            transitions.append((vectors @ lower @ vectors.conj().T, 1.0 / p.T1 if self.T1 is not None else 1.0))
        elif relaxation:
            physical = (
                self.phase_coupling_operator()  # type: ignore[attr-defined]
                if self.coupling_channel == "flux"
                else self.charge_coupling_operator()  # type: ignore[attr-defined]
            )
            matrix_elements = vectors.conj().T @ physical @ vectors
            normalization = squared_magnitude(matrix_elements[0, 1])
            norm_concrete = maybe_concrete_scalar(normalization)
            if norm_concrete is not None and norm_concrete < 1e-24:
                raise ValueError("The selected coupling_channel has a dark 0-to-1 transition.")
            for upper in range(1, record.resolved_dim):
                for lower_index in range(upper):
                    rate_ratio = squared_magnitude(matrix_elements[lower_index, upper]) / normalization
                    ratio_concrete = maybe_concrete_scalar(rate_ratio)
                    if ratio_concrete is not None and ratio_concrete < self.collapse_rate_threshold:
                        continue
                    down = jnp.outer(vectors[:, lower_index], vectors[:, upper].conj())
                    transitions.append((down, rate_ratio / p.T1))
        occupation = None
        if self.thermal_occupation is not None:
            # A concrete zero stays exact, so the absorption rate is an exact zero.
            occupation = 0.0 if maybe_concrete_scalar(self.thermal_occupation) == 0.0 else p.thermal_occupation
        channels = [
            channel
            for down, rate in transitions
            for channel in self._emission_channels(
                rate, occupation, down, down.conj().T,
                emission_name="matrix_element_emission", absorption_name="matrix_element_absorption",
            )
        ]
        if dephasing:
            rate = 1.0 / p.T2
            if self.T1 is not None:
                rate = rate - 1.0 / (2.0 * p.T1)
            channels.append(CollapseChannel(record.authored_level_operator(), 2.0 * rate, "pure_dephasing"))
        return tuple(channels)


class CircuitBasisDevice(EnergyBasisRelaxation, DeviceModel):
    """Base of a circuit device defined in a finite basis of ``num_basis`` states and projected onto its energy states.

    The device's own basis holds ``num_basis`` states. ``levels`` is the number
    of energy states that ``basis="eigen"`` keeps, and ``to_dict`` saves it as
    ``levels``.
    """

    computational = True
    requires_projection_levels: ClassVar[bool] = True
    structural_setting_names: ClassVar[tuple[str, ...]] = ("num_basis", "basis", "projection_levels",
                                                           *RELAXATION_FIELDS)
    # Each subclass writes its own constructor, so this class takes no synthesized one.
    __init__ = DeviceModel.__init__

    #: Settings saved after ``num_basis`` and before ``basis``.
    _grid_fields: ClassVar[tuple[str, ...]] = ("num_basis",)
    #: Whether the basis size must be odd.
    _odd_basis: ClassVar[bool] = False
    #: Description of the basis for the truncation note, formatted with the device's attributes.
    _grid_note: ClassVar[str] = ""

    @abstractmethod
    def local_space(self) -> LocalSpace: ...

    def _set_basis(self, levels: int | None, num_basis: int, basis: Any, collapse_model: Any, coupling_channel: Any,
                   collapse_rate_threshold: Any, T1: Any) -> None:
        self._check_num_basis(num_basis)
        self._validate_basis_request(basis=basis, levels=levels, native_dimension=num_basis)
        self._set_relaxation(collapse_model, coupling_channel, collapse_rate_threshold, T1)
        self.num_basis = num_basis
        self.basis = basis
        self.projection_levels = levels

    def _check_num_basis(self, value: Any) -> None:
        if index(value) < 3 or (self._odd_basis and value % 2 == 0):
            raise ValueError(f"num_basis must be {'an odd integer ' if self._odd_basis else ''}>= 3, got {value}")

    def _basis_record(self) -> Any:
        return self._eigen_basis(self.projection_levels or min(10, self.num_basis))

    @property
    def freq(self) -> Any:
        """Return the isolated 0-to-1 transition in GHz."""
        energies = self._basis_record().energies
        return energies[1] - energies[0]

    def eigenenergies(self) -> Any:
        """Return isolated energies shifted to zero at the ground state."""
        energies = self._basis_record().energies
        return energies - energies[0]

    def eigenvectors(self) -> Any:
        """Return the isolated energy-ordered eigenvectors in the device's own basis."""
        return self._basis_record().energy_vectors

    def charge_coupling_operator(self) -> Any:
        """Return the charge operator that the device defines."""
        return jnp.asarray(self.local_space().matrix("n"))

    def _validate_param_write(self, name: str, value: Any) -> None:
        super()._validate_param_write(name, value)
        if name == "num_basis":
            self._check_num_basis(value)
            if self.projection_levels is not None and self.projection_levels > value:
                raise ValueError(f"num_basis cannot be smaller than levels ({self.projection_levels}).")

    def _truncation_note(self) -> str:
        policy = self.basis or "inherits chip (native when standalone)"
        return (f"{self._grid_note.format_map(vars(self))}; solver basis: {policy}; "
                f"retained levels: {self.projection_levels}")

    def to_dict(self) -> dict[str, Any]:
        data = self._saved_device_fields()
        data.update({name: getattr(self, name) for name in self._grid_fields})
        data.update(basis=self.basis, levels=self.projection_levels,
                    **{name: getattr(self, name) for name in RELAXATION_FIELDS})
        return data

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        """Reconstruct the device from :meth:`to_dict` output.

        Parameters
        ----------
        d : mapping
            Serialized device record.
        """
        names = (*cls.__quchip_param_fields__, *cls._grid_fields, "basis", "levels", "label", *RELAXATION_FIELDS)
        return cls(**{name: d[name] for name in names if name in d})._restore_reference_freq(d)
