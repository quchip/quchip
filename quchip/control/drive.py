"""Classical control lines and their quantum Hamiltonian couplings.

A drive builds the complete scheduled analytic signal, then maps its physical
I/Q quadratures to target-local quantum operators. Control equipment can change
that signal before the Hamiltonian mapping. Projection, frames, approximation,
embedding, unit conversion, and conversion to backend operators remain engine responsibilities.

Conventions:

- Frequencies are in GHz. Times are in ns.
- Operators are returned in the local basis that the device defines, and the engine
  embeds them into the full chip Hilbert space.

References
----------
- Krantz et al., *A quantum engineer's guide to superconducting qubits*,
  APR 6, 021318 (2019): microwave control of transmons (Sec. IV).
- Koch et al., PRA 76, 042319 (2007): charge vs flux noise and drives
  in the transmon regime.
"""

from __future__ import annotations

import copy
import inspect
from typing import Any, ClassVar

from quchip.control.signal import AnalyticSignal
from quchip.declarative.dissipation import CollapseChannel, normalize_dissipation
from quchip.declarative.expr import ParameterNamespace, as_operator_expr
from quchip.declarative.ops import LocalOps
from quchip.declarative.parameters import (
    _synthesize_init,
    KeywordOnlyDeclarativeMeta,
    Parameter,
    constructor_field,
    parameter_fields,
    resolve_declared_params,
    resolve_declared_settings,
    serializable_value,
    setting_fields,
    validate_declared_fields,
    validate_sign,
)
from quchip.devices.base import BaseDevice
from quchip.devices.protocols import ChargeCoupled, FluxCoupled, PhaseCoupled
from quchip.utils.labeling import auto_label
from quchip.utils.registry import Registrable


def _device_operator_expr(device: Any, value: Any, *, name: str) -> Any:
    """Normalize a device capability into its local expression as the device defines it."""
    dimension = (
        device.local_space().dimension
        if hasattr(device, "local_space")
        else int(device.levels)
    )
    return as_operator_expr(
        value,
        labels=(device.label,),
        dims=(dimension,),
        name=name,
    )

def _synthesize_drive_init(cls: type["BaseDrive"]) -> Any:
    """Build a constructor from a target and the drive fields that the class defines."""
    trailing = tuple(
        inspect.Parameter(
            name,
            inspect.Parameter.KEYWORD_ONLY,
            default=inspect.Parameter.empty if spec.required else spec.default,
        )
        for name, spec in parameter_fields(cls).items()
    ) + tuple(
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY,
                          default=inspect.Parameter.empty if spec.required else spec.default)
        for name, spec in setting_fields(cls).items()
    ) + (
        inspect.Parameter("label", inspect.Parameter.KEYWORD_ONLY, default=None),
    )
    signature = inspect.Signature(
        (
            inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            inspect.Parameter("target", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None),
            *trailing,
        )
    )

    return _synthesize_init(
        cls, signature, BaseDrive.__init__,
        doc=f"Initialize {cls.__name__} from its target and fields.",
    )


class BaseDrive(Registrable, registry_root=True, metaclass=KeywordOnlyDeclarativeMeta):
    """Base class for classical control lines attached to one quantum target.

    Drives own their local Hamiltonian contribution. Without *label*, drives
    are auto-labelled from their ``_type_prefix`` (for example ``charge_0``,
    ``flux_0``). Subclasses are auto-registered for serialization through the
    shared :class:`~quchip.utils.registry.Registrable` mixin.

    Parameters
    ----------
    target : BaseDevice, BaseCoupling, str, or None
        Target accepted by the concrete drive. A :class:`DeviceDrive` targets a
        device and a :class:`CouplingDrive` a coupling. The target can be
        connected later or resolved by label through :class:`Chip`.
    label : str | None
        Optional explicit label; otherwise auto-generated.
    **params : Any
        Numerical parameters defined by the concrete drive class.

    Attributes
    ----------
    carrier_harmonic : int or None
        Class-level carrier of a pulse scheduled without ``freq``. An integer
        ``k`` gives the carrier ``k * chip.freq(target)``, which makes the
        drive's weight-``k`` operator bands static in the rotating frame at
        ``chip.freq(target)``. ``None``, the default, keeps such a pulse at
        baseband. Set it only when the drive's signal mapping makes that band
        co-rotating at a positive carrier. A coupling drive names no single
        target transition and keeps ``None``.

    Examples
    --------
    >>> from quchip import DuffingTransmon, ChargeDrive
    >>> q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3)
    >>> drive = ChargeDrive(target=q)
    >>> drive.device_label == q.label
    True
    """

    _type_prefix: ClassVar[str] = "drive"
    carrier_harmonic: ClassVar[int | None] = None

    target: Any = constructor_field(default=None, kw_only=False)
    label: Any = constructor_field(default=None, kw_only=True)

    __quchip_param_fields__: ClassVar[dict[str, Parameter]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        validate_declared_fields(cls)
        cls.__quchip_param_fields__ = parameter_fields(cls)
        if "__init__" not in cls.__dict__:
            cls.__init__ = _synthesize_drive_init(cls)  # type: ignore[method-assign]

    def __init__(
        self,
        target: Any | str | None = None,
        *,
        label: str | None = None,
        **params: Any,
    ) -> None:
        params = dict(params)
        settings = resolve_declared_settings(type(self), params)
        values = resolve_declared_params(
            type(self), params, fields=type(self).__quchip_param_fields__
        )
        self.label = label if label is not None else auto_label(type(self)._type_prefix)
        self._target: Any | str | None = None
        for name, value in settings.items():
            setattr(self, name, value)
        for name, value in values.items():
            setattr(self, name, value)
        if target is not None:
            if isinstance(target, str):
                self._target = target
            else:
                self.connect(target)

    def connect(self, target: Any) -> None:
        """Attach this device-drive implementation to *target*.

        If the drive was attached before, it is detached from the old device.
        :class:`CouplingDrive` overrides this handshake because couplings do
        not own connected-drive lists.

        Parameters
        ----------
        target : BaseDevice
            Device attached to this control line.
        """
        # A previously attached drive is removed from the old device's
        # `_connected_drives` list.
        old_target = self._target
        if old_target is not None and not isinstance(old_target, str) and old_target is not target:
            old_target._connected_drives = [d for d in old_target._connected_drives if d is not self]
        self._target = target
        target.connect(self)

    def parameter_values(self) -> dict[str, Any]:
        """Return drive-owned bindable values defined by the subclass."""
        return {name: getattr(self, name) for name in type(self).__quchip_param_fields__}

    def set_parameter_value(self, name: str, value: Any) -> None:
        """Apply one drive-owned value on an isolated drive copy.

        Parameters
        ----------
        name : str
            Name of a parameter that the drive class defines.
        value : Any
            Replacement value in the units defined for the parameter.
        """
        spec = type(self).__quchip_param_fields__.get(name)
        if spec is None:
            raise KeyError(name)
        validate_sign(name, spec, value)
        setattr(self, name, value)

    @property
    def device_label(self) -> str | None:
        """Label of the connected device, or ``None`` if unconnected."""
        target = self._target
        if target is None:
            return None
        return target if isinstance(target, str) else target.label

    @property
    def target_label(self) -> str | None:
        """Label of this drive's target, or ``None`` if unconnected.

        Device-target drives alias :attr:`device_label`.
        :class:`ParametricDrive` resolves its coupling target instead.
        """
        return self.device_label

    def dissipation(
        self,
        target: BaseDevice,
        op: LocalOps,
        p: ParameterNamespace,
    ) -> tuple[CollapseChannel, ...]:
        """Return target-local Lindblad channels contributed by this line.

        Parameters
        ----------
        target : BaseDevice
            Connected target device.
        op : LocalOps
            Target-local operators as the device defines them.
        p : ParameterNamespace
            Bound drive parameters.
        """
        _ = (target, op, p)
        return ()

    def _collapse_channels_with_paths(
        self,
        target: BaseDevice,
    ) -> tuple[tuple[CollapseChannel, tuple[str, ...]], ...]:
        """Normalize the line dissipation as defined and infer dependencies."""
        fields = type(self).__quchip_param_fields__
        op = LocalOps(target.label, target.local_space(), device=target)
        p = ParameterNamespace(f"drive.{self.label}", fields)
        bindings = {
            f"drive.{self.label}.{name}": getattr(self, name)
            for name in fields
        }
        return normalize_dissipation(
            self.dissipation(target, op, p),
            labels=(target.label,),
            dims=(target.local_space().dimension,),
            owner=self,
            scope=f"drive.{self.label}",
            allowed=fields,
            bindings=bindings,
        )

    def signal(self, pulse: Any, target: Any) -> AnalyticSignal:
        """Build the complete scheduled analytic signal for one pulse.

        Parameters
        ----------
        pulse : object
            Scheduled pulse record.
        target : object
            Connected drive target.
        """
        _ = target
        return AnalyticSignal.from_pulse(pulse)

    def hamiltonian(self, target: Any, signal: AnalyticSignal) -> Any:
        """Map a delivered signal to target-local quantum physics.

        Parameters
        ----------
        target : object
            Connected device or coupling.
        signal : AnalyticSignal
            Complete delivered classical signal.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement hamiltonian(target, signal)"
        )

    def physics_notes(self) -> list[str]:
        """Return human-readable statements of this drive's approximations.

        Subclasses append their physical coupling details to the shared target
        line. :meth:`Chip.physics_notes` aggregates these notes.
        """
        target = self.target_label if self.target_label is not None else "<unconnected>"
        return [f"Target: '{target}'"]

    def copy(self, *, target: BaseDevice | None = None) -> "BaseDrive":
        """Return a shallow copy, optionally rebound to a new target.

        Parameters
        ----------
        target : BaseDevice or None, default=None
            Replacement target; ``None`` leaves the copy unconnected.
        """
        cloned = copy.copy(self)
        cloned._target = None
        if target is not None:
            cloned.connect(target)
        return cloned

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a JSON-safe dictionary."""
        data = super().to_dict()
        for name, spec in type(self).__quchip_param_fields__.items():
            if spec.serialize:
                data[name] = serializable_value(getattr(self, name))
        for name, setting_spec in setting_fields(type(self)).items():
            if setting_spec.serialize:
                data[name] = getattr(self, name)
        data["target_label"] = self.target_label
        data["label"] = self.label
        return data

    @classmethod
    def _from_dict_payload(
        cls,
        d: dict[str, Any],
        target: Any | str | None = None,
    ) -> "BaseDrive":
        """Reconstruct a concrete drive, rebinding it to *target*.

        Shared by every standard drive whose only persisted state is its
        label and the fields that its class defines. The registry root's
        :meth:`from_dict` resolves the concrete class from the serialized
        ``type`` and forwards here.
        Subclasses with extra serialized state override :meth:`from_dict`.
        """
        allowed = {"type", "target_label", "label"}
        allowed.update(
            name
            for name, spec in cls.__quchip_param_fields__.items()
            if spec.serialize
        )
        allowed.update(
            name
            for name, spec in setting_fields(cls).items()
            if spec.serialize
        )
        unexpected = set(d) - allowed
        if unexpected:
            raise TypeError(
                f"Unsupported serialized fields for {cls.__name__}: "
                + ", ".join(sorted(unexpected))
            )
        params = {
            name: d[name]
            for name, spec in cls.__quchip_param_fields__.items()
            if spec.serialize and name in d
        }
        settings = {
            name: d[name]
            for name, spec in setting_fields(cls).items()
            if spec.serialize and name in d
        }
        return cls(target=target, label=d.get("label"), **params, **settings)

    def __repr__(self) -> str:
        attrs = []
        if self.target_label is not None:
            attrs.append(f"target={self.target_label!r}")
        return f"{type(self).__name__}({', '.join(attrs)})"


class DeviceDrive(BaseDrive, type_key="quchip.control.drive.DeviceDrive"):
    """Drive base for a device-local Hamiltonian contribution.

    Subclasses must implement :meth:`hamiltonian` and accept a compatible
    device capability such as charge, phase, or flux coupling.

    Parameters
    ----------
    target : BaseDevice or str, optional
        Device object or label. Labels resolve when the drive is connected to a chip.
    label : str, optional
        Drive label.
    """


class CouplingDrive(BaseDrive, type_key="quchip.control.drive.CouplingDrive"):
    """Drive base for a two-endpoint coupling Hamiltonian.

    Subclasses implement :meth:`hamiltonian` for the coupling physics they
    accept. The base class imposes no parametric-interaction requirement.

    Parameters
    ----------
    target : BaseCoupling or str, optional
        Coupling object or label.
    label : str, optional
        Drive label.
    """

    @property
    def device_label(self) -> None:
        """Return ``None`` because a coupling drive has no device target."""
        return None

    @property
    def target_label(self) -> str | None:
        """Label of the connected coupling, if any."""
        target = self._target
        if target is None:
            return None
        return target if isinstance(target, str) else target.label

    def connect(self, target: Any) -> None:
        """Attach this line to a coupling without a device-side handshake.

        Parameters
        ----------
        target : BaseCoupling
            Coupling attached to this control line.
        """
        self._target = target


class ChargeDrive(DeviceDrive, type_key="quchip.control.drive.ChargeDrive"):
    r"""Microwave charge drive on a transmon-like device.

    Contributes the charge-coupling Hamiltonian

    .. math::

       H_d(t) = \epsilon(t)\, \hat Q

    with :math:`\epsilon(t)` the in-phase quadrature of the complete delivered
    classical signal. :math:`\hat Q` is the device's
    ``charge_coupling_operator()``, which capacitive couplings also use. It is
    :math:`i(\hat a^\dagger - \hat a)` on a Fock device, the charge operator of
    Krantz et al., APR 6, 021318 (2019), Eq. 77, with the sign
    :math:`[\varphi, n] = +i` of Koch et al., PRA 76, 042319 (2007), Eq. 3.4.
    The in-phase quadrature multiplies :math:`\cos\omega t`, where Krantz et
    al. put the I channel on the sine (Eqs. 85–88). A pulse scheduled without
    ``freq`` takes the carrier ``chip.freq(target)``, the dressed ``0 -> 1``
    frequency.

    Examples
    --------
    >>> from quchip import DuffingTransmon, ChargeDrive
    >>> q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3)
    >>> drive = ChargeDrive(target=q)
    >>> drive.target_label == q.label
    True

    Parameters
    ----------
    target : BaseDevice or str, optional
        Charge-coupled device or label.
    label : str, optional
        Drive label.
    """

    _type_prefix: ClassVar[str] = "charge"
    carrier_harmonic: ClassVar[int | None] = 1

    def hamiltonian(self, device: Any, signal: AnalyticSignal) -> Any:
        """Return the charge-coupling Hamiltonian in the device-local basis.

        Parameters
        ----------
        device : BaseDevice
            Connected charge-coupled device.
        signal : AnalyticSignal
            Delivered classical signal.
        """
        if not isinstance(device, ChargeCoupled):
            raise TypeError(
                f"ChargeDrive requires {type(device).__name__} to define "
                "charge_coupling_operator()."
            )
        return signal.i * _device_operator_expr(
            device,
            device.charge_coupling_operator(),
            name=rf"\hat H_{{charge,{getattr(device, 'label')}}}",
        )

    def physics_notes(self) -> list[str]:
        """Describe the charge operator and delivered I-quadrature convention."""
        return super().physics_notes() + [
            "Drive coupling: delivered in-phase signal times the device charge operator"
        ]


class PhaseDrive(DeviceDrive, type_key="quchip.control.drive.PhaseDrive"):
    r"""Microwave phase drive coupling to :math:`\hat a + \hat a^\dagger`.

    Same carrier machinery as :class:`ChargeDrive` but with an in-phase (rather
    than quadrature) coupling. It is useful for modeling phase-noise channels
    or drives whose physical coupling is already referenced to the field
    quadrature. See Krantz et al. 2019, Sec. IV.A for the two conventions.
    A pulse scheduled without ``freq`` takes the carrier
    ``chip.freq(target)``.

    Parameters
    ----------
    target : BaseDevice or str, optional
        Phase-coupled device or label.
    label : str, optional
        Drive label.
    """

    _type_prefix: ClassVar[str] = "phase"
    carrier_harmonic: ClassVar[int | None] = 1

    def hamiltonian(self, device: Any, signal: AnalyticSignal) -> Any:
        """Return the phase-coupling Hamiltonian in the device-local basis.

        Parameters
        ----------
        device : BaseDevice
            Connected phase-coupled device.
        signal : AnalyticSignal
            Delivered classical signal.
        """
        if not isinstance(device, PhaseCoupled):
            raise TypeError(
                f"PhaseDrive requires {type(device).__name__} to define "
                "phase_coupling_operator()."
            )
        return signal.i * _device_operator_expr(
            device,
            device.phase_coupling_operator(),
            name=rf"\hat H_{{phase,{getattr(device, 'label')}}}",
        )

    def physics_notes(self) -> list[str]:
        """Describe the phase operator and delivered I-quadrature convention."""
        return super().physics_notes() + [
            "Drive coupling: delivered in-phase signal times the device phase operator"
        ]


class FluxDrive(DeviceDrive, type_key="quchip.control.drive.FluxDrive"):
    r"""Real-valued flux drive coupling to :math:`\hat n`.

    The in-phase quadrature of the delivered signal modulates the device
    frequency through its flux-coupling operator (Koch et al. 2007, Sec. II;
    Krantz et al. 2019, Sec. V.A on flux tunability). A pulse scheduled
    without ``freq`` stays at baseband.

    Examples
    --------
    >>> from quchip import DuffingTransmon, FluxDrive
    >>> q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3)
    >>> flux = FluxDrive(target=q)
    >>> flux.target_label == q.label
    True

    Parameters
    ----------
    target : BaseDevice or str, optional
        Flux-coupled device or label.
    label : str, optional
        Drive label.
    """

    _type_prefix: ClassVar[str] = "flux"

    def hamiltonian(self, device: Any, signal: AnalyticSignal) -> Any:
        """Return the flux-coupling Hamiltonian in the device-local basis.

        Parameters
        ----------
        device : BaseDevice
            Connected flux-tunable device.
        signal : AnalyticSignal
            Delivered baseband flux signal.
        """
        if not isinstance(device, FluxCoupled):
            raise TypeError(
                f"FluxDrive requires {type(device).__name__} to define "
                "flux_coupling_operator()."
            )
        return signal.i * _device_operator_expr(
            device,
            device.flux_coupling_operator(),
            name=rf"\hat H_{{flux,{getattr(device, 'label')}}}",
        )

    def physics_notes(self) -> list[str]:
        """Describe the flux operator and delivered I-quadrature convention."""
        return super().physics_notes() + [
            "Drive coupling: delivered in-phase signal times the device flux operator"
        ]


class ParametricDrive(CouplingDrive, type_key="quchip.control.drive.ParametricDrive"):
    """Control line pumping a modulable coupling's strength δ(t) in GHz.

    Targets a coupling (object or label string). Labels late-bind through
    :meth:`Chip.connect`. The scheduled envelope is the real amplitude
    ``A(t)``. With an explicit carrier, the pump is
    ``δ(t) = A(t)·cos(2π·freq·t - phase)``. If ``freq`` is omitted, the pump is
    carrier-free and ``δ(t) = A(t)`` directly. Approximation belongs to the
    chip's selected engine strategy, not to the drive.

    Accepted couplings implement
    :meth:`~quchip.declarative.models.CouplingModel.parametric_interaction`. A
    static coupling raises ``TypeError`` naming the hook.

    Parameters
    ----------
    target : BaseCoupling | str
        Modulable coupling to pump, given as the coupling object or its label.
        A string label late-binds to the coupling instance through
        :meth:`Chip.connect`.
    label : str | None
        Optional explicit label; otherwise auto-generated from
        ``"parametric"``.

    Raises
    ------
    TypeError
        *coupling* does not implement
        :meth:`~quchip.declarative.models.CouplingModel.parametric_interaction`
        (a static coupling), or an unexpected keyword argument is passed.
    """

    _type_prefix: ClassVar[str] = "parametric"

    def __repr__(self) -> str:
        """Return a compact pump-line summary naming the coupling."""
        return f"{type(self).__name__}(label='{self.label}', coupling='{self.target_label}')"

    def connect(self, coupling: Any) -> None:
        """Attach this line after confirming that the coupling is modulable.

        Parameters
        ----------
        coupling : BaseCoupling
            Coupling that implements ``parametric_interaction``.
        """
        _probe_modulable(coupling)
        self._target = coupling

    def hamiltonian(self, coupling: Any, signal: AnalyticSignal) -> Any:
        """Return the delivered pump times the coupling's parametric term.

        Parameters
        ----------
        coupling : BaseCoupling
            Connected modulable coupling.
        signal : AnalyticSignal
            Delivered pump signal.
        """
        operator = coupling._bind_parametric_interaction()
        if operator is None:
            raise TypeError(
                f"{type(coupling).__name__} is not modulable: its "
                "parametric_interaction() hook returns None."
            )
        return signal.i * operator

    def physics_notes(self) -> list[str]:
        """Describe the edge-pump convention recorded for this drive."""
        return super().physics_notes() + [
            "Edge pump: delivered in-phase signal multiplies the coupling's parametric structure"
        ]

def _probe_modulable(coupling: Any) -> None:
    """Raise the teaching TypeError when *coupling* declines the parametric hook."""
    from quchip.declarative.models import _symbolic_parameters
    from quchip.declarative.ops import EndpointOps
    probe = getattr(coupling, "parametric_interaction", None)
    expr = None
    if probe is not None:
        if getattr(coupling, "is_resolved", False):
            expr = coupling._bind_parametric_interaction()
        else:
            from quchip.devices.spaces import FockSpace

            expr = probe(
                EndpointOps(label=coupling.device_a_label, space=FockSpace(2)),
                EndpointOps(label=coupling.device_b_label, space=FockSpace(2)),
                _symbolic_parameters(coupling),
            )
    if expr is None:
        raise TypeError(
            f"{type(coupling).__name__} is not modulable: its parametric_interaction() hook "
            "returns None. Implement parametric_interaction() on "
            "the coupling (see CouplingModel), or use a modulable coupling such as TunableCapacitive."
        )
