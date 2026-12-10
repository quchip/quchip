"""Metadata of defined parameters, synthesized ``__init__`` signatures, and validation."""

from __future__ import annotations

import inspect
from abc import ABCMeta
from dataclasses import dataclass
from typing import Any, Callable, TypeAlias, TypeVar, dataclass_transform

from quchip.utils.jax_utils import maybe_concrete_scalar
from quchip.utils.values import copy_value

Scalar: TypeAlias = Any


class _Unbound:
    """Marker for a defined parameter that has no current numerical value."""

    def __repr__(self) -> str:
        return "unbound"

    def __deepcopy__(self, memo: dict[int, Any]) -> _Unbound:
        return self


UNBOUND = _Unbound()
_DEFAULT_OMITTED = object()


@dataclass(frozen=True)
class Parameter:
    """Metadata for a defined parameter's validation and serialization.

    Sign constraints apply to concrete scalars. Traced values pass unchecked.

    Parameters
    ----------
    default : Any, default ``UNBOUND``
        Constructor default. ``UNBOUND`` makes the field required.
    positive, nonnegative : bool, default False
        Reject concrete values outside the selected sign constraint.
    serialize : bool, default True
        Include the field in serialized model data.
    unit, symbol : str or None
        Display metadata for units and mathematical notation.
    noise, kw_only, required : bool
        Mark noise fields, force keyword-only construction, or require a value.
    """

    default: Any = UNBOUND
    positive: bool = False
    nonnegative: bool = False
    serialize: bool = True
    unit: str | None = None
    symbol: str | None = None
    noise: bool = False
    kw_only: bool = False
    required: bool = False


@dataclass(frozen=True)
class Setting:
    """Metadata for a serialized, non-traceable structural model choice.

    Parameters
    ----------
    default : Any, default ``UNBOUND``
        Structural default. ``UNBOUND`` makes the setting required.
    serialize : bool, default True
        Include the setting in serialized model data.
    kw_only : bool, default True
        Must stay true because settings are structural choices.
    """

    default: Any = UNBOUND
    serialize: bool = True
    kw_only: bool = True

    @property
    def required(self) -> bool:
        return self.default is UNBOUND


@dataclass(frozen=True)
class _ConstructorField:
    """Runtime marker removed after static constructor inference."""


def constructor_field(
    *,
    default: Any = UNBOUND,
    kw_only: bool = False,
    runtime: Any = UNBOUND,
) -> Any:
    """Describe a synthesized constructor argument to static type checkers."""
    _ = (default, kw_only)
    return _ConstructorField() if runtime is UNBOUND else runtime


def parameter(
    *,
    default: Any = _DEFAULT_OMITTED,
    positive: bool = False,
    nonnegative: bool = False,
    serialize: bool = True,
    unit: str | None = None,
    symbol: str | None = None,
    noise: bool = False,
    kw_only: bool = False,
) -> Any:
    """Define a traceable numerical parameter on a model class.

    ``unit`` is display metadata for human-readable surfaces such as
    :meth:`Chip.describe`. The package-wide units convention (GHz, ns, mK) still
    governs the value itself. ``None`` means dimensionless or unknown. Returns
    a :class:`Parameter` field descriptor that :func:`parameter_fields`
    collects at class-definition time.

    Parameters
    ----------
    default : Any, optional
        Default value. If omitted, the constructor argument is required. Use
        ``default=UNBOUND`` to defer its value until numerical computation.
    positive : bool, optional
        Reject concrete values ``<= 0``. Traced values pass unchecked.
    nonnegative : bool, optional
        Reject concrete values ``< 0``. Traced values pass unchecked.
    serialize : bool, optional
        Include the field in :meth:`to_dict` output.
    unit : str or None, optional
        Display-only unit label (for example ``"GHz"``).
    symbol : str or None, optional
        Mathematical symbol for displaying the physics as defined. If omitted, the
        display uses the field name.
    noise : bool, optional
        If set, :meth:`Chip.set_noise` can configure this field while its
        current value is unset.
    kw_only : bool, optional
        Place the field after the ``*`` in synthesized constructors.

    Examples
    --------
    >>> from quchip.declarative import DeviceModel, parameter, Scalar
    >>> class Oscillator(DeviceModel):
    ...     freq: Scalar = parameter(positive=True, unit="GHz")
    ...     def local_hamiltonian(self, op, p):
    ...         return p.freq * op.n
    >>> Oscillator(freq=5.0, levels=3).freq
    5.0
    """
    required = default is _DEFAULT_OMITTED
    return Parameter(
        default=UNBOUND if required else default,
        positive=positive,
        nonnegative=nonnegative,
        serialize=serialize,
        unit=unit,
        symbol=symbol,
        noise=noise,
        kw_only=kw_only,
        required=required,
    )


def setting(*, default: Any = UNBOUND, serialize: bool = True, kw_only: bool = True) -> Any:
    """Define serialized structural configuration on a model class.

    Parameters
    ----------
    default : Any, default ``UNBOUND``
        Structural default. If omitted, the setting is required.
    serialize : bool, default True
        Include the setting in serialized data.
    kw_only : bool, default True
        Must stay true for structural settings.
    """
    if not kw_only:
        raise ValueError("Declarative settings are keyword-only.")
    return Setting(default=default, serialize=serialize, kw_only=kw_only)


@dataclass_transform(
    field_specifiers=(Parameter, parameter, Setting, setting, constructor_field),
)
class DeclarativeMeta(ABCMeta):
    """Expose synthesized declarative constructors without runtime fields."""

    def __new__(
        mcls,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
        **kwargs: Any,
    ) -> type:
        namespace = dict(namespace)
        for field_name, value in tuple(namespace.items()):
            if isinstance(value, _ConstructorField):
                namespace.pop(field_name)
        return super().__new__(mcls, name, bases, namespace, **kwargs)


@dataclass_transform(
    field_specifiers=(Parameter, parameter, Setting, setting, constructor_field),
    kw_only_default=True,
)
class KeywordOnlyDeclarativeMeta(DeclarativeMeta):
    """Expose keyword-only synthesized constructors for control definitions."""


def serializable_value(value: Any) -> Any:
    """Prefer a concrete scalar for serialization, but keep tracers."""
    if value is UNBOUND:
        return None
    concrete = maybe_concrete_scalar(value)
    return concrete if concrete is not None else value


def saved_field_names(cls: type) -> tuple[str, ...]:
    """Return the serialized parameters of *cls* and then its serialized settings, in definition order."""
    fields: dict[str, Parameter | Setting] = {**parameter_fields(cls), **setting_fields(cls)}
    return tuple(name for name, spec in fields.items() if spec.serialize)


def saved_fields(component: Any, *, skip_unbound: bool = False) -> dict[str, Any]:
    """Return the saved form of the serialized fields of *component*. An unbound parameter saves as ``None``."""
    settings = setting_fields(type(component))
    data: dict[str, Any] = {}
    for name in saved_field_names(type(component)):
        value = getattr(component, name)
        if name in settings:
            data[name] = value
        elif not (skip_unbound and value is UNBOUND):
            data[name] = serializable_value(value)
    return data


def validate_sign(name: str, spec: Parameter, value: Any) -> None:
    """Enforce defined sign constraints on concrete scalars.

    Tracers and ``None`` (unset) pass unchecked.
    """
    if value is UNBOUND:
        return
    concrete = maybe_concrete_scalar(value)
    if spec.positive and concrete is not None and concrete <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    if spec.nonnegative and concrete is not None and concrete < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def field_arguments(
    fields: dict[str, Any], kind: Any = inspect.Parameter.KEYWORD_ONLY,
) -> list[inspect.Parameter]:
    """Return one constructor argument of the given kind per field, required when the field has no default."""
    return [inspect.Parameter(name, kind, default=inspect.Parameter.empty if spec.required else spec.default)
            for name, spec in fields.items()]


def build_declared_signature(
    param_fields: dict[str, Parameter],
    leading: tuple[inspect.Parameter, ...] = (),
    middle: tuple[inspect.Parameter, ...] = (),
    trailing: tuple[inspect.Parameter, ...] = (),
) -> inspect.Signature:
    """Build a synthesized ``__init__`` signature.

    Its arguments are ``self``, *leading*, the parameters that are not
    keyword-only, *middle*, the keyword-only parameters and *trailing*.
    """
    return inspect.Signature([
        inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        *leading,
        *field_arguments({name: spec for name, spec in param_fields.items() if not spec.kw_only},
                         inspect.Parameter.POSITIONAL_OR_KEYWORD),
        *middle,
        *field_arguments({name: spec for name, spec in param_fields.items() if spec.kw_only}),
        *trailing,
    ])


def synthesize_init(
    cls: type,
    signature: inspect.Signature,
    initializer: Callable[..., None],
    *,
    doc: str | None = None,
) -> Any:
    """Bind a defined signature before delegating to its owning initializer."""
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        initializer(**bound.arguments)

    __init__.__signature__ = signature  # type: ignore[attr-defined]
    __init__.__qualname__ = f"{cls.__qualname__}.__init__"
    __init__.__module__ = initializer.__module__
    __init__.__doc__ = doc
    return __init__


def resolve_declared_params(
    cls: type,
    params: dict[str, Any],
    *,
    fields: dict[str, Parameter] | None = None,
) -> dict[str, Any]:
    """Resolve defined parameters into a {name: value} dict."""
    resolved_fields = parameter_fields(cls) if fields is None else fields
    values: dict[str, Any] = {}
    for name, spec in resolved_fields.items():
        if name not in params and spec.required:
            raise TypeError(f"Missing required parameter: {name}")
        value = _resolve_declared_value(name, spec, params)
        validate_sign(name, spec, value)
        values[name] = value
    if params:
        unknown = ", ".join(sorted(params))
        raise TypeError(f"Unexpected parameter(s): {unknown}")
    return values


def resolve_declared_fields(cls: type, params: dict[str, Any], *, fields: dict[str, Parameter] | None = None,
                            ) -> dict[str, Any]:
    """Resolve the settings and then the parameters of *cls* from the constructor arguments *params*."""
    settings = resolve_declared_settings(cls, params)
    return {**settings, **resolve_declared_params(cls, params, fields=fields)}


def resolve_declared_settings(cls: type, values: dict[str, Any]) -> dict[str, Any]:
    """Pop defined structural settings from *values* and apply defaults."""
    return {
        name: _resolve_declared_value(name, spec, values)
        for name, spec in setting_fields(cls).items()
    }


def _resolve_declared_value(name: str, spec: Parameter | Setting, values: dict[str, Any]) -> Any:
    """Resolve one field, giving each instance its own mutable default."""
    value = values.pop(name, spec.default)
    if isinstance(spec, Setting) and value is UNBOUND:
        raise TypeError(f"Missing required setting: {name}")
    return copy_value(value) if value is spec.default else value


_Field = TypeVar("_Field", Parameter, Setting)


def _declared_fields(cls: type, field_type: type[_Field]) -> dict[str, _Field]:
    """Collect one declarative field type in base-first definition order."""
    fields: dict[str, _Field] = {}
    for base in reversed(cls.__mro__):
        for name in getattr(base, "__annotations__", {}):
            value = getattr(cls, name, None)
            if isinstance(value, field_type):
                fields[name] = value
    return fields


def parameter_fields(cls: type) -> dict[str, Parameter]:
    """Resolve declarative parameter fields for *cls* through the MRO.

    A field is included if and only if some class in the MRO annotates the name
    and the resolved class attribute (``getattr(cls, name)``) is a
    :class:`Parameter` instance. A subclass that shadows an inherited
    ``Parameter`` with a concrete value (for example ``freq: Scalar = 5.0``)
    silently drops the field. By design, this lets subclasses remove a parent's
    parameter when they want a concrete override.
    """
    return _declared_fields(cls, Parameter)


def setting_fields(cls: type) -> dict[str, Setting]:
    """Resolve structural setting fields for *cls* through the MRO."""
    return _declared_fields(cls, Setting)


def authored_component_values(component: Any) -> dict[str, Any]:
    """Defined numerical and structural values used for copying and cache keys."""
    names = dict.fromkeys((
        *component.parameter_values(),
        *parameter_fields(type(component)),
        *setting_fields(type(component)),
        *getattr(type(component), "structural_setting_names", ()),
    ))
    return {name: getattr(component, name) for name in names}


def copy_authored_fields(source: Any, target: Any) -> None:
    """Give a derived component independent writable defined values."""
    for name, value in copy_value(authored_component_values(source)).items():
        object.__setattr__(target, name, value)


def component_fingerprint(component: Any, *, traced: bool = False) -> Any:
    """Track edits to defined buffers and ordinary versioned assignments.

    ``traced=True`` keys traced values by identity. See :func:`~quchip.utils.values.scoped_entry`.
    An unbound value is keyed by a marker, so a calculation that does not read it can still be cached.
    """
    from quchip.utils.values import value_fingerprint

    try:
        values = value_fingerprint(
            {name: _Unbound if value is UNBOUND else value
             for name, value in authored_component_values(component).items()},
            traced=traced,
        )
    except (ValueError, RecursionError):
        # A fresh key prevents reuse when the payload cannot be inspected.
        values = object()
    return type(component), component.label, component.state_version, values


def validate_declared_fields(cls: type) -> None:
    """Validate cross-cutting constraints on a class's defined fields."""
    for name, spec in parameter_fields(cls).items():
        if spec.noise and not spec.serialize:
            raise TypeError(f"Noise parameter {name!r} must be serializable.")
