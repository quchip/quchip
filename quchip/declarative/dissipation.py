"""Lindblad dissipation values as the models define them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from quchip.declarative.expr import as_operator_expr, as_scalar_expr
from quchip.utils.jax_utils import maybe_concrete_scalar


def collapse_parameter_paths(operator: Any, rate: Any) -> tuple[str, ...]:
    """Return expression parameter paths in the defined operator-then-rate order."""
    paths: list[str] = []
    for value in (operator, rate):
        parameter_paths = getattr(value, "parameter_paths", None)
        if parameter_paths is not None:
            paths.extend(parameter_paths())
    return tuple(dict.fromkeys(paths))


@dataclass(frozen=True)
class CollapseChannel:
    """One unscaled Lindblad operator and its rate in inverse nanoseconds.

    Parameters
    ----------
    operator : expression or backend operator
        Unscaled collapse operator :math:`L`. The engine applies the rate.
    rate : float or expression
        Non-negative Lindblad rate in 1/ns.
    name : str
        Non-empty stable channel name.
    """

    operator: Any
    rate: Any
    name: str

    def __post_init__(self) -> None:
        concrete_rate = maybe_concrete_scalar(self.rate)
        if concrete_rate is not None and concrete_rate < 0:
            raise ValueError("CollapseChannel.rate must be non-negative.")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("CollapseChannel.name must be a non-empty string.")


@dataclass(frozen=True)
class CollapseContribution:
    """One collapse channel of a chip, with the devices it acts on and the component that owns it.

    Parameters
    ----------
    operator : expression or backend operator
        Unscaled collapse operator :math:`L` on ``support``.
    rate : float or expression
        Lindblad rate in 1/ns.
    support : tuple[int, ...]
        Device indices in the operator's tensor order. An empty support
        denotes the whole chip.
    source_label : str
        Label of the component that owns the channel.
    channel_name : str
        Name of the channel on its owner.
    parameter_paths : tuple[str, ...]
        Parameter paths that the operator and the rate depend on.
    owner : object
        Device, control line, coupling, effective terms or port that defines
        the channel.
    """

    operator: Any
    rate: Any
    support: tuple[int, ...]
    source_label: str
    channel_name: str
    parameter_paths: tuple[str, ...]
    owner: Any


def normalize_dissipation(
    authored: Any,
    *,
    labels: tuple[str, ...],
    dims: tuple[int, ...],
    owner: Any,
    scope: str,
    allowed: dict[str, Any] | None = None,
    bindings: dict[str, Any] | None = None,
) -> tuple[tuple[CollapseChannel, tuple[str, ...]], ...]:
    """Normalize the local dissipation that one owner defines and infer dependencies."""
    if not isinstance(authored, tuple):
        raise TypeError(
            f"{type(owner).__name__}.dissipation() must return a tuple of "
            f"CollapseChannel values; got {type(authored).__name__}."
        )
    normalized: list[tuple[CollapseChannel, tuple[str, ...]]] = []
    for channel in authored:
        if not isinstance(channel, CollapseChannel):
            raise TypeError(
                f"{type(owner).__name__}.dissipation() must return "
                f"CollapseChannel values; got {type(channel).__name__}."
            )
        operator = as_operator_expr(
            channel.operator,
            labels=labels,
            dims=dims,
            name=rf"\hat L_{{{scope},{channel.name}}}",
            owner=owner,
            scope=scope,
            allowed=allowed,
        )
        rate = as_scalar_expr(
            channel.rate,
            name=rf"\gamma_{{{scope},{channel.name}}}",
            owner=owner,
            scope=scope,
            allowed=allowed,
        )
        if bindings:
            operator = operator.with_bindings(bindings)
            rate = rate.with_bindings(bindings)
        normalized.append(
            (
                CollapseChannel(operator, rate, channel.name),
                collapse_parameter_paths(operator, rate),
            )
        )
    return tuple(normalized)
