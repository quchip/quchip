"""Bare product states of a chip, built on the local bases that the engine resolves."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

import jax

from quchip.algebra import State
from quchip.chip.states import normalize_device_state_mapping, normalized_superposition

if TYPE_CHECKING:
    from quchip.chip.chip import Chip
    from quchip.devices.base import BaseDevice


def bare_state(
    chip: "Chip",
    *components: Mapping[str | "BaseDevice", int | State] | str | tuple[Any, Any],
    **device_state_kwargs: int | State,
) -> State:
    """Product state, or normalized superposition of product states, from energy levels or local kets.

    You can specify each device as an energy-level index (``int``) or as a ket vector
    in the local space that the device defines. Unmentioned devices default to the ground
    state (level 0). Unlike :meth:`~quchip.Chip.state`, this function does not
    diagonalize the coupled system.

    One mapping or string, keywords, or both give one product state. Several
    components, or ``(amplitude, specification)`` pairs, give the normalized
    superposition of their products, as :func:`~quchip.chip.states.superposition` combines
    dressed states. Accepts a string shorthand (for example ``"eg1"``) after
    you call :func:`~quchip.chip.states.set_state_order`.

    Inside ``jax.jit``, a state that depends on no traced value stays a
    constant, so a solve can read its excitation support.
    """
    from quchip.engine.states import bare_state_from_bases

    bases = chip._resolve().bases

    def product(spec: Any, keywords: dict[str, Any] | None = None) -> State:
        resolved = normalize_device_state_mapping(chip, spec, keywords or {})
        return bare_state_from_bases(chip, resolved, bases)

    weighted = any(
        isinstance(component, tuple) and len(component) == 2 and not isinstance(component[0], (dict, str, Mapping))
        for component in components
    )
    if device_state_kwargs and (len(components) > 1 or weighted):
        raise TypeError("Keyword levels name one product state. Write each component of a superposition as a mapping.")
    # jit stages every array operation, so a fixed ket would become a tracer of unknown support.
    with jax.ensure_compile_time_eval():
        if len(components) <= 1 and not weighted:
            return product(components[0] if components else None, device_state_kwargs)
        return normalized_superposition(chip, components, product)
