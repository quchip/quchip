"""Bare states, dressed eigenstates, and normalized superpositions for chips.

String shorthand such as ``"eg1"`` uses the device order and level symbols that
:meth:`~quchip.Chip.set_state_order` sets. Dressed-state selection uses the assigned
eigenvector column and stays JAX-traceable on a fixed assignment.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

from quchip.algebra import State
from quchip.algebra.array import array_kernel
from quchip.utils.jax_utils import maybe_concrete_scalar
from quchip.utils.labeling import merge_labeled_values

if TYPE_CHECKING:
    from quchip.chip.chip import Chip
    from quchip.devices.base import BaseDevice


# Default letter → energy-level map for ``chip.bare_state("eg1")`` shorthand.
# Covers the ``g``/``e``/``f``/``h`` bra-ket convention common in
# superconducting-qubit papers. Users may pass their own via
# :meth:`~quchip.Chip.set_state_order` (``levels=...``).
_DEFAULT_LEVEL_SYMBOLS: dict[str, int] = {"g": 0, "e": 1, "f": 2, "h": 3}


def copy_state_configuration(source: "Chip", target: "Chip") -> None:
    """Keep the relative string-state order and symbols on surviving devices."""
    if source._state_order is not None:
        target.set_state_order(
            *(label for label in source._state_order if label in target.device_map),
            levels=source._level_symbols,
        )


def parse_state_string(chip: "Chip", s: str) -> dict[str, int]:
    """Parse ``chip.bare_state("eg1")`` style strings into ``{label: index}``."""
    if chip._state_order is None:
        raise ValueError(
            "String-state shorthand requires chip.set_state_order(...) to "
            "set the device order first."
        )
    if len(s) != len(chip._state_order):
        raise ValueError(
            f"State string {s!r} has {len(s)} chars but {len(chip._state_order)} "
            f"devices are in state order {chip._state_order}."
        )
    out: dict[str, int] = {}
    for label, ch in zip(chip._state_order, s):
        if ch.isdigit():
            out[label] = int(ch)
        elif ch in chip._level_symbols:
            out[label] = chip._level_symbols[ch]
        else:
            known = sorted(chip._level_symbols)
            raise ValueError(
                f"Unknown level symbol {ch!r} in state {s!r}. "
                f"Known symbols: {known}; digits 0-9 always accepted."
            )
    return out


def normalize_device_state_mapping(
    chip: "Chip",
    device_states: Mapping[str | "BaseDevice", Any] | str | None,
    keyword_states: dict[str, Any],
) -> dict[str, Any]:
    """Normalize a mapping or string state specification to device-label keys."""
    mapping: Mapping[Any, Any] | None
    mapping = parse_state_string(chip, device_states) if isinstance(device_states, str) else device_states

    if mapping is not None and not isinstance(mapping, Mapping):
        raise TypeError(
            "device_states must be a mapping keyed by device label or "
            f"BaseDevice, got {type(mapping).__name__}"
        )

    return merge_labeled_values(mapping, keyword_states)


def normalized_superposition(chip: "Chip", components: tuple[Any, ...], prepare: Any) -> State:
    """Return the normalized sum of the states that ``prepare`` gives for each component."""
    if not components:
        raise ValueError("A superposition requires at least one component.")
    amps: list[Any] = []
    kets: list[State] = []
    for component in components:
        if (
            isinstance(component, tuple)
            and len(component) == 2
            and not isinstance(component[0], (dict, str, Mapping))
        ):
            amp, spec = component
        else:
            amp, spec = 1.0, component
        kets.append(prepare(spec))
        amps.append(amp)

    psi = amps[0] * kets[0]
    for amp, ket in zip(amps[1:], kets[1:]):
        psi = psi + amp * ket
    backend = array_kernel()
    norm = backend.norm(psi)
    # Backend.norm may return a traced 0-d array (dynamiqs). A concrete zero
    # norm raises. Otherwise the divisor itself must be guarded: xp.where
    # evaluates both branches, so dividing by the (possibly zero) traced norm
    # directly would still produce 0/0 -> NaN in the unselected branch. Replacing the zero norm
    # with 1.0 before the division makes an all-zero traced amplitude set
    # return the already-zero (unnormalized) state instead of NaN.
    concrete_norm = maybe_concrete_scalar(norm)
    if concrete_norm is not None:
        if concrete_norm <= 0:
            raise ValueError("The superposition has zero norm.")
        return psi / norm
    xp = backend.array_module
    safe_norm = xp.where(norm == 0, 1.0, norm)
    return psi / safe_norm
