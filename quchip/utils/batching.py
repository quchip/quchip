"""Cartesian coordinates shared by static sweeps and scheduled batches."""

from collections.abc import Callable, Hashable, Sequence
from typing import Any, TypeVar

import numpy as np

Key = TypeVar("Key", bound=Hashable)


def axis_members(axis: Any) -> tuple[Any, ...]:
    """Return the paired axes of a zipped axis, and a plain axis as its one member."""
    members: tuple[Any, ...] = getattr(axis, "_members", (axis,))
    return members


def expand_axes(
    axes: Sequence[Any], key: Callable[[Any], Key]
) -> tuple[tuple[int, ...], list[tuple[tuple[int, ...], dict[Key, Any]]]]:
    """Expand axes in C order, with zipped members paired, into ``(shape, [(coord, {key(member): value})])``."""
    shape = tuple(axis.size for axis in axes)
    points: list[tuple[tuple[int, ...], dict[Key, Any]]] = []
    for coord in np.ndindex(*shape):
        points.append((coord, {
            key(member): member.values[index]
            for axis, index in zip(axes, coord, strict=True)
            for member in axis_members(axis)
        }))
    return shape, points


def axis_metadata(axes: Sequence[Any], rename: Callable[[str], str] = str) -> tuple[tuple[str, Any], ...]:
    """Return ``(name, values)`` for each axis, with the names of a zipped axis joined by ``"/"``."""
    metadata: list[tuple[str, Any]] = []
    for axis in axes:
        members = axis_members(axis)
        names = tuple(rename(member.name) for member in members)
        if members[0] is axis:
            metadata.append((names[0], axis.values))
        else:
            values = tuple(
                {name: member.values[index] for name, member in zip(names, members, strict=True)}
                for index in range(axis.size)
            )
            metadata.append(("/".join(names), values))
    return tuple(metadata)


def repeated(names: Sequence[str]) -> list[str]:
    """Return the names that occur more than once, sorted."""
    return sorted({name for name in names if names.count(name) > 1})
