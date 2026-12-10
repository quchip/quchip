"""Helpers for dims metadata, two-body embedding, and step budgets, with no native operator type."""

from __future__ import annotations

from math import prod
from typing import Any, Sequence

import numpy as np



def validate_two_body_indices(index_a: int, index_b: int, dims: Sequence[int]) -> None:
    r"""Raise ``ValueError`` when two-body device indices are equal or out of range."""
    n_devices = len(dims)
    if index_a == index_b:
        raise ValueError("index_a and index_b must be different")
    for label, idx in (("index_a", index_a), ("index_b", index_b)):
        if idx < 0 or idx >= n_devices:
            raise ValueError(f"{label} = {idx} out of range for {n_devices} devices")


def embed_array(local: Any, support: Sequence[int], dims: Sequence[int], xp: Any) -> Any:
    """Pad an ordered local tensor with spectators and restore the full subsystem order."""
    support = tuple(support)
    rest = tuple(index for index in range(len(dims)) if index not in support)
    order = support + rest
    ordered_dims = tuple(dims[index] for index in order)
    matrix = xp.asarray(local)
    if rest:
        matrix = xp.kron(matrix, xp.eye(prod(dims[index] for index in rest), dtype=complex))
    inverse = tuple(order.index(index) for index in range(len(dims)))
    axes = inverse + tuple(len(dims) + index for index in inverse)
    return xp.transpose(matrix.reshape(ordered_dims + ordered_dims), axes).reshape(prod(dims), prod(dims))


def normalize_dims_from_list(
    dims: list[list[int]] | list[int] | None, fallback: int | None = None
) -> tuple[int, ...]:
    """Normalize quchip-style dims metadata to a flat subsystem-dim tuple.

    Accepts ``[[rows], [cols]]``, ``[[rows]]``, or a flat list. ``None`` means a
    single subsystem of size *fallback*.
    """
    if dims is None:
        if fallback is None:
            raise ValueError("fallback is required when dims is None")
        return (fallback,)
    if dims and isinstance(dims[0], list):
        return tuple(dims[0])
    return tuple(d for d in dims if isinstance(d, int))


def default_solver_steps(metadata: dict[str, Any], tlist: Any) -> int | None:
    """Return a heuristic step budget: ~100 steps per period of the fastest scale, min 200,000.

    ``nsteps`` is an *abort ceiling* for adaptive integrators, not a
    step-size choice: the integrator picks its own step and the ceiling
    only decides when to give up, so a generous value costs nothing on a
    converging solve. The 200,000-step floor accommodates high-order methods
    at tight tolerance over long spans without requiring a caller override.

    The fastest oscillation is the larger of the static spectral span
    (``spectral_bound_ghz``) and the largest time-dependent carrier
    (``max_carrier_freq_ghz``) of *metadata*. Both are ordinary GHz. Considering the
    carrier is essential in a rotating frame, where the static span is
    near-zero but inter-mode / drive carriers still drive fast dynamics.
    Only the span ``tlist[-1] - tlist[0]`` (ns) of *tlist* is used.

    Returns ``None`` when neither scale is available, the tlist span is
    non-positive, or any input is a JAX tracer (which must not be
    concretized: the caller falls back to the solver library's default).
    """
    from quchip.utils.jax_utils import maybe_concrete_scalar

    scales = [
        s
        for s in (
            maybe_concrete_scalar(metadata.get("spectral_bound_ghz")),
            maybe_concrete_scalar(metadata.get("max_carrier_freq_ghz")),
        )
        if s is not None
    ]
    if not scales:
        return None
    fastest = max(scales)
    if fastest <= 0 or len(tlist) < 2:
        return None
    span = maybe_concrete_scalar(tlist[-1] - tlist[0])
    if span is None or span <= 0:
        return None
    return max(200_000, int(np.ceil(100 * fastest * span)))
