"""Read a saved compact state into the coordinates of a solve."""

from __future__ import annotations

import numpy as np

from quchip.engine.states import CompactState, materialize_state_spec


def compatible_values(state, labels, dims, bases, backend):
    """Validate captured coordinates before interpreting a saved energy state."""
    from quchip.results._time import require_valid

    if state.space.labels != tuple(labels) or state.space.dims != tuple(dims):
        raise ValueError("Compact state coordinates do not match this calculation.")
    xp = backend.array_module
    values = xp.asarray(state.values)
    for label in labels:
        old, new = state.space.bases[label], bases[label]
        values = require_valid(
            values,
            xp.any(xp.asarray(old.energy_vectors) != xp.asarray(new.energy_vectors)),
            "Compact state energy bases changed. Prepare the state again for this chip.",
        )
    return values


def materialize_compact(chip, spec, space):
    """Prepare an initial state in the coordinates of an exact pulse space.

    Parameters
    ----------
    chip : Chip
        Chip whose resolved energy bases define the state.
    spec : state_like or CompactState
        Initial state. :func:`label_state` prepares labels and an omitted state.
    space : PulseSpace
        Exact excitation space of the solve.

    Returns
    -------
    state
        Native backend ket or density matrix in ``space`` coordinates.
    """
    backend = chip.backend
    xp = backend.array_module
    if isinstance(spec, CompactState):
        values = compatible_values(spec, space.labels, space.dims, space.bases, backend)
        indices = np.asarray([space.rows[tuple(label)] for label in spec.space.levels])
        transform = xp.asarray(np.eye(space.size)[:, indices])
        values = transform @ values
        if spec.values.shape[-1] != 1:
            values = values @ xp.conj(transform.T)
        return backend.from_array(values, dims=[[space.size], [1] if values.shape[-1] == 1 else [space.size]])
    return space.project(materialize_state_spec(chip, spec, space.bases), backend)
