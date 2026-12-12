"""Prepare the initial states of a solve and the targets of its labels.

A saved compact state is read into the coordinates of the solve, and a label
gives the dressed state that :func:`label_state` prepares.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import numpy as np

from quchip.algebra import State
from quchip.engine.states import (
    CompactState,
    bare_state_from_bases,
    block_model,
    label_levels,
    materialize_state_spec,
    sector_label_ket,
)
from quchip.utils.jax_utils import array_namespace, contains_tracer

if TYPE_CHECKING:
    from quchip.chip.chip import Chip


def compatible_values(state, labels, dims, bases, backend):
    """Validate captured coordinates before interpreting a saved energy state."""
    from quchip.results.times import require_valid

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

    :func:`label_state` prepares labels and an omitted state. The result is a
    native backend ket or density matrix in ``space`` coordinates.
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


def label_state(chip: "Chip", spec: Any, result: Any, start: Any) -> State:
    """Return the dressed state of a label at the start of a solve, in the solve's coordinates and frame.

    The state is the eigenstate ``|d_k⟩`` assigned to label k of the undriven
    static lab-frame model that ``result.approximation`` keeps, with real,
    nonnegative overlap on the bare product ``|k⟩``, as ``chip.state()``
    assigns it. Under an excitation cutoff the model is the truncated ``P H P``.
    The frame map places the state at ``start`` as the label target of
    ``overlap()``: ``U(start)†|d_k⟩ exp(−i 2π start Σᵢ fᵢ kᵢ)``. The labels of
    an uncoupled chip start in ``|k⟩`` in every frame. A ``spec`` of ``None`` is
    the all-ground label, and ``start`` is in ns.
    """
    from quchip.engine.assembly import may_raise_ground
    from quchip.engine.frames import FrameMap
    from quchip.utils.constants import TWO_PI

    space = result.excitation_space
    # A compact solve has one coordinate axis, and its space keeps the device dimensions.
    dims = result.dims if space is None else space.dims
    levels = (0,) * len(chip.devices) if spec is None else label_levels(chip, spec, dims)
    targets = LabelTargets(chip, result.approximation)
    vector = None
    # A ground that no retained term can move is the bare vacuum, without an eigensystem. Every other label
    # takes its assigned eigenvector, because a residual test cannot prove an eigenstate near a degeneracy.
    if any(levels) or space is not None or result.slh.has_network_hamiltonian or may_raise_ground(
            chip, result.approximation, result.bases):
        vector = targets.dressed(levels, space)
    if vector is None:
        vector = targets.bare(levels, result.bases, space)
    else:
        labels = tuple(device.label for device in chip.devices)
        bases = result.bases if space is None else space.bases
        # A vector of numbers from the chip's cache can meet a traced start time.
        xp = jax.numpy if contains_tracer(start) else array_namespace(vector)
        frame_map = FrameMap.create(result.resolved_frame, labels, bases, xp, space=space)
        vector = frame_map.kets(vector, start) * xp.exp(-1j * TWO_PI * start * frame_map.label_energy(levels))
    if space is not None:
        return chip.backend.from_array(vector.reshape(-1, 1), dims=[[space.size], [1]])
    dims = list(result.dims)
    return chip.backend.from_array(vector.reshape(-1, 1), dims=[dims, [1] * len(dims)])


@dataclass(frozen=True, eq=False)
class LabelTargets:
    """Prepare the label targets of one solve from a snapshot of its chip.

    :meth:`capture` takes an isolated clone when the solve finishes, so later
    changes to the source chip do not change the targets. The clone runs its
    dressed analysis only when a dressed target is requested.
    """

    chip: Any
    approximation: Any

    @classmethod
    def capture(cls, chip, approximation):
        """Record an isolated clone of a chip."""
        return cls(chip.clone(), approximation)

    def levels(self, spec, dims):
        """Return the product label of a mapping or state shorthand, in device order.

        A device without a level is in level 0.
        """
        return label_levels(self.chip, spec, dims, role="A label target")

    def bare(self, levels, bases, space=None):
        """Return the bare product state of a label, in solver coordinates or in the rows of ``space``.

        A label outside ``space`` gives a zero vector.
        """
        backend = self.chip.backend
        if space is not None:
            return backend.array_module.asarray(np.arange(space.size) == space.rows.get(levels, -1), dtype=complex)
        labels = tuple(device.label for device in self.chip.devices)
        return backend.to_array(bare_state_from_bases(self.chip, dict(zip(labels, levels)), bases)).reshape(-1)

    def dressed(self, levels, space=None):
        """Return the lab-frame dressed eigenstate assigned to a label, as :meth:`bare` places it.

        The static model is the one that the solve's approximation keeps.
        None means the all-ground label of a conserving model, whose bare
        product is the only state with total level 0.
        """
        backend = self.chip.backend
        if space is not None:
            model = block_model(self.chip, self.approximation)
            if model is not None:
                return sector_label_ket(self.chip, model, space, levels)
        ket = self.chip.analysis.label_ket(levels, self.approximation)
        if ket is None:
            return None
        if space is not None:
            dims = list(space.dims)
            native = backend.from_array(ket.reshape(-1, 1), dims=[dims, [1] * len(dims)])
            ket = backend.to_array(space.project(native, backend)).reshape(-1)
        return ket

    def energy(self, levels):
        """Return the energy in GHz of the dressed eigenstate that :meth:`dressed` assigns to a label."""
        return self.chip.analysis.label_energy(tuple(levels), self.approximation)
