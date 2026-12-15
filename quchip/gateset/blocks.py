"""Gate blocks on dressed computational states, projected from lab-frame propagators.

The gate set fits and composes gates on the dressed computational states of
``chip.state()``, in the dressed frame of PHYSICS.md §9.4 without its
ground-energy phase. :meth:`QuantumSequence.subspace_propagator
<quchip.control.sequence.QuantumSequence.subspace_propagator>` gives the same
matrix from one solve per input. These helpers take it from one propagator
solve and keep the leaked amplitudes that the calibration residual needs.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod
from typing import Any

import jax.numpy as jnp
import numpy as np

from quchip.algebra.array import array_kernel
from quchip.engine.basis import apply_local_maps
from quchip.results.propagator import values_namespace, average_fidelity
from quchip.utils.jax_utils import contains_tracer


@dataclass(frozen=True, eq=False)
class ComputationalBlock:
    """A propagator restricted to dressed computational states.

    ``matrix`` holds the ``(2^n, k)`` amplitudes ``<b| V |input>`` in the
    computational frame, with the first qubit most significant, and ``k = 2^n``
    for a full propagator. ``leaked`` holds the ``(d, k)`` amplitudes of each
    output outside the computational states, in solver coordinates and the lab
    frame, and ``leakage`` their population. ``qubits`` are in matrix order.
    """

    matrix: Any
    leaked: Any
    leakage: Any
    qubits: tuple[str, ...]

    def fidelity(self, ideal: Any) -> float:
        """Return the average gate fidelity against an ideal unitary, global phase removed.

        The value is ``(Tr M M† + |Tr M|²) / (d (d + 1))`` with ``M = ideal† V``
        (Pedersen, Møller and Mølmer, Phys. Lett. A 367, 47 (2007)). Leakage
        lowers ``Tr M M†``.

        Parameters
        ----------
        ideal : array_like
            ``(2^n, 2^n)`` target unitary in the same qubit order.
        """
        value = average_fidelity(self.matrix, ideal)
        return value if contains_tracer(value) else float(value)


def project_computational(
    image: Any, columns: Any, energies: Any, t0: Any, t1: Any, qubits: Sequence[str]
) -> ComputationalBlock:
    """Project lab-frame output states onto dressed computational states.

    ``image`` holds ``(d, k)`` lab-frame states at ``t1`` in solver coordinates,
    and ``columns`` and ``energies`` come from :func:`computational_states`.
    ``t0`` is the start time whose input frame phase ``exp(-2πi e t0)`` multiplies
    each output, or ``None`` when the inputs are not the computational states.
    ``qubits`` are in matrix order.
    """
    xp = values_namespace(image)
    block = xp.conj(columns).T @ image
    leaked = image - columns @ block
    if t0 is not None:
        start = xp.exp(-2j * np.pi * energies * t0)
        block = block * start[None, :]
        leaked = leaked * start[None, :]
    block = xp.exp(2j * np.pi * energies * t1)[:, None] * block
    leakage = xp.real(xp.sum(xp.conj(leaked) * leaked, axis=0))
    return ComputationalBlock(matrix=block, leaked=leaked, leakage=leakage, qubits=tuple(qubits))


def _product_columns(problem: Any, columns: Any) -> Any:
    """Move product kets from local energy coordinates to the captured solver bases."""
    result = problem.engine_result
    space = result.excitation_space
    bases = result.bases if space is None else space.bases
    maps = tuple(bases[device.label].energy_to_solver() for device in problem.chip.devices)
    if all(local is None for local in maps):
        return columns
    tensor = columns.reshape((*problem.chip.dims, columns.shape[1]))
    return apply_local_maps(values_namespace(columns, *maps), tensor, maps).reshape(columns.shape)


def solver_embedding(problem: Any, levels: np.ndarray, space: Any) -> Any:
    """Embed compact energy labels in a larger excitation space or the product basis of this problem."""
    if space is None:
        dims = tuple(problem.chip.dims)
        rows = np.ravel_multi_index(levels.T, dims)
        size = prod(dims)
    else:
        labels = list(map(tuple, levels.tolist()))
        missing = [label for label in labels if label not in space.rows]
        if missing:
            raise ValueError(f"The state's space has levels {missing[:3]} that the current space does not keep.")
        rows = np.array([space.rows[label] for label in labels])
        size = space.size
    embedding = np.zeros((size, len(levels)))
    embedding[rows, np.arange(len(levels))] = 1.0
    return _product_columns(problem, embedding) if space is None else embedding


def computational_states(
    problem: Any, qubits: Sequence[str], levels: np.ndarray, background: Mapping[str, int] | None = None
) -> tuple[Any, Any]:
    """Return dressed computational kets in solver coordinates and their frame frequencies.

    Each compact ket uses local energy labels. A product solve maps those
    labels into its solver basis, in the gauge of ``chip.state()``. The frequency of
    a state is ``Σ_i f_i ñ_i`` with ``f_i = chip.freq(i)`` over its dressed label.
    ``qubits`` are ordered first most significant, ``levels`` is the
    ``(d, devices)`` level index of each solver coordinate, and ``background``
    gives the dressed levels of other devices, which are otherwise in level 0.
    """
    chip = problem.chip
    xp = problem.backend.array_module
    labels = [device.label for device in chip.devices]
    unknown = [label for label in qubits if label not in labels]
    if unknown:
        raise ValueError(f"Unknown qubits {unknown}. Devices: {labels}.")
    if len(set(qubits)) != len(qubits):
        raise ValueError(f"Qubits must be distinct, got {list(qubits)}.")
    positions = {tuple(row): index for index, row in enumerate(levels.tolist())}
    background = dict(background or {})
    overlap = set(background) & set(qubits)
    if overlap:
        raise ValueError(f"Background levels repeat computational qubits {sorted(overlap)}.")
    frequencies = {label: _frequency(chip, label) for label in (*background, *qubits)}
    columns = []
    energies = []
    product_space = problem.engine_result.excitation_space is None
    conserving = not product_space or _conserves(chip)
    for bits in itertools.product((0, 1), repeat=len(qubits)):
        mapping = {**background, **dict(zip(qubits, bits))}
        if not conserving:
            # Without excitation conservation, the dressed state spans the whole product space.
            vector = array_kernel().to_array(chip.state(mapping))
            if contains_tracer(vector):
                xp = jnp
            columns.append(xp.asarray(vector).reshape(-1))
            energies.append(sum(frequencies[label] * level for label, level in mapping.items()))
            continue
        state = chip.compact_state(mapping, dressed=True)
        if contains_tracer(state.values):
            # A chip with traced values gives traced kets.
            xp = jnp
        values = xp.asarray(state.values).reshape(-1)
        rows = []
        for row in np.asarray(state.space.levels).tolist():
            index = positions.get(tuple(row))
            if index is None:
                raise ValueError(
                    f"The dressed state {mapping} reaches the label {tuple(row)}, which the solve does not retain."
                )
            rows.append(index)
        column = xp.zeros(levels.shape[0], dtype=complex)
        column = column.at[np.array(rows)].set(values) if hasattr(column, "at") else _scatter(column, rows, values)
        columns.append(column)
        energies.append(sum(frequencies[label] * level for label, level in mapping.items()))
    matrix = xp.stack(columns, axis=1)
    if product_space and conserving:
        matrix = _product_columns(problem, matrix)
    return matrix, xp.asarray(energies)


def _frequency(chip: Any, label: str) -> Any:
    """Return a dressed frequency as a float, or as it is when JAX traces it (inside ``jax.jit`` also a fixed one)."""
    value = chip.freq(label)
    return value if contains_tracer(value) else float(value)


def _conserves(chip: Any) -> bool:
    """True when the chip's static Hamiltonian conserves the total excitation number."""
    from quchip.engine.excitation import excitation_structure

    return excitation_structure(chip, chip.approximation).conserves


def _scatter(column: Any, rows: list[int], values: Any) -> Any:
    column[np.array(rows)] = values
    return column
