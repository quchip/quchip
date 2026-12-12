"""Effective Hamiltonians by the des Cloizeaux construction.

:func:`effective_hamiltonian` returns a dense GHz matrix on a selected
computational subspace, whose eigenvalues equal its labeled dressed energies.
Differentiation requires backend support for the eigensolver and a fixed
assignment.

References: Bravyi, DiVincenzo & Loss, *Schrieffer-Wolff transformation for
quantum many-body systems*, Ann. Phys. 326, 2793 (2011); Blais et al.,
*Circuit quantum electrodynamics*, RMP 93, 025005 (2021), §IV.C.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from quchip.devices.base import BaseDevice
from quchip.utils.jax_utils import contains_tracer

if TYPE_CHECKING:
    from quchip.chip.chip import Chip


# ---------------------------------------------------------------------------
# effective_hamiltonian
# ---------------------------------------------------------------------------


def _normalize_subspace(
    chip: "Chip",
    subspace: Mapping[str | BaseDevice, int] | Sequence[str | BaseDevice],
) -> list[tuple[int, ...]]:
    """Full chip-length bare-occupation tuples spanning *subspace*.

    A ``{device: levels}`` mapping keeps ``range(levels)`` of each named
    device; a bare sequence of devices keeps each one's full qubit (Fock 0/1)
    subspace. Devices not named are grounded (Fock 0). Both forms accept a
    device label string or the object itself.
    """
    n = len(chip.devices)
    per_device_range: dict[int, range] = {}
    if isinstance(subspace, Mapping):
        for device_key, levels in subspace.items():
            idx, _ = chip.resolve_device_index(device_key)
            per_device_range[idx] = range(int(levels))
    else:
        for device_key in subspace:
            idx, _ = chip.resolve_device_index(device_key)
            per_device_range[idx] = range(2)

    ranges = [per_device_range.get(i, range(1)) for i in range(n)]
    return list(itertools.product(*ranges))


@dataclass(frozen=True)
class EffectiveHamiltonianResult:
    """Store the des-Cloizeaux effective Hamiltonian on a labeled computational subspace.

    The function builds ``h_eff`` as ``S^-1/2 (W E W^dagger) S^-1/2``. Here
    ``W`` is the overlap block between the requested bare states and their
    assigned dressed states, and ``E`` is the labeled dressed energies.
    ``S = W W^dagger`` is the overlap Gram matrix, which in general is not
    orthonormal. Exact mode reductions use the same symmetric (Löwdin)
    orthonormalization.

    ``S^-1/2 W`` is unitary by construction, so ``h_eff`` is unitarily similar
    to ``diag(E)``. Its eigenvalues are therefore exactly the labeled dressed
    energies, to numerical precision, for any hybridization strength between
    the kept states and the rest of the chip. The off-diagonal entries hold the
    effective couplings between kept states. When couplings mix the kept
    states, a diagonal entry in general does not equal one specific dressed
    energy.

    Attributes
    ----------
    h_eff
        Dense Hermitian matrix, GHz, ordered as :attr:`basis`.
    basis
        Full chip-length bare-occupation tuples that span the subspace, in the
        row/column order of :attr:`h_eff`.
    device_labels
        Chip device labels in tensor-product order, for reading the
        :attr:`basis` tuples.
    """

    h_eff: Any
    basis: tuple[tuple[int, ...], ...]
    device_labels: tuple[str, ...]

    def describe(self) -> str:
        """Print and return the matrix with labeled row/column kets.

        Concrete values only. Call it outside ``jax.jit``/``grad`` regions. A
        traced matrix shows as ``<traced>``.
        """
        lines = ["Effective Hamiltonian (GHz):"]
        for i, occupation in enumerate(self.basis):
            ket = ",".join(f"{lab}={n}" for lab, n in zip(self.device_labels, occupation))
            lines.append(f"  [{i}] |{ket}>")
        if contains_tracer(self.h_eff):
            lines.append("  <traced>")
        else:
            matrix = np.asarray(self.h_eff)
            for row in matrix:
                lines.append("  " + "  ".join(f"{v.real:+.4f}{v.imag:+.4f}j" for v in row))
        text = "\n".join(lines)
        print(text)
        return text


def effective_hamiltonian(
    chip: "Chip",
    subspace: Mapping[str | BaseDevice, int] | Sequence[str | BaseDevice],
) -> EffectiveHamiltonianResult:
    """Calculate the des-Cloizeaux effective Hamiltonian on a user-selected computational subspace.

    See :class:`EffectiveHamiltonianResult` for the construction and its
    exactness guarantee.

    Parameters
    ----------
    chip : Chip
        Chip whose dressed spectrum defines the effective subspace.
    subspace : mapping or sequence
        ``{device: levels}`` keeps ``range(levels)`` of each named device. A
        bare sequence of devices keeps each device's full qubit (Fock 0/1)
        subspace. In both forms spectators are grounded, and a device can be a
        label string or the device object.

    Returns
    -------
    EffectiveHamiltonianResult

    Examples
    --------
    >>> from quchip import Capacitive, Chip, DuffingTransmon
    >>> from quchip.analysis import effective_hamiltonian
    >>> q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    >>> q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.24, levels=3, label="q1")
    >>> chip = Chip([q0, q1], couplings=[Capacitive(q0, q1, g=0.01)])
    >>> result = effective_hamiltonian(chip, ["q0", "q1"])
    >>> result.h_eff.shape
    (4, 4)
    """
    # effective_hamiltonian reuses the chip's dressed spectrum instead of
    # diagonalizing again, so one eigensystem per sector, or one full-chip
    # eigensystem, supplies both this function and `dispersive_shift`.
    device_labels = tuple(dev.label for dev in chip.devices)
    basis = _normalize_subspace(chip, subspace)
    h_eff = chip.analysis.effective_hamiltonian_on_basis(basis)
    return EffectiveHamiltonianResult(h_eff=h_eff, basis=tuple(basis), device_labels=device_labels)


def effective_hamiltonian_between_states(
    chip: "Chip", state_a: tuple[int, ...], state_b: tuple[int, ...]
) -> Any:
    r"""Calculate the 2x2 Löwdin-orthonormalized effective Hamiltonian between two explicit bare states.

    This function uses the des-Cloizeaux construction of
    :func:`effective_hamiltonian` (see :class:`EffectiveHamiltonianResult`),
    but on exactly the two-state subspace that *state_a* and *state_b* span. It
    does not use the four-state product subspace that a ``["a", "b"]``
    bare-sequence spec to :func:`effective_hamiltonian` builds from each
    device's full qubit subspace. It is the natural primitive for a static
    exchange rate between the single-excitation bare states
    :math:`|1_a, 0_b\rangle` and :math:`|0_a, 1_b\rangle`. The returned
    matrix's off-diagonal entry is that exchange rate, in GHz.

    Parameters
    ----------
    chip : Chip
        Chip whose dressed spectrum defines the effective Hamiltonian.
    state_a, state_b : tuple[int, ...]
        Full chip-length bare-occupation tuples (one entry for each device, in
        :attr:`~quchip.chip.chip.Chip.devices` order).

    Returns
    -------
    Any
        ``(2, 2)`` Hermitian matrix, GHz, in the array namespace of the chip's
        backend. Its eigenvalues are exactly the labeled dressed energies of
        *state_a* and *state_b*, to numerical precision.

    Examples
    --------
    >>> from quchip import Capacitive, Chip, DuffingTransmon
    >>> from quchip.analysis import effective_hamiltonian_between_states
    >>> q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    >>> q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.24, levels=3, label="q1")
    >>> chip = Chip([q0, q1], couplings=[Capacitive(q0, q1, g=0.01)])
    >>> h_eff = effective_hamiltonian_between_states(chip, (1, 0), (0, 1))
    >>> h_eff.shape
    (2, 2)
    """
    return chip.analysis.effective_hamiltonian_on_basis((state_a, state_b))
