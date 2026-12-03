"""Patch simulation of calibration circuits.

A patch is a sub-chip around the qubits a gate drives. Its states are the
product labels with total excitation ``N <= K`` (an
:class:`~quchip.cutoff.ExcitationCutoff`). Under the rotating-wave
approximation the static Hamiltonian conserves ``N``, so the dressed states of
the retained labels span the retained space exactly.

A pulse segment is a set of tones that share one carrier frequency. Its
lab-frame propagator is solved once, starting at ``t = 0`` with phase zero,
and placed at any time ``tau`` and frame phase ``delta`` by conjugation:

``U(tau, delta) = W U(0, 0) W^dagger`` with ``W = exp(i (delta - 2 pi f tau) N)``,

which is exact when the static Hamiltonian conserves ``N`` and every tone of
the segment has carrier ``f``. Markovian decoherence uses the chip's own
collapse channels, projected onto the retained space. Inside a pulse it
enters by Strang splitting with the coherent substeps. Idles are exact: every
jump operator changes ``N`` by a fixed amount, so the idle Liouvillian keeps
the coherence order ``N_row - N_col``. Each order's block is diagonalized once.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

DEFAULT_OPTIONS = {"method": "vern9", "rtol": 1e-8, "atol": 1e-10}
_DENSE_CHANNEL_LIMIT = 400  # largest s**2 whose channels and segment superoperators are dense
_IDLE_BLOCK_LIMIT = 4096  # largest coherence-order block of the idle Liouvillian that is diagonalized


@dataclass(frozen=True)
class Segment:
    """Tones that share a carrier, envelope shape and start time.

    Parameters
    ----------
    frame : str
        Device label whose phase frame the tones follow. A virtual Z on this
        frame shifts the phase of every tone of the segment.
    carrier : float
        Carrier frequency in GHz.
    duration : float
        Duration in ns.
    sigmas : float
        Half-width of the Gaussian window in standard deviations.
    drag : float
        DRAG coefficient in ns, shared by every tone.
    tones : tuple of (str, complex)
        Delivered line label and complex amplitude in GHz. The amplitude's
        argument is the tone's phase.
    """

    frame: str
    carrier: float
    duration: float
    sigmas: float
    drag: float
    tones: tuple[tuple[str, complex], ...]


@dataclass(frozen=True)
class Pulse:
    """Circuit step that plays a solved segment."""

    key: Any


@dataclass(frozen=True)
class Idle:
    """Circuit step of free evolution for ``duration`` ns."""

    duration: float


@dataclass(frozen=True)
class VirtualZ:
    """Circuit step that adds ``angle`` rad to later tones in ``frame``."""

    frame: str
    angle: float


@dataclass
class SolvedSegment:
    """Substep propagators of a segment placed at ``t = 0`` with phase zero."""

    segment: Segment
    steps: list[np.ndarray]
    superoperator: np.ndarray | None = None


def _retained_index(levels: np.ndarray) -> dict[tuple[int, ...], int]:
    return {tuple(int(x) for x in row): index for index, row in enumerate(levels)}


def _lift_local(matrix: np.ndarray, support: tuple[int, ...], levels: np.ndarray, dims: tuple[int, ...],
                index: Mapping[tuple[int, ...], int]) -> sp.csr_matrix:
    """Return ``P (op on support) P`` on the retained labels."""
    local_dims = [dims[i] for i in support]
    size = len(levels)
    rows, cols, vals = [], [], []
    for column, label in enumerate(levels):
        inner = int(np.ravel_multi_index([label[i] for i in support], local_dims))
        amplitudes = matrix[:, inner]
        for out_inner in np.flatnonzero(np.abs(amplitudes) > 0):
            out_local = np.unravel_index(out_inner, local_dims)
            out_label = list(int(x) for x in label)
            for position, device in enumerate(support):
                out_label[device] = int(out_local[position])
            row = index.get(tuple(out_label))
            if row is not None:
                rows.append(row)
                cols.append(column)
                vals.append(amplitudes[out_inner])
    return sp.csr_matrix((np.asarray(vals, dtype=complex), (rows, cols)), shape=(size, size))


class Patch:
    """Retained-space model of a sub-chip with the solves and channels of the engine.

    Parameters
    ----------
    chip : Chip
        Sub-chip with its drive lines wired and no signal chain. It must use
        the rotating-wave approximation.
    excitations : int
        Excitation cutoff ``K``.
    options : dict or None
        QuTiP solver options for pulse segments.
    """

    def __init__(self, chip: Any, excitations: int, options: Mapping[str, Any] | None = None) -> None:
        from quchip import ExcitationCutoff, QuantumSequence

        self.chip = chip.with_space(ExcitationCutoff(int(excitations)))
        self.devices = tuple(device.label for device in self.chip.devices)
        self.dims = tuple(int(d) for d in self.chip.dims)
        self.options = dict(DEFAULT_OPTIONS if options is None else options)
        probe = QuantumSequence(self.chip)
        probe.delay(self.devices[0], 1.0)
        propagator = probe.propagator([0.0, 1.0], dissipation=False, options=self.options)
        self.levels = np.asarray(propagator.levels, dtype=int)
        self.totals = self.levels.sum(axis=1)
        self._index = _retained_index(self.levels)
        self._dress()
        self._dissipator()
        self._channels: dict[float, Any] = {}
        self._idle_blocks: list[Any] | None = None
        self._idle_hamiltonian: np.ndarray | None = None
        self._steady: np.ndarray | None = None
        self._norm: float | None = None

    @property
    def size(self) -> int:
        """Number of retained states."""
        return len(self.levels)

    def label_index(self, label: Mapping[str, int]) -> int:
        """Return the retained index of a product label given as a mapping.

        Parameters
        ----------
        label : mapping
            Device label to level; missing devices are in level 0.
        """
        key = tuple(int(label.get(device, 0)) for device in self.devices)
        if key not in self._index:
            raise KeyError(f"Label {dict(label)!r} is outside the retained space.")
        return self._index[key]

    def _dress(self) -> None:
        flat = np.ravel_multi_index(self.levels.T, self.dims)
        vectors = np.empty((self.size, self.size), dtype=complex)
        energies = np.empty(self.size)
        self.dressing_warnings: list[str] = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for column, label in enumerate(self.levels):
                mapping = {device: int(level) for device, level in zip(self.devices, label)}
                ket = np.asarray(self.chip.state(mapping).full()).reshape(-1)
                vectors[:, column] = ket[flat]
                energies[column] = float(self.chip.energy(mapping))
        self.dressing_warnings = sorted({str(w.message) for w in caught})
        defect = float(np.max(np.abs(vectors.conj().T @ vectors - np.eye(self.size))))
        if defect > 1e-6:
            raise RuntimeError(
                f"The dressed states of the retained labels are not orthonormal (defect {defect:.1e}); the static "
                "Hamiltonian must conserve the total excitation number."
            )
        self.vectors = vectors
        self.energies = energies

    def _dissipator(self) -> None:
        size = self.size
        identity = sp.identity(size, dtype=complex, format="csr")
        generator = sp.csr_matrix((size * size, size * size), dtype=complex)
        self.rates: list[tuple[str, str, float]] = []
        for operator, rate, support, source, channel, _paths in self.chip.collapse_contributions():
            value = complex(np.asarray(rate.matrix() if hasattr(rate, "matrix") else rate))
            gamma = float(value.real)
            if gamma <= 0.0:
                continue
            local = np.asarray(operator.matrix(), dtype=complex)
            jump = _lift_local(local, tuple(int(i) for i in support), self.levels, self.dims, self._index)
            product = (jump.conj().T @ jump).tocsr()
            generator = generator + gamma * (
                sp.kron(jump, jump.conj()) - 0.5 * sp.kron(product, identity) - 0.5 * sp.kron(identity, product.T)
            )
            self.rates.append((str(source), str(channel), gamma))
        self.generator = generator.tocsr()

    def channel(self, rho: np.ndarray, tau: float) -> np.ndarray:
        """Apply the decoherence channel for ``tau`` ns.

        Parameters
        ----------
        rho : numpy.ndarray
            Density matrix ``(s, s)`` or batch ``(k, s, s)``.
        tau : float
            Duration in ns.
        """
        if tau <= 0.0 or self.generator.nnz == 0:
            return rho
        size = self.size
        batch = rho.reshape(-1, size * size).T
        if size * size <= _DENSE_CHANNEL_LIMIT:
            key = round(float(tau), 12)
            channel = self._channels.get(key)
            if channel is None:
                channel = sla.expm(self.generator.toarray() * tau)
                self._channels[key] = channel
            out = channel @ batch
        else:
            out = self._taylor(batch, tau)
        return np.asarray(out).T.reshape(rho.shape)

    def _taylor(self, batch: np.ndarray, tau: float) -> np.ndarray:
        """Apply ``exp(tau L)`` to the columns of ``batch`` by a Taylor series on the sparse generator.

        The interval is split so that each piece has ``tau ||L||_1 <= 1/2``,
        and each series runs until its terms fall below double precision.
        """
        if self._norm is None:
            self._norm = float(abs(self.generator).sum(axis=0).max())
        pieces = max(1, math.ceil(tau * self._norm / 0.5))
        step = tau / pieces
        out = np.asarray(batch, dtype=complex)
        for _ in range(pieces):
            term = out
            total = out.copy()
            for order in range(1, 60):
                term = (self.generator @ term) * (step / order)
                total += term
                if np.abs(term).max() <= 1e-17 * max(1.0, float(np.abs(total).max())):
                    break
            out = total
        return out

    def solve(self, segment: Segment, substeps: int) -> SolvedSegment:
        """Solve the substep propagators of a segment placed at ``t = 0``.

        Parameters
        ----------
        segment : Segment
            Tones to play.
        substeps : int
            Number of equal substeps; dissipation is split around each.
        """
        from quchip import GaussianDRAG, QuantumSequence

        sequence = QuantumSequence(self.chip)
        for line, amplitude in segment.tones:
            if amplitude == 0:
                continue
            envelope = GaussianDRAG(duration=segment.duration, sigmas=segment.sigmas, amplitude=abs(amplitude),
                                    beta=segment.drag)
            sequence.schedule(line, envelope=envelope, freq=segment.carrier, phase=float(np.angle(amplitude)),
                              start_time=0.0)
        from quchip.results.propagator import Propagator

        bounds = np.linspace(0.0, segment.duration, substeps + 1)
        if all(amplitude == 0 for _line, amplitude in segment.tones):
            return SolvedSegment(segment, [self.idle_unitary(stop - start)
                                           for start, stop in zip(bounds[:-1], bounds[1:])])
        first = sequence.propagator(bounds[:2], dissipation=False, options=self.options,
                                    frame=float(segment.carrier))
        levels = np.asarray(first.levels, dtype=int)
        if levels.shape != self.levels.shape or np.any(levels != self.levels):
            raise RuntimeError("The propagator's retained labels changed between solves.")
        steps = [np.asarray(first.matrix, dtype=complex)]
        for start, stop in zip(bounds[1:-1], bounds[2:]):
            # The assembled problem holds the whole schedule; only its time window changes.
            problem = replace(first._problem, tlist=np.array([start, stop]))
            steps.append(np.asarray(Propagator.from_problem(problem).matrix, dtype=complex))
        return SolvedSegment(segment, steps)

    def idle_unitary(self, duration: float) -> np.ndarray:
        """Return the lab-frame free propagator for ``duration`` ns.

        Parameters
        ----------
        duration : float
            Duration in ns.
        """
        phases = np.exp(-2j * math.pi * self.energies * duration)
        return (self.vectors * phases[None, :]) @ self.vectors.conj().T

    def _idle_reference(self) -> float:
        """Mean dressed single-excitation energy in GHz, the rotation of the idle frame."""
        single = self.energies[self.totals == 1]
        return float(np.mean(single)) if single.size else 0.0

    def _idle_block(self, q: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the flat indices and the generator of coherence order ``q`` in the idle frame.

        The frame rotates every excitation at :meth:`_idle_reference`, which
        leaves only detunings, anharmonicities and couplings in the block.
        """
        size = self.size
        if self._idle_hamiltonian is None:
            hamiltonian = (self.vectors * self.energies[None, :]) @ self.vectors.conj().T
            self._idle_hamiltonian = hamiltonian - self._idle_reference() * np.diag(self.totals.astype(float))
        hamiltonian = self._idle_hamiltonian
        order = (self.totals[:, None] - self.totals[None, :]).reshape(-1)
        index = np.flatnonzero(order == q)
        if index.size > _IDLE_BLOCK_LIMIT:
            raise ValueError(f"The idle block of coherence order {q} has {index.size} elements; reduce the patch "
                             "size or the excitation cutoff.")
        rows, cols = np.divmod(index, size)
        # Row-major vec: (H rho - rho H) maps (a, b) <- (c, d) with H[a, c] delta_bd - delta_ac H[d, b].
        coherent = (hamiltonian[np.ix_(rows, rows)] * (cols[:, None] == cols[None, :])
                    - (rows[:, None] == rows[None, :]) * hamiltonian[np.ix_(cols, cols)].T)
        return index, -2j * math.pi * coherent + self.generator[index][:, index].toarray()

    def _build_idle(self) -> list[Any]:
        """Diagonalize the idle Liouvillian in each coherence-order block."""
        blocks = []
        top = int(self.totals.max())
        for q in range(-top, top + 1):
            index, block = self._idle_block(q)
            if index.size == 0:
                continue
            values, right = np.linalg.eig(block)
            try:
                left = np.linalg.inv(right)
                # Frobenius-norm product: a cheap upper bound of the 2-norm condition number.
                condition = float(np.linalg.norm(right) * np.linalg.norm(left))
            except np.linalg.LinAlgError:
                left, condition = None, math.inf
            blocks.append((q, index, block, values, right, left, condition))
        return blocks

    def idle(self, rho: np.ndarray, duration: float) -> np.ndarray:
        """Apply the exact open-system idle for ``duration`` ns.

        Parameters
        ----------
        rho : numpy.ndarray
            Density matrix ``(s, s)`` or batch ``(k, s, s)``.
        duration : float
            Duration in ns.
        """
        if duration <= 0.0:
            return rho
        if self._idle_blocks is None:
            self._idle_blocks = self._build_idle()
        size = self.size
        flat = rho.reshape(-1, size * size).T
        out = np.empty_like(flat, dtype=complex)
        reference = self._idle_reference()
        for q, index, block, values, right, left, condition in self._idle_blocks:
            rotation = np.exp(-2j * math.pi * reference * duration * q)
            if left is not None and condition < 1e8:
                evolved = right @ (np.exp(values * duration)[:, None] * (left @ flat[index]))
            else:
                evolved = sla.expm(block * duration) @ flat[index]
            out[index] = rotation * evolved
        return out.T.reshape(rho.shape)

    def steady_state(self) -> np.ndarray:
        """Return the stationary state of the idle Liouvillian.

        Without collapse channels the dressed ground state is returned. When
        the stationary state is not unique, for example for a lossless device
        that no coupling links to a lossy one, the state that a long idle
        reaches from the ground state is returned.
        """
        if self.generator.nnz == 0:
            return self.product_state()
        if self._steady is None:
            index, block = self._idle_block(0)
            rows, cols = np.divmod(index, self.size)
            trace = (rows == cols).astype(complex)
            # The diagonal rows sum to zero (trace preservation); replace one by the normalization.
            system = block.copy()
            replaced = int(np.flatnonzero(rows == cols)[0])
            system[replaced] = trace
            rhs = np.zeros(index.size, dtype=complex)
            rhs[replaced] = 1.0
            try:
                solution = np.linalg.solve(system, rhs)
            except np.linalg.LinAlgError:
                solution = None
            if solution is None or not np.all(np.isfinite(solution)):
                rho = self._settled()
            else:
                flat = np.zeros(self.size * self.size, dtype=complex)
                flat[index] = solution
                rho = flat.reshape(self.size, self.size)
            self._steady = 0.5 * (rho + rho.conj().T)
        return self._steady.copy()

    def _settled(self) -> np.ndarray:
        """Return the state after an idle of 50 times the slowest decay time, from the ground state."""
        if self._idle_blocks is None:
            self._idle_blocks = self._build_idle()
        values = next(block[3] for block in self._idle_blocks if block[0] == 0)
        rates = -values.real[values.real < -1e-12]
        return self.idle(self.product_state(), 50.0 / float(rates.min()))

    def placement(self, solved: SolvedSegment, start: float, phase: float) -> np.ndarray:
        """Return the diagonal of ``W`` that places a segment at ``start`` with frame ``phase``.

        Parameters
        ----------
        solved : SolvedSegment
            Solved segment.
        start : float
            Start time in ns.
        phase : float
            Accumulated virtual-Z phase of the segment's frame, in rad.
        """
        angle = phase - 2.0 * math.pi * solved.segment.carrier * start
        return np.exp(1j * angle * self.totals)

    def pulse(self, rho: np.ndarray, solved: SolvedSegment, start: float, phase: float, *,
              dissipation: bool = True) -> np.ndarray:
        """Apply a solved segment placed at ``start`` with frame ``phase``.

        Parameters
        ----------
        rho : numpy.ndarray
            Density matrix ``(s, s)`` or batch ``(k, s, s)``.
        solved : SolvedSegment
            Solved segment.
        start : float
            Start time in ns.
        phase : float
            Accumulated virtual-Z phase of the segment's frame, in rad.
        dissipation : bool, default=True
            Apply the decoherence channel.
        """
        w = self.placement(solved, start, phase)
        if dissipation and self.size * self.size <= _DENSE_CHANNEL_LIMIT:
            # Dense channel of the segment at t = 0; a placement conjugates it by W.
            if solved.superoperator is None:
                size = self.size
                basis = np.eye(size * size, dtype=complex).reshape(size * size, size, size)
                solved.superoperator = self._strang(basis, solved, np.ones(size)).reshape(size * size, -1).T
            weights = (w[:, None] * w.conj()[None, :]).reshape(-1)
            flat = rho.reshape(-1, self.size * self.size)
            out = weights[None, :] * ((weights.conj()[None, :] * flat) @ solved.superoperator.T)
            return out.reshape(rho.shape)
        return self._strang(rho, solved, w, dissipation=dissipation)

    def _strang(self, rho: np.ndarray, solved: SolvedSegment, w: np.ndarray, *,
                dissipation: bool = True) -> np.ndarray:
        """Apply the substeps with half decoherence steps around each, merged between substeps."""
        half = solved.segment.duration / (2 * len(solved.steps))
        if dissipation:
            rho = self.channel(rho, half)
        for index, unitary in enumerate(solved.steps):
            placed = w[:, None] * unitary * w.conj()[None, :]
            rho = placed @ rho @ placed.conj().T
            if dissipation:
                rho = self.channel(rho, half if index == len(solved.steps) - 1 else 2 * half)
        return rho

    def product_state(self, populations: Mapping[str, Sequence[float]] | None = None) -> np.ndarray:
        """Return a dressed state with independent level populations per device.

        Parameters
        ----------
        populations : mapping or None, default=None
            Device label to level populations. Missing devices are in level 0.
            ``None`` gives the dressed ground state.
        """
        weights = np.ones(self.size)
        for position, device in enumerate(self.devices):
            local = np.zeros(self.dims[position])
            given = (populations or {}).get(device)
            if given is None:
                local[0] = 1.0
            else:
                values = np.asarray(given, dtype=float)
                local[: min(len(values), len(local))] = values[: len(local)]
            weights = weights * local[self.levels[:, position]]
        weights = weights / weights.sum()
        return (self.vectors * weights[None, :]) @ self.vectors.conj().T

    def dressed_populations(self, rho: np.ndarray) -> np.ndarray:
        """Return the populations of the dressed states, in retained-label order.

        Parameters
        ----------
        rho : numpy.ndarray
            Density matrix ``(s, s)``.
        """
        return np.real(np.einsum("ia,ij,ja->a", self.vectors.conj(), rho, self.vectors))

    def populations(self, rho: np.ndarray, measured: Sequence[str]) -> np.ndarray:
        """Return joint dressed-label populations of the measured devices.

        Parameters
        ----------
        rho : numpy.ndarray
            Density matrix ``(s, s)``.
        measured : sequence of str
            Device labels; each gets an axis of length 3 (levels 0, 1, and 2
            or above).
        """
        diagonal = self.dressed_populations(rho)
        positions = [self.devices.index(device) for device in measured]
        joint = np.zeros((3,) * len(positions))
        index = tuple(np.minimum(self.levels[:, p], 2) for p in positions)
        np.add.at(joint, index, diagonal)
        return np.clip(joint, 0.0, None)


class Evolution:
    """Density matrix advancing through circuit steps on a patch.

    The evolution keeps the lab time and the virtual-Z phase of every frame,
    so a circuit can be continued, and :meth:`branch` copies it to share a
    prefix between circuits.

    Parameters
    ----------
    patch : Patch
        Patch to evolve on.
    segments : mapping
        Solved segments keyed by :attr:`Pulse.key`.
    rho : numpy.ndarray
        Initial density matrix in the lab frame at ``t = 0``.
    dissipation : bool, default=True
        Apply decoherence.
    """

    def __init__(self, patch: Patch, segments: Mapping[Any, SolvedSegment], rho: np.ndarray, *,
                 dissipation: bool = True) -> None:
        self.patch = patch
        self.segments = segments
        self.rho = rho
        self.dissipation = dissipation
        self.time = 0.0
        self.phases: dict[str, float] = {}

    def branch(self) -> "Evolution":
        """Return an independent copy."""
        other = Evolution(self.patch, self.segments, self.rho.copy(), dissipation=self.dissipation)
        other.time = self.time
        other.phases = dict(self.phases)
        return other

    def apply(self, *steps: Any) -> "Evolution":
        """Apply circuit steps in order and return ``self``.

        Parameters
        ----------
        *steps : Pulse, Idle or VirtualZ
            Circuit steps.
        """
        patch = self.patch
        for step in steps:
            if isinstance(step, VirtualZ):
                self.phases[step.frame] = self.phases.get(step.frame, 0.0) + float(step.angle)
            elif isinstance(step, Pulse):
                solved = self.segments[step.key]
                self.rho = patch.pulse(self.rho, solved, self.time, self.phases.get(solved.segment.frame, 0.0),
                                       dissipation=self.dissipation)
                self.time += solved.segment.duration
            elif isinstance(step, Idle):
                duration = float(step.duration)
                if duration > 0:
                    if self.dissipation:
                        self.rho = patch.idle(self.rho, duration)
                    else:
                        unitary = patch.idle_unitary(duration)
                        self.rho = unitary @ self.rho @ unitary.conj().T
                    self.time += duration
            else:
                raise TypeError(f"Unknown circuit step {step!r}.")
        return self


def run(patch: Patch, program: Sequence[Any], rho: np.ndarray, segments: Mapping[Any, SolvedSegment], *,
        dissipation: bool = True) -> np.ndarray:
    """Evolve a density matrix through a circuit and return the final state.

    Parameters
    ----------
    patch : Patch
        Patch to evolve on.
    program : sequence
        :class:`Pulse`, :class:`Idle` and :class:`VirtualZ` steps.
    rho : numpy.ndarray
        Initial density matrix in the lab frame at ``t = 0``.
    segments : mapping
        Solved segments keyed by :attr:`Pulse.key`.
    dissipation : bool, default=True
        Apply decoherence.
    """
    return Evolution(patch, segments, rho, dissipation=dissipation).apply(*program).rho
