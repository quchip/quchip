"""Simulated processor: true chip, drift, local patches and native gates."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from quchip.rl._engine import DEFAULT_OPTIONS, Evolution, Patch, Segment, SolvedSegment
from quchip.rl.drift import Drift
from quchip.rl.readout import ReadoutModel

__all__ = ["GateKnobs", "Processor"]

_TRANSFER_PROBE = 0.05  # GHz offset used to check that the signal chain is flat in frequency


@dataclass(frozen=True)
class GateKnobs:
    """Programmed settings of a single-qubit DRAG gate.

    Parameters
    ----------
    amplitude : float
        Peak amplitude of the main tone in GHz.
    drag : float
        DRAG coefficient in ns, shared by every tone of the gate.
    frequency : float
        Carrier and frame frequency in GHz. Every tone of the gate plays at
        this frequency, and virtual Z rotations and idles of the qubit are
        referenced to it.
    cancel : mapping, optional
        Line label to the complex amplitude of a cancellation tone, relative
        to the main tone. The tone plays the same envelope on that line.
    """

    amplitude: float
    drag: float
    frequency: float
    cancel: Mapping[str, complex] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "cancel", {str(k): complex(v) for k, v in dict(self.cancel).items()})

    def key(self) -> tuple[Any, ...]:
        """Return a hashable key of the settings."""
        return (float(self.amplitude), float(self.drag), float(self.frequency),
                tuple(sorted((k, v.real, v.imag) for k, v in self.cancel.items())))


def _require_supported(chip: Any) -> None:
    """Raise if the chip breaks an assumption of the patch engine."""
    from quchip.approximations import RWA
    from quchip.control.drive import ChargeDrive

    if not isinstance(chip.approximation, RWA):
        raise ValueError("The processor needs a chip with the RWA approximation, so that the static Hamiltonian "
                         "conserves the total excitation number.")
    if not chip.excitation_structure().conserves:
        raise ValueError("The processor needs a static Hamiltonian that conserves the total excitation number.")
    if chip.dynamic_contributions():
        raise ValueError("The processor does not support time-dependent device or coupling terms.")
    for operator, _rate, support, source, channel, _paths in chip.collapse_contributions():
        if len(support) != 1:
            raise ValueError(f"Collapse channel {channel!r} of {source!r} acts on several devices; the processor "
                             "supports local channels only.")
        rows, cols = np.nonzero(np.abs(np.asarray(operator.matrix())) > 1e-12)
        if np.unique(rows - cols).size > 1:
            raise ValueError(f"Collapse channel {channel!r} of {source!r} mixes excitation-number changes; the "
                             "processor needs jump operators that each change the excitation number by a fixed "
                             "amount.")
    equipment = chip.control_equipment
    if equipment is None or not equipment.lines:
        raise ValueError("The processor needs one ChargeDrive line per calibrated qubit.")
    for line in equipment.lines:
        if type(line) is not ChargeDrive:
            raise ValueError(f"Line {line.label!r} is a {type(line).__name__}; the processor supports ChargeDrive "
                             "lines only.")
    for transform in equipment.signal_chain:
        if not transform.linear_time_invariant:
            raise ValueError(f"Signal-chain transform {type(transform).__name__} is not linear and time-invariant.")


class Processor:
    """A chip with readout and drift, simulated gate by gate on local patches.

    The processor keeps a private *true* chip. Each gate is simulated on the
    patch of its qubit: the qubit, its coupling neighbours within ``hops``,
    and further devices that the gate's tones reach strongly enough to
    matter. Patches keep the product labels with at most ``excitations``
    total excitations.

    Parameters
    ----------
    chip : Chip
        True chip. It must use the RWA approximation, have one
        :class:`~quchip.ChargeDrive` line per calibrated qubit, local collapse
        channels, and a signal chain of linear, time-invariant transforms
        without delays.
    readout : ReadoutModel or None, default=None
        Readout errors. ``None`` reads without error.
    drift : Drift or None, default=None
        Drift of frequencies, line gains and T1.
    hops : int, default=1
        Coupling-graph distance of the devices that every patch keeps.
    excitations : int, default=3
        Excitation cutoff of the patches. Three keeps a leaked target with one
        excited spectator.
    substeps : int, default=4
        Pulse substeps between which decoherence is applied.
    duration : float, default=40.0
        Gate duration in ns.
    sigmas : float, default=3.0
        Half-width of the Gaussian window in standard deviations.
    options : dict or None, default=None
        QuTiP solver options for pulse segments.
    victim_threshold : float, default=1e-5
        Squared leaked rotation angle in rad**2 above which a device outside
        the ``hops`` neighbourhood joins a gate's patch. A spectator rotation
        of this size costs about ``threshold / 18`` of average gate fidelity.
    max_devices : int, default=5
        Largest patch. The ``hops`` neighbourhood is always kept; further
        devices join in order of their leaked rotation until the cap.

    Notes
    -----
    Every patch renormalizes the bare frequencies of its devices so that their
    patch-dressed 0-1 frequencies equal those of the whole chip. Without this,
    a device at the patch boundary would lose the shift from its outer
    neighbours, of order ``g**2 / Delta``. Static ZZ with devices outside the
    patch is not included, and tones on lines of devices outside the patch
    are dropped; :meth:`oracle` reports the largest dropped rotation.
    """

    def __init__(self, chip: Any, *, readout: ReadoutModel | None = None, drift: Drift | None = None,
                 hops: int = 1, excitations: int = 3, substeps: int = 4, duration: float = 40.0,
                 sigmas: float = 3.0, options: Mapping[str, Any] | None = None,
                 victim_threshold: float = 1e-5, max_devices: int = 5) -> None:
        _require_supported(chip)
        self._base = chip.clone()
        self.readout = readout or ReadoutModel()
        self.drift = drift or Drift()
        self.hops = int(hops)
        self.excitations = int(excitations)
        self.substeps = int(substeps)
        self.duration = float(duration)
        self.sigmas = float(sigmas)
        self.options = dict(DEFAULT_OPTIONS if options is None else options)
        self.victim_threshold = float(victim_threshold)
        self.max_devices = int(max_devices)
        equipment = self._base.control_equipment
        self.lines: dict[str, str] = {}
        for line in equipment.lines:
            target = line.target_label
            if target in self.lines:
                raise ValueError(f"Device {target!r} has two ChargeDrive lines.")
            self.lines[target] = line.label
        self.qubits = tuple(d.label for d in self._base.devices if d.label in self.lines)
        self._device_of_line = {line: device for device, line in self.lines.items()}
        self._graph: dict[str, set[str]] = {d.label: set() for d in self._base.devices}
        for coupling in self._base.couplings:
            self._graph[coupling.device_a_label].add(coupling.device_b_label)
            self._graph[coupling.device_b_label].add(coupling.device_a_label)
        self._noise = self._base_noise()
        self.clock = 0.0
        self._chip: Any = None
        self._patches: dict[tuple[str, tuple[str, ...]], Patch] = {}
        self._solved: dict[tuple[Any, ...], SolvedSegment] = {}
        self._frequencies: dict[str, float] | None = None
        self._drift_state: dict[str, list[np.ndarray]] | None = None
        self._offsets = {"frequency": np.zeros(len(self.qubits)), "amplitude": np.zeros(len(self.qubits)),
                         "common_amplitude": np.zeros(1), "t1": np.zeros(len(self.qubits))}
        self._invalidate()

    # ------------------------------------------------------------------ structure
    def neighbours(self, device: str, hops: int = 1) -> tuple[str, ...]:
        """Return the devices within ``hops`` coupling-graph steps, in chip order.

        Parameters
        ----------
        device : str
            Device label.
        hops : int, default=1
            Graph distance.
        """
        seen = {device}
        frontier = {device}
        for _ in range(int(hops)):
            frontier = {n for d in frontier for n in self._graph[d]} - seen
            seen |= frontier
        seen.discard(device)
        return tuple(d.label for d in self._base.devices if d.label in seen)

    @property
    def chip(self) -> Any:
        """The true chip with the current drift applied (privileged)."""
        if self._chip is None:
            self._chip = self._drifted_chip()
        return self._chip

    def _base_noise(self) -> dict[str, tuple[float | None, float | None]]:
        noise: dict[str, tuple[float | None, float | None]] = {}
        for device in self._base.devices:
            t1 = getattr(device, "T1", None)
            t2 = getattr(device, "T2", None)
            t1 = None if t1 is None else float(t1)
            gamma_phi = None
            if t2 is not None:
                gamma_phi = 1.0 / float(t2) - (0.0 if t1 is None else 1.0 / (2.0 * t1))
            noise[device.label] = (t1, gamma_phi)
        return noise

    def _drifted_chip(self) -> Any:
        bindings: dict[str, Any] = {}
        for index, qubit in enumerate(self.qubits):
            offset = float(self._offsets["frequency"][index])
            if offset:
                bindings[f"{qubit}.freq"] = float(self._base.parameters[f"{qubit}.freq"]) + offset
            t1, gamma_phi = self._noise[qubit]
            scale = 1.0 + float(self._offsets["t1"][index])
            if t1 is not None and scale != 1.0:
                drifted = t1 * max(scale, 0.05)
                bindings[f"{qubit}.T1"] = drifted
                if gamma_phi is not None:
                    t2 = 1.0 / (1.0 / (2.0 * drifted) + gamma_phi)
                    bindings[f"{qubit}.T2"] = min(t2, float(np.nextafter(2.0 * drifted, 0.0)))
        return self._base.with_params(bindings) if bindings else self._base

    def _invalidate(self) -> None:
        self._chip = None
        self._patches = {}
        self._solved = {}
        self._frequencies = None
        self._transfers: dict[str, dict[str, complex]] = {}
        self.version = getattr(self, "version", -1) + 1

    # ------------------------------------------------------------------ drift
    def reset_drift(self, rng: np.random.Generator) -> None:
        """Draw a stationary drift state and set the lab clock to zero.

        Parameters
        ----------
        rng : numpy.random.Generator
            Random generator of the drift stream.
        """
        self.clock = 0.0
        self._drift_state = self.drift.initial(rng, len(self.qubits), len(self.qubits)) if self.drift.active \
            else None
        self._apply_drift()

    def advance(self, seconds: float, rng: np.random.Generator) -> None:
        """Advance the lab clock and the drift.

        Parameters
        ----------
        seconds : float
            Lab time in s.
        rng : numpy.random.Generator
            Random generator of the drift stream.
        """
        self.clock += float(seconds)
        if self._drift_state is None:
            return
        self._drift_state = self.drift.advance(self._drift_state, seconds, rng)
        self._apply_drift()

    def _apply_drift(self) -> None:
        if self._drift_state is None:
            offsets = {name: np.zeros_like(value) for name, value in self._offsets.items()}
        else:
            offsets = self.drift.offsets(self._drift_state, len(self.qubits), len(self.qubits))
        changed = any(not np.array_equal(offsets[name], self._offsets[name]) for name in self._offsets)
        self._offsets = offsets
        if changed:
            self._invalidate()

    @property
    def offsets(self) -> dict[str, np.ndarray]:
        """Current drift offsets per field, one entry per qubit (privileged)."""
        return {name: value.copy() for name, value in self._offsets.items()}

    # ------------------------------------------------------------------ true parameters
    def frequencies(self) -> dict[str, float]:
        """Dressed 0-1 frequencies of every device in GHz, with the others in 0 (privileged)."""
        if self._frequencies is None:
            from quchip import ExcitationCutoff

            single = self.chip.with_space(ExcitationCutoff(1))
            self._frequencies = {d.label: float(single.freq(d.label)) for d in self._base.devices}
        return dict(self._frequencies)

    def transfer(self, line: str) -> dict[str, complex]:
        """Return the delivered complex amplitude on each line per unit programmed on ``line``.

        The value includes the signal chain and the current gain drift. It
        does not depend on frequency, which the processor checks.

        Parameters
        ----------
        line : str
            Programmed line label.
        """
        if line not in self._transfers:
            equipment = self.chip.control_equipment
            reference = 5.0
            values = {k: complex(v) for k, v in equipment.tone_transfer(line, reference).items()}
            for probe in (reference - _TRANSFER_PROBE, reference + _TRANSFER_PROBE):
                other = {k: complex(v) for k, v in equipment.tone_transfer(line, probe).items()}
                if set(other) != set(values) or any(abs(other[k] - values[k]) > 1e-9 * max(1.0, abs(values[k]))
                                                    for k in values):
                    raise ValueError("The signal chain transfer depends on frequency (for example through a "
                                     "delay); the processor supports flat transfers only.")
            index = self.qubits.index(self._device_of_line[line]) if self._device_of_line.get(line) in self.qubits \
                else None
            gain = 1.0 + float(self._offsets["common_amplitude"][0])
            if index is not None:
                gain *= 1.0 + float(self._offsets["amplitude"][index])
            self._transfers[line] = {k: gain * v for k, v in values.items()}
        return dict(self._transfers[line])

    # ------------------------------------------------------------------ patches
    def _programmed(self, qubit: str, knobs: GateKnobs) -> dict[str, complex]:
        tones = {self.lines[qubit]: complex(knobs.amplitude)}
        for line, ratio in knobs.cancel.items():
            if line not in self._device_of_line:
                raise KeyError(f"Unknown cancellation line {line!r}.")
            tones[line] = tones.get(line, 0.0) + complex(knobs.amplitude) * ratio
        return tones

    def delivered(self, qubit: str, knobs: GateKnobs) -> dict[str, complex]:
        """Return the delivered complex amplitude on every reached line for a gate.

        Parameters
        ----------
        qubit : str
            Gate qubit.
        knobs : GateKnobs
            Gate settings.
        """
        out: dict[str, complex] = {}
        for line, amplitude in self._programmed(qubit, knobs).items():
            for reached, value in self.transfer(line).items():
                out[reached] = out.get(reached, 0.0) + value * amplitude
        return out

    def _leaked_angle(self, device: str, amplitude: complex, carrier: float) -> float:
        """Rotation angle in rad that a tone of the gate envelope drives on ``device``."""
        sigma = self.duration / (2.0 * self.sigmas)
        area = abs(amplitude) * sigma * math.sqrt(2.0 * math.pi)
        detuning = self.frequencies()[device] - carrier
        return 2.0 * math.pi * area * math.exp(-0.5 * (2.0 * math.pi * detuning * sigma) ** 2)

    def _leaks(self, gates: Sequence[tuple[str, GateKnobs]]) -> dict[str, float]:
        """Largest squared rotation angle in rad**2 that the gates' tones drive on each device."""
        leaks: dict[str, float] = {}
        for gate_qubit, knobs in gates:
            for line, amplitude in self.delivered(gate_qubit, knobs).items():
                device = self._device_of_line.get(line)
                if device is not None:
                    angle = self._leaked_angle(device, amplitude, knobs.frequency) ** 2
                    leaks[device] = max(leaks.get(device, 0.0), angle)
        return leaks

    def patch_devices(self, qubit: str, gates: Sequence[tuple[str, GateKnobs]] = ()) -> tuple[str, ...]:
        """Return the devices of a patch, in chip order.

        The patch keeps ``qubit``, the gate qubits and the neighbourhood of
        ``qubit`` within ``hops``. Other devices on which the gates' tones
        drive a squared rotation angle above ``victim_threshold`` join in
        order of that angle, up to ``max_devices``.

        Parameters
        ----------
        qubit : str
            Centre qubit.
        gates : sequence of (str, GateKnobs), optional
            Gates played on the patch.
        """
        members = {qubit, *self.neighbours(qubit, self.hops), *(gate_qubit for gate_qubit, _ in gates)}
        leaks = self._leaks(gates)
        ranked = sorted((angle, device) for device, angle in leaks.items()
                        if device not in members and angle > self.victim_threshold)
        for _angle, device in reversed(ranked):
            if len(members) >= self.max_devices:
                break
            members.add(device)
        return tuple(d.label for d in self._base.devices if d.label in members)

    def patch(self, devices: Sequence[str]) -> Patch:
        """Return the patch on ``devices``, built from the current true chip.

        Parameters
        ----------
        devices : sequence of str
            Patch devices.
        """
        from quchip import ChargeDrive, ExcitationCutoff
        from quchip.chip.partition import internal_couplings, sub_chip

        devices = tuple(d.label for d in self._base.devices if d.label in set(devices))
        key = ("patch", devices)
        if key in self._patches:
            return self._patches[key]
        source = self.chip.clone()
        sub = sub_chip(source, [source[d] for d in devices], internal_couplings(source, devices), label=None)
        lines = [ChargeDrive(sub[d], label=self.lines[d]) for d in devices if d in self.lines]
        if lines:
            sub.wire(*lines)
        targets = self.frequencies()
        for _ in range(30):
            single = sub.with_space(ExcitationCutoff(1))
            errors = {d: targets[d] - float(single.freq(d)) for d in devices}
            if max(abs(e) for e in errors.values()) < 1e-10:
                break
            sub = sub.with_params({f"{d}.freq": float(sub.parameters[f"{d}.freq"]) + errors[d] for d in devices})
        else:
            raise RuntimeError("The patch frequency renormalization did not converge.")
        patch = Patch(sub, self.excitations, self.options)
        self._patches[key] = patch
        return patch

    # ------------------------------------------------------------------ gates
    def segment(self, qubit: str, knobs: GateKnobs, devices: Sequence[str]) -> Segment:
        """Return the delivered segment of a gate, restricted to patch lines.

        Parameters
        ----------
        qubit : str
            Gate qubit, whose frame the tones follow.
        knobs : GateKnobs
            Gate settings.
        devices : sequence of str
            Patch devices; tones on other lines are dropped.
        """
        kept = {self.lines[d] for d in devices if d in self.lines}
        tones = tuple(sorted((line, value) for line, value in self.delivered(qubit, knobs).items() if line in kept))
        return Segment(qubit, float(knobs.frequency), self.duration, self.sigmas, float(knobs.drag), tones)

    def solve(self, qubit: str, knobs: GateKnobs, devices: Sequence[str]) -> SolvedSegment:
        """Solve a gate on a patch, reusing earlier solves of the same settings.

        Parameters
        ----------
        qubit : str
            Gate qubit.
        knobs : GateKnobs
            Gate settings.
        devices : sequence of str
            Patch devices.
        """
        patch = self.patch(devices)
        key = (patch.devices, qubit, knobs.key())
        solved = self._solved.get(key)
        if solved is None:
            solved = patch.solve(self.segment(qubit, knobs, patch.devices), self.substeps)
            if len(self._solved) > 256:
                self._solved.clear()
            self._solved[key] = solved
        return solved

    def evolution(self, devices: Sequence[str], gates: Mapping[Any, tuple[str, GateKnobs]], *,
                  dissipation: bool = True, thermal: bool = True) -> Evolution:
        """Start an evolution on a patch with solved gates.

        Parameters
        ----------
        devices : sequence of str
            Patch devices.
        gates : mapping
            Pulse key to ``(qubit, knobs)``.
        dissipation : bool, default=True
            Apply decoherence.
        thermal : bool, default=True
            Start from the patch's stationary state; otherwise from the dressed
            ground state.
        """
        patch = self.patch(devices)
        segments = {key: self.solve(qubit, knobs, patch.devices) for key, (qubit, knobs) in gates.items()}
        rho = patch.steady_state() if (thermal and dissipation) else patch.product_state()
        return Evolution(patch, segments, rho, dissipation=dissipation)

    # ------------------------------------------------------------------ privileged metrics
    def oracle(self, qubit: str, knobs: GateKnobs, *, spectators: Sequence[str] | None = None,
               angle: float = math.pi / 2, total: bool = True, reference_time: float = 1000.0) -> dict[str, Any]:
        """Return privileged errors of a qubit's gate (not available on hardware).

        ``error`` is the gauge-optimized coherent infidelity on the code space
        plus the frame term; it excludes decoherence, which the knobs cannot
        change. ``total`` and ``coherence_floor`` include decoherence.

        Parameters
        ----------
        qubit : str
            Gate qubit.
        knobs : GateKnobs
            Gate settings.
        spectators : sequence of str or None, default=None
            Code-space spectators; ``None`` uses the coupling neighbours.
        angle : float, default=pi/2
            Ideal rotation angle in rad.
        total : bool, default=True
            Also compute the open-system errors.
        reference_time : float, default=1000.0
            Idle time in ns over which the frame error is charged.
        """
        from quchip.rl._oracle import frame_error, gate_metrics

        devices = self.patch_devices(qubit, [(qubit, knobs)])
        patch = self.patch(devices)
        solved = self.solve(qubit, knobs, patch.devices)
        if spectators is None:
            spectators = tuple(d for d in self.neighbours(qubit) if d in patch.devices)
        true = self.frequencies()
        detuning = true[qubit] - float(knobs.frequency)
        frequencies = dict(true, **{qubit: float(knobs.frequency)})
        metrics = gate_metrics(patch, solved, qubit, tuple(spectators), frequencies, true_frequencies=true,
                               angle=angle, total=total)
        outside = [a for d, a in self._leaks([(qubit, knobs)]).items() if d not in patch.devices]
        metrics["dropped_leak"] = max(outside, default=0.0)
        metrics["detuning"] = detuning
        metrics["frame"] = frame_error(detuning, reference_time)
        metrics["error"] = metrics["coherent"] + metrics["frame"]
        metrics["patch"] = patch.devices
        return metrics
