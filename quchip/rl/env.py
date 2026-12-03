"""Gymnasium environment for calibrating single-qubit gates on simulated chips."""

from __future__ import annotations

import functools
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from quchip.rl import _require_gymnasium
from quchip.rl.chips import DevicePriors, Nominal, lattice_edges, random_chip
from quchip.rl.drift import Drift, OrnsteinUhlenbeck, RandomTelegraph
from quchip.rl.estimators import estimate, estimated_error
from quchip.rl.experiments import ExperimentPlan, run_experiments
from quchip.rl.processor import GateKnobs, Processor

__all__ = ["CalibrationEnv", "TASKS", "Task", "reference_gate"]

if TYPE_CHECKING:
    import gymnasium
else:
    gymnasium = _require_gymnasium()

_SPLITS = {"train": 0, "test": 1}


@dataclass(frozen=True)
class Task:
    """Settings of a calibration task.

    Parameters
    ----------
    topology : {"line", "ring"}, default="line"
        Chip lattice.
    size : int, default=1
        Number of qubits.
    calibrated : tuple of int, default=(0,)
        Indices of the qubits whose gates the agent calibrates.
    priors : DevicePriors, default=DevicePriors()
        Distributions of the chip parameters.
    plan : ExperimentPlan, default=ExperimentPlan()
        Experiments run after every action.
    max_steps : int, default=20
        Steps per episode; the episode is truncated after the last.
    cancel : bool, default=False
        Give every calibrated qubit cancellation knobs on its neighbours'
        lines. The victim experiment, which measures what they cancel, runs
        when ``plan.victims`` is also set.
    drift : Drift or None, default=None
        Drift processes; ``None`` keeps the chip static.
    step_time : float, default=60.0
        Lab time per step in s, over which drift advances.
    level_reward : bool, default=False
        Reward the level of the potential instead of its change.
    error_floor : float, default=1e-6
        Smallest oracle error the reward distinguishes.
    measured_floor : float, default=1e-5
        Smallest estimated error the measured reward distinguishes.
    success_error : float, default=1e-4
        Oracle error below which every qubit counts as calibrated.
    reference_time : float, default=1000.0
        Idle time in ns over which a frame error is charged.
    duration : float, default=40.0
        Gate duration in ns.
    substeps : int, default=5
        Pulse substeps of the decoherence splitting; see :class:`Processor`.
    miscalibration : tuple of float, default=(0.03, 0.2)
        Standard deviations of the initial amplitude error (relative) and
        DRAG error (ns), drawn around the starting settings.
    calibrated_start : bool, default=False
        Start from the design settings corrected for the true line gain and
        qubit frequency, as after a fresh calibration. Otherwise the
        amplitude assumes unit gain and the frequency is the coarse estimate.
    """

    topology: str = "line"
    size: int = 1
    calibrated: tuple[int, ...] = (0,)
    priors: DevicePriors = field(default_factory=DevicePriors)
    plan: ExperimentPlan = field(default_factory=ExperimentPlan)
    max_steps: int = 20
    cancel: bool = False
    drift: Drift | None = None
    step_time: float = 60.0
    level_reward: bool = False
    error_floor: float = 1e-6
    measured_floor: float = 1e-5
    success_error: float = 1e-4
    reference_time: float = 1000.0
    duration: float = 40.0
    substeps: int = 5
    miscalibration: tuple[float, float] = (0.03, 0.2)
    calibrated_start: bool = False


# Residual exchange in GHz of tunable couplers parked between qubits that sit 15-40 MHz apart.
_PARKED = (0.00005, 0.0002)

TASKS: dict[str, Task] = {
    "SX-Isolated": Task(
        size=1, priors=DevicePriors(crosstalk=None), plan=ExperimentPlan(shots=256), max_steps=20),
    "CrosstalkCancel": Task(
        size=3, calibrated=(1,), cancel=True, max_steps=40,
        priors=DevicePriors(neighbour_detuning=(0.015, 0.04), coupling=_PARKED, crosstalk=(-35.0, -20.0)),
        plan=ExperimentPlan(victims=True, victim_gates=(1, 4, 16), shots=512)),
    "DriftTracking": Task(
        size=1, priors=DevicePriors(crosstalk=None), plan=ExperimentPlan(shots=64), max_steps=144,
        step_time=600.0, level_reward=True, miscalibration=(0.0, 0.0), calibrated_start=True,
        drift=Drift(frequency=OrnsteinUhlenbeck(1e-5, 7200.0),
                    amplitude=OrnsteinUhlenbeck(0.02, 10800.0),
                    common_amplitude=OrnsteinUhlenbeck(0.01, 21600.0),
                    t1=RandomTelegraph((-0.3, 0.0), (1 / 7200.0, 1 / 3600.0)))),
    "ChipCalibration-8q": Task(
        topology="ring", size=8, calibrated=tuple(range(8)), cancel=True, max_steps=40,
        priors=DevicePriors(frequencies=(5.0, 5.03, 5.06, 5.09), frequency_spread=0.004, coupling=_PARKED,
                            crosstalk=(-35.0, -20.0)),
        plan=ExperimentPlan(victims=True, victim_gates=(1, 4, 16), shots=256)),
}
"""Registered tasks. Each is registered as ``quchip/<name>-v0`` with the measured
reward and as ``quchip/<name>-Oracle-v0`` with the oracle reward.

``SX-Isolated`` calibrates one qubit without neighbours. ``CrosstalkCancel``
calibrates the middle qubit of a line of three whose neighbours sit 15 to
40 MHz away, with tunable couplers parked at a residual exchange of 50 to
200 kHz and -35 to -20 dB of line crosstalk; on about nine chips in ten only
cancellation tones on the neighbour lines bring its error below the success
threshold. ``DriftTracking`` keeps a calibrated qubit calibrated while its
frequency, line gain and T1 drift over 24 hours of lab time.
``ChipCalibration-8q`` calibrates every qubit of a ring of eight with the
couplers and crosstalk of ``CrosstalkCancel``; its design frequencies of 5.00
to 5.09 GHz in 30 MHz steps repeat around the ring."""


@functools.lru_cache(maxsize=32)
def reference_gate(anharmonicity: float, duration: float, sigmas: float = 3.0, levels: int = 3) -> tuple[float, float]:
    """Return the amplitude (GHz) and DRAG (ns) of an SX gate on an isolated noiseless transmon.

    The values minimize the oracle error at the qubit frequency. They are the
    design calibration from which every task's initial settings are drawn.

    Parameters
    ----------
    anharmonicity : float
        Anharmonicity in GHz.
    duration : float
        Gate duration in ns.
    sigmas : float, default=3.0
        Half-width of the Gaussian window in standard deviations.
    levels : int, default=3
        Transmon levels.
    """
    from scipy.optimize import minimize

    from quchip import ChargeDrive, Chip, DuffingTransmon, GaussianDRAG

    chip = Chip([DuffingTransmon(freq=5.0, anharmonicity=anharmonicity, levels=levels, label="q")], frame="rotating")
    chip.wire(ChargeDrive(chip["q"], label="xy"))
    processor = Processor(chip, duration=duration, sigmas=sigmas, substeps=1)
    frequency = processor.frequencies()["q"]
    amplitude = float(chip.rotation_amplitude("q", "xy", GaussianDRAG(duration=duration, sigmas=sigmas,
                                                                       amplitude=1.0), math.pi / 2))
    drag = -1.0 / (4.0 * math.pi * anharmonicity)

    def error(x: np.ndarray) -> float:
        knobs = GateKnobs(amplitude * (1 + x[0]), drag + x[1], frequency)
        return math.log10(processor.oracle("q", knobs, total=False)["error"] + 1e-14)

    result = minimize(error, np.zeros(2), method="Nelder-Mead",
                      options={"xatol": 1e-7, "fatol": 1e-4, "initial_simplex": [[0, 0], [0.01, 0], [0, 0.1]]})
    return float(amplitude * (1 + result.x[0])), float(drag + result.x[1])


class _Layout:
    """Column layout of the observation and action rows."""

    def __init__(self, task: Task, slots: int) -> None:
        plan = task.plan
        names: list[tuple[str, int]] = [("amplitude", len(plan.amplitude)), ("drag", len(plan.drag)),
                                        ("ramsey", 2 * (len(plan.ramsey) + 1) if plan.ramsey else 0),
                                        ("leakage", len(plan.leakage))]
        if task.cancel and plan.victims:
            names += [(f"victim{j}", 2 * len(plan.victim_gates) + 1) for j in range(slots)]
        self.signals: dict[str, slice] = {}
        start = 0
        for name, count in names:
            if count:
                self.signals[name] = slice(start, start + count)
                start += count
        knobs = ["amplitude", "drag", "frequency"]
        if task.cancel:
            for j in range(slots):
                knobs += [f"cancel{j}.re", f"cancel{j}.im"]
        self.knobs = knobs
        self.knob_slice = slice(start, start + len(knobs))
        self.time = start + len(knobs)
        self.width = self.time + 1


class CalibrationEnv(gymnasium.Env):
    """Calibrate single-qubit DRAG gates of a simulated transmon chip.

    Each episode draws a chip from the task's priors: frequencies with
    fabrication disorder, couplings, line gains and crosstalk, decoherence,
    readout errors and, in drift tasks, drift. The agent adjusts the gate
    settings of the calibrated qubits. After every action the environment runs
    a fixed set of calibration experiments with finite shots and returns their
    recorded signals.

    Parameters
    ----------
    task : str or Task, default="SX-Isolated"
        Name of a task in :data:`TASKS`, or task settings.
    reward : {"measured", "oracle"}, default="measured"
        Potential behind the reward. ``"measured"`` uses the error estimated
        from the recorded signals, as a laboratory could; ``"oracle"`` uses
        the true gate error, which a laboratory cannot know. Both report the
        true error in ``info["error"]``.
    render_mode : {"ansi"} or None, default=None
        Render mode.
    split : {"train", "test"}, default="train"
        Stream of chips that resets draw from. The two streams are disjoint
        for the same seed. A reset's ``"split"`` option changes it for that
        reset and the ones after it, so environments that reset themselves,
        such as Gymnasium vector environments, stay on the chosen stream.
    **overrides
        Fields of :class:`Task` to replace.

    Notes
    -----
    Observations are a ``(qubits, features)`` float32 array with one row per
    calibrated qubit; actions are a ``(qubits, knobs)`` array in ``[-1, 1]``.
    :attr:`observation_layout` and :attr:`action_layout` name the columns.
    An action ``a`` changes a knob by ``scale * sign(a) * |a|**3``, which keeps
    fine resolution near zero.

    The potential of a qubit is ``-log10(max(e, floor))``. Episodic tasks
    reward its change, so the undiscounted return is the final potential
    minus the initial one; drift tasks reward its level relative to the floor.
    Multi-qubit tasks average over qubits and report each qubit's reward in
    ``info["reward_per_qubit"]``. The oracle error ``e`` is the coherent gate
    error on the code space (target in 0 or 1, coupling neighbours with at most
    one excitation), minimized over a frame conjugation of the target and free
    constant Z phases of the neighbours, plus the error of a 1 us idle in the
    calibrated frame. ``info["total"]`` is the open-system error of the gate
    over its duration, without the frame term, and ``info["coherence_floor"]``
    the error of an idle of that duration, which no setting removes.
    """

    metadata: dict[str, Any] = {"render_modes": ["ansi"]}

    def __init__(self, task: str | Task = "SX-Isolated", *, reward: str = "measured", render_mode: str | None = None,
                 split: str = "train", **overrides: Any) -> None:
        spaces = gymnasium.spaces
        if isinstance(task, str):
            if task not in TASKS:
                raise KeyError(f"Unknown task {task!r}; choose one of {sorted(TASKS)}.")
            self.task_name = task
            task = TASKS[task]
        else:
            self.task_name = "custom"
        self.task = replace(task, **overrides) if overrides else task
        if reward not in ("oracle", "measured"):
            raise ValueError("reward must be 'oracle' or 'measured'.")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render mode {render_mode!r}.")
        if split not in _SPLITS:
            raise ValueError(f"split must be one of {sorted(_SPLITS)}.")
        self.split = split
        self.reward_mode = reward
        self.render_mode = render_mode
        task = self.task
        edges = lattice_edges(task.topology, task.size)
        self.slots = max([sum(1 for e in edges if i in e) for i in task.calibrated] + [0]) if task.cancel else 0
        self._layout = _Layout(task, self.slots)
        rows = len(task.calibrated)
        self._observation_shape = (rows, self._layout.width)
        self._action_shape = (rows, len(self._layout.knobs))
        self.observation_space = spaces.Box(-1.0, 1.0, shape=self._observation_shape, dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=self._action_shape, dtype=np.float32)
        self.observation_layout = dict(self._layout.signals, knobs=self._layout.knob_slice,
                                       time=slice(self._layout.time, self._layout.time + 1))
        self.action_layout = {name: index for index, name in enumerate(self._layout.knobs)}
        self.qubits = tuple(f"q{i}" for i in task.calibrated)
        self._root: np.random.SeedSequence | None = None
        self.processor: Processor | None = None
        self.nominal: Nominal | None = None
        self.last_step_seconds = 0.0

    # ------------------------------------------------------------------ gymnasium API
    def reset(self, *, seed: int | None = None, options: Mapping[str, Any] | None = None) -> tuple[np.ndarray, dict]:
        """Start an episode.

        Parameters
        ----------
        seed : int or None, default=None
            Seed of every random stream. A seed always draws a new chip.
        options : mapping or None, default=None
            ``"keep_device"`` (bool) keeps the chip, the drift state and the
            current settings; ``"device_seed"`` (int) draws the chip from this
            seed; ``"split"`` (``"train"`` or ``"test"``) sets :attr:`split`,
            the chip stream of this and later resets.
        """
        options = dict(options or {})
        started = time.perf_counter()
        if seed is not None or self._root is None:
            entropy = seed if seed is not None else int(self.np_random.integers(2 ** 63))
            self._root = np.random.SeedSequence(entropy)
            self.np_random = np.random.default_rng(self._root)
            if seed is not None:
                # Assigning np_random marks the seed as unknown; record the seed it came from.
                self._np_random_seed = int(seed)
            device, mis, drift, shots = self._root.spawn(4)
            self._device_streams = {split: np.random.default_rng(np.random.SeedSequence(device.entropy,
                                                                                      spawn_key=(split, 0)))
                                    for split in _SPLITS.values()}
            self._miscalibration_rng = np.random.default_rng(mis)
            self._drift_rng = np.random.default_rng(drift)
            self._shot_rng = np.random.default_rng(shots)
            keep = False
        else:
            keep = bool(options.get("keep_device")) and self.processor is not None
        if "split" in options:
            if options["split"] not in _SPLITS:
                raise ValueError(f"split must be one of {sorted(_SPLITS)}.")
            self.split = str(options["split"])
        if not keep:
            split = _SPLITS[self.split]
            if "device_seed" in options:
                rng = np.random.default_rng(np.random.SeedSequence(int(options["device_seed"]),
                                                                   spawn_key=(split, 1)))
            else:
                rng = self._device_streams[split]
            self._new_device(rng)
        self.steps = 0
        self.total_shots = 0
        self._potential = None
        observation, info = self._measure(np.zeros(self._action_shape, dtype=bool))
        self._potential = info["potential"]
        info["reward_per_qubit"] = np.zeros(len(self.qubits))
        self.last_step_seconds = time.perf_counter() - started
        return observation, info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Apply setting changes, run the experiments and return the result.

        Parameters
        ----------
        action : array_like
            ``(qubits, knobs)`` array in ``[-1, 1]``.
        """
        if self.processor is None:
            raise RuntimeError("Call reset() before step().")
        started = time.perf_counter()
        action = np.clip(np.asarray(action, dtype=float).reshape(self._action_shape), -1.0, 1.0)
        at_bound = self._apply(action)
        self.processor.advance(self.task.step_time, self._drift_rng)
        self.steps += 1
        previous = self._potential_per_qubit
        observation, info = self._measure(at_bound)
        floor_potential = -math.log10(self._floor)
        if self.task.level_reward:
            per_qubit = self._potential_per_qubit - floor_potential
        else:
            per_qubit = self._potential_per_qubit - previous
        reward = float(np.mean(per_qubit))
        info["reward_per_qubit"] = per_qubit
        truncated = self.steps >= self.task.max_steps
        self.last_step_seconds = time.perf_counter() - started
        return observation, reward, False, truncated, info

    def render(self) -> str | None:
        """Return a text table of the settings and errors (``render_mode="ansi"``)."""
        if self.render_mode != "ansi" or self.processor is None:
            return None
        lines = [f"step {self.steps}/{self.task.max_steps}  lab time {self.processor.clock:.0f} s"]
        for q, knobs, error in zip(self.qubits, self._knob_values(), self._last_info["error"]):
            values = "  ".join(f"{name}={value:+.5g}" for name, value in zip(self._layout.knobs, knobs))
            lines.append(f"{q}: {values}  error={error:.2e}")
        return "\n".join(lines)

    def close(self) -> None:
        """Release the simulation caches."""
        self.processor = None

    # ------------------------------------------------------------------ device
    @property
    def _floor(self) -> float:
        return self.task.error_floor if self.reward_mode == "oracle" else self.task.measured_floor

    def _new_device(self, rng: np.random.Generator) -> None:
        task = self.task
        last_error: Exception | None = None
        for _ in range(20):
            chip, nominal = random_chip(task.topology, task.size, priors=task.priors,
                                        centres=task.calibrated, rng=rng)
            processor = Processor(chip, readout=nominal.readout, drift=task.drift or Drift(),
                                  substeps=task.substeps, duration=task.duration)
            try:
                for qubit in processor.qubits:
                    patch = processor.patch(processor.patch_devices(qubit))
                    if any("unreliable" in w for w in patch.dressing_warnings):
                        raise ValueError("unreliable dressed labels")
            except (ValueError, RuntimeError) as error:
                last_error = error
                continue
            break
        else:
            raise RuntimeError(f"Could not draw a chip with reliable dressed labels: {last_error}")
        self.processor = processor
        self.nominal = nominal
        processor.reset_drift(self._drift_rng)
        amplitude, drag = reference_gate(nominal.anharmonicity, task.duration, levels=task.priors.levels)
        self._reference = (amplitude, drag)
        sigma_amp, sigma_drag = task.miscalibration
        self._knobs: dict[str, np.ndarray] = {}
        self._centre: dict[str, np.ndarray] = {}
        self._half: dict[str, np.ndarray] = {}
        self._scale: dict[str, np.ndarray] = {}
        self._mask: dict[str, np.ndarray] = {}
        for q in self.qubits:
            width = len(self._layout.knobs)
            centre = np.zeros(width)
            centre[:3] = (amplitude, drag, nominal.frequencies[q])
            half = np.full(width, 0.25)
            half[:3] = (0.3 * amplitude, 1.0, 2e-3)
            scale = np.full(width, 0.02)
            scale[:3] = (0.02 * amplitude, 0.1, 1e-4)
            mask = np.ones(width, dtype=bool)
            neighbours = self._slots(q)
            for j in range(self.slots):
                if neighbours[j] is None:
                    mask[3 + 2 * j: 5 + 2 * j] = False
            value = centre.copy()
            if task.calibrated_start:
                line = processor.lines[q]
                value[0] = amplitude / abs(processor.transfer(line)[line])
                value[2] = processor.frequencies()[q]
            value[0] *= 1.0 + self._miscalibration_rng.normal(0.0, sigma_amp)
            value[1] += self._miscalibration_rng.normal(0.0, sigma_drag)
            self._knobs[q] = np.clip(value, centre - half, centre + half)
            self._centre[q], self._half[q], self._scale[q], self._mask[q] = centre, half, scale, mask
        self.graph = {"qubits": self.qubits, "edges": nominal.edges,
                      "slots": {q: self._slots(q) for q in self.qubits}}

    def _slots(self, qubit: str) -> list[str | None]:
        """Neighbours of a qubit in slot order: previous index first, then next."""
        if not self.task.cancel or self.processor is None:
            return []
        index = int(qubit[1:])
        size = self.task.size
        candidates = [index - 1, index + 1]
        if self.task.topology == "ring" and size > 2:
            candidates = [(index - 1) % size, (index + 1) % size]
        neighbours = set(self.processor.neighbours(qubit))
        names = list(dict.fromkeys(f"q{c}" for c in candidates))
        out: list[str | None] = [name if name in neighbours else None for name in names]
        if len(out) > self.slots:
            # Fewer slots than sides: keep the neighbours that exist, in slot order.
            out = [name for name in out if name is not None]
        return out[: self.slots] + [None] * (self.slots - len(out))

    def gate_knobs(self, qubit: str) -> GateKnobs:
        """Return the current settings of a calibrated qubit's gate.

        Parameters
        ----------
        qubit : str
            Calibrated qubit.
        """
        value = self._knobs[qubit]
        cancel = {}
        for j, neighbour in enumerate(self._slots(qubit)):
            if neighbour is not None:
                cancel[self._device()[0].lines[neighbour]] = complex(value[3 + 2 * j], value[4 + 2 * j])
        return GateKnobs(float(value[0]), float(value[1]), float(value[2]), cancel)

    def settings(self) -> dict[str, dict[str, float]]:
        """Return the current knob values of every calibrated qubit, by knob name.

        Amplitudes are in GHz, DRAG in ns, frequencies in GHz and cancellation
        ratios are relative to the main tone. Unused cancellation slots read 0.
        """
        if self.processor is None:
            raise RuntimeError("Call reset() before settings().")
        return {q: dict(zip(self._layout.knobs, (float(v) for v in self._knobs[q]))) for q in self.qubits}

    def knob_limits(self, qubit: str) -> dict[str, tuple[float, float, float]]:
        """Return ``(low, high, step)`` of each knob of a calibrated qubit.

        ``step`` is the change of a knob under an action of ``+1``.

        Parameters
        ----------
        qubit : str
            Calibrated qubit.
        """
        if self.processor is None:
            raise RuntimeError("Call reset() before knob_limits().")
        centre, half, scale = self._centre[qubit], self._half[qubit], self._scale[qubit]
        return {name: (float(c - h), float(c + h), float(d) if m else 0.0)
                for name, c, h, d, m in zip(self._layout.knobs, centre, half, scale, self._mask[qubit])}

    def action(self, changes: Mapping[str, Mapping[str, float]]) -> np.ndarray:
        """Return the action that changes knobs by the given amounts, as far as one step allows.

        The inverse of the cubic action map; changes beyond one step's reach
        saturate at ``+-1``.

        Parameters
        ----------
        changes : mapping
            Qubit label to a mapping of knob name to change, in knob units.
        """
        if self.processor is None:
            raise RuntimeError("Call reset() before action().")
        action = np.zeros(self._action_shape, dtype=np.float32)
        for qubit, knobs in changes.items():
            row = self.qubits.index(qubit)
            for name, change in knobs.items():
                column = self.action_layout[name]
                scale = self._scale[qubit][column]
                if not self._mask[qubit][column] or scale <= 0 or change == 0:
                    continue
                action[row, column] = math.copysign(min(abs(change) / scale, 1.0) ** (1.0 / 3.0), change)
        return action

    def _prep_knobs(self, qubit: str) -> GateKnobs:
        """Settings of the victim experiment's preparation pulse, calibrated by the environment.

        The design gate with the amplitude corrected for the true line gain,
        at the true qubit frequency and without cancellation tones.
        """
        amplitude, drag = self._reference
        processor = self._device()[0]
        line = processor.lines[qubit]
        return GateKnobs(amplitude / abs(processor.transfer(line)[line]), drag, processor.frequencies()[qubit])

    def _device(self) -> tuple[Processor, Nominal]:
        """Return the processor and nominal chip of the episode."""
        if self.processor is None or self.nominal is None:
            raise RuntimeError("Call reset() first.")
        return self.processor, self.nominal

    def _knob_values(self) -> list[np.ndarray]:
        return [self._knobs[q].copy() for q in self.qubits]

    def _apply(self, action: np.ndarray) -> np.ndarray:
        at_bound = np.zeros(action.shape, dtype=bool)
        for row, q in enumerate(self.qubits):
            change = self._scale[q] * np.sign(action[row]) * np.abs(action[row]) ** 3
            change = np.where(self._mask[q], change, 0.0)
            low, high = self._centre[q] - self._half[q], self._centre[q] + self._half[q]
            value = self._knobs[q] + change
            at_bound[row] = ((value <= low) | (value >= high)) & self._mask[q]
            self._knobs[q] = np.clip(value, low, high)
        return at_bound

    # ------------------------------------------------------------------ measurement
    def _measure(self, at_bound: np.ndarray) -> tuple[np.ndarray, dict]:
        task, layout = self.task, self._layout
        processor, nominal = self._device()
        rows = np.zeros(self._observation_shape, dtype=np.float32)
        keys = ("error", "coherent", "frame", "leakage", "total", "coherence_floor", "detuning", "dropped_leak",
                "estimated_error")
        values = {key: np.zeros(len(self.qubits)) for key in keys}
        shots = 0
        for row, q in enumerate(self.qubits):
            knobs = self.gate_knobs(q)
            neighbours = [n for n in self._slots(q) if n is not None] if task.cancel else []
            signals = run_experiments(processor, q, knobs, task.plan, self._shot_rng, victims=neighbours,
                                      victim_knobs={n: self._prep_knobs(n) for n in neighbours})
            shots += task.plan.shots * task.plan.circuit_count(len(neighbours))
            for name, cols in layout.signals.items():
                if name.startswith("victim"):
                    neighbour = self._slots(q)[int(name[6:])]
                    if neighbour is not None:
                        rows[row, cols] = signals[f"victim:{neighbour}"]
                else:
                    rows[row, cols] = signals[name]
            rows[row, layout.knob_slice] = np.where(
                self._mask[q], (self._knobs[q] - self._centre[q]) / self._half[q], 0.0)
            rows[row, layout.time] = self.steps / task.max_steps
            oracle = processor.oracle(q, knobs, reference_time=task.reference_time)
            for key in keys[:-1]:
                values[key][row] = oracle[key]
            est = estimate(signals, task.plan, contrast=nominal.contrast(q), decay=nominal.decay(q, task.duration),
                           victim_contrast={n: nominal.contrast(n) for n in neighbours},
                           victim_decay={n: nominal.decay(n, task.duration) for n in neighbours})
            spectators = len([edge for edge in nominal.edges if q in edge])
            values["estimated_error"][row] = estimated_error(est, reference_time=task.reference_time,
                                                             spectators=spectators)
        self.total_shots += shots
        source = values["error"] if self.reward_mode == "oracle" else values["estimated_error"]
        self._potential_per_qubit = -np.log10(np.maximum(source, self._floor))
        info: dict[str, Any] = dict(values)
        info["potential"] = float(np.mean(self._potential_per_qubit))
        info["success"] = bool(np.all(values["error"] < task.success_error))
        info["shots"] = shots
        info["total_shots"] = self.total_shots
        info["lab_time"] = float(processor.clock)
        info["at_bound"] = at_bound
        self._last_info = info
        return np.clip(rows, -1.0, 1.0), info
