"""Reference policies and an evaluation loop for the calibration environments.

A policy is a callable ``policy(observation, info) -> action``. It may also
define ``reset(env, observation, info)``, which :func:`evaluate` calls at the
start of every episode with the unwrapped environment.

=========================  ============================================================
Policy                     What it uses
=========================  ============================================================
:class:`ZeroPolicy`        Nothing: keeps the starting settings.
:class:`RandomPolicy`      Nothing: uniform random actions.
:class:`ConventionalCalibration`  The recorded signals, the readout calibration and the
                           nominal chip, as a laboratory calibration routine would.
:class:`OracleCalibration` The true chip (privileged): moves toward the settings that
                           minimize the oracle error.
=========================  ============================================================
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from quchip.rl.estimators import estimate
from quchip.rl.experiments import run_experiments
from quchip.rl.processor import GateKnobs, Processor

__all__ = [
    "ConventionalCalibration",
    "OracleCalibration",
    "RandomPolicy",
    "ZeroPolicy",
    "evaluate",
    "optimal_settings",
]

_ERROR_NAMES = ("epsilon", "phase", "detuning")
_PROBE = {"amplitude": 1e-3, "drag": 0.02, "frequency": 2e-5, "cancel": 5e-3}


def _signals(env: Any, observation: np.ndarray, row: int) -> dict[str, np.ndarray]:
    """Return the recorded signals of one observation row as :func:`run_experiments` names them."""
    out: dict[str, np.ndarray] = {}
    qubit = env.qubits[row]
    slots = env.graph["slots"].get(qubit, [])
    for name, columns in env.observation_layout.items():
        if name in ("knobs", "time"):
            continue
        values = np.asarray(observation[row, columns], dtype=float)
        if name.startswith("victim"):
            neighbour = slots[int(name[6:])]
            if neighbour is not None:
                out[f"victim:{neighbour}"] = values
        else:
            out[name] = values
    return out


class ZeroPolicy:
    """Keep the starting settings."""

    def reset(self, env: Any, observation: np.ndarray, info: Mapping[str, Any]) -> None:
        """Remember the action shape of the environment.

        Parameters
        ----------
        env : CalibrationEnv
            Unwrapped environment.
        observation : numpy.ndarray
            First observation.
        info : mapping
            First info.
        """
        self._shape = env.action_space.shape

    def __call__(self, observation: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
        """Return a zero action.

        Parameters
        ----------
        observation : numpy.ndarray
            Current observation.
        info : mapping
            Current info.
        """
        return np.zeros(self._shape, dtype=np.float32)


class RandomPolicy:
    """Uniform random actions in ``[-scale, scale]``.

    Parameters
    ----------
    scale : float, default=1.0
        Largest action magnitude.
    seed : int or None, default=None
        Seed of the action stream.
    """

    def __init__(self, scale: float = 1.0, seed: int | None = None) -> None:
        self.scale = float(scale)
        self.rng = np.random.default_rng(seed)

    def reset(self, env: Any, observation: np.ndarray, info: Mapping[str, Any]) -> None:
        """Remember the action shape of the environment.

        Parameters
        ----------
        env : CalibrationEnv
            Unwrapped environment.
        observation : numpy.ndarray
            First observation.
        info : mapping
            First info.
        """
        self._shape = env.action_space.shape

    def __call__(self, observation: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
        """Return a random action.

        Parameters
        ----------
        observation : numpy.ndarray
            Current observation.
        info : mapping
            Current info.
        """
        return self.rng.uniform(-self.scale, self.scale, self._shape).astype(np.float32)


class ConventionalCalibration:
    """Model-based calibration from the recorded signals.

    Every step estimates the rotation error, phase error, frame detuning and
    leaked neighbour rotations from the observation with
    :func:`~quchip.rl.estimators.estimate`, and takes a Newton step toward
    zero. The Jacobian of the estimates with respect to the knobs comes from
    the nominal chip (design anharmonicity and coupling, coarse frequencies,
    no crosstalk, no noise, exact probabilities), linearized at the
    episode's starting settings. Crosstalk, gain errors and frequency errors
    then appear as offsets that the Newton steps remove. The policy never
    reads the true chip.

    Parameters
    ----------
    gain : float, default=1.0
        Fraction of the Newton step taken per environment step.
    relinearize : int or None, default=None
        Recompute the Jacobian at the current settings every this many
        steps; ``None`` keeps the first one.
    """

    def __init__(self, gain: float = 1.0, relinearize: int | None = None) -> None:
        self.gain = float(gain)
        self.relinearize = relinearize

    def reset(self, env: Any, observation: np.ndarray, info: Mapping[str, Any]) -> None:
        """Build the nominal model and its Jacobian at the starting settings.

        Parameters
        ----------
        env : CalibrationEnv
            Unwrapped environment.
        observation : numpy.ndarray
            First observation.
        info : mapping
            First info.
        """
        self.env = env
        task = env.task
        self.model = Processor(env.nominal.chip(), duration=task.duration, sigmas=3.0, substeps=1)
        self.steps = 0
        self.jacobians = {q: self._jacobian(q) for q in env.qubits}

    def _knobs(self, qubit: str, values: Mapping[str, float]) -> GateKnobs:
        env, model = self.env, self.model
        cancel = {}
        for j, neighbour in enumerate(env.graph["slots"].get(qubit, [])):
            if neighbour is not None:
                cancel[model.lines[neighbour]] = complex(values[f"cancel{j}.re"], values[f"cancel{j}.im"])
        return GateKnobs(values["amplitude"], values["drag"], values["frequency"], cancel)

    def _errors(self, qubit: str, signals: Mapping[str, np.ndarray], measured: bool = False) -> np.ndarray:
        """Return the estimated errors, with the measured contrast and decay of the chip if ``measured``."""
        env = self.env
        options: dict[str, Any] = {}
        if measured:
            nominal, duration = env.nominal, env.task.duration
            neighbours = [n for n in env.graph["slots"].get(qubit, []) if n is not None]
            options = {"contrast": nominal.contrast(qubit), "decay": nominal.decay(qubit, duration),
                       "victim_contrast": {n: nominal.contrast(n) for n in neighbours},
                       "victim_decay": {n: nominal.decay(n, duration) for n in neighbours}}
        est = estimate(signals, env.task.plan, **options)
        values = [est.epsilon, est.phase, est.detuning]
        for neighbour in self.env.graph["slots"].get(qubit, []):
            leak = est.victims.get(neighbour, 0j) if neighbour is not None else 0j
            values += [leak.real, leak.imag]
        return np.array(values)

    def _model_errors(self, qubit: str, values: Mapping[str, float]) -> np.ndarray:
        env, model = self.env, self.model
        amplitude, drag = env._reference
        neighbours = [n for n in env.graph["slots"].get(qubit, []) if n is not None]
        frequencies = env.nominal.frequencies
        victim_knobs = {n: GateKnobs(amplitude, drag, frequencies[n]) for n in neighbours}
        signals = run_experiments(model, qubit, self._knobs(qubit, values), env.task.plan, np.random.default_rng(0),
                                  victims=neighbours, victim_knobs=victim_knobs, shots=0)
        return self._errors(qubit, signals)

    def _jacobian(self, qubit: str) -> tuple[np.ndarray, list[str]]:
        settings = self.env.settings()[qubit]
        limits = self.env.knob_limits(qubit)
        names = [name for name in settings if limits[name][2] > 0]
        base = self._model_errors(qubit, settings)
        columns = []
        for name in names:
            step = _PROBE[name.split(".")[0].rstrip("0123456789")]
            if name == "amplitude":
                step *= settings[name]
            shifted = dict(settings, **{name: settings[name] + step})
            columns.append((self._model_errors(qubit, shifted) - base) / step)
        return np.stack(columns, axis=1), names

    def __call__(self, observation: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
        """Return the action of a Newton step on the estimated errors.

        Parameters
        ----------
        observation : numpy.ndarray
            Current observation.
        info : mapping
            Current info.
        """
        env = self.env
        if self.relinearize and self.steps and self.steps % int(self.relinearize) == 0:
            self.jacobians = {q: self._jacobian(q) for q in env.qubits}
        self.steps += 1
        changes: dict[str, dict[str, float]] = {}
        for row, qubit in enumerate(env.qubits):
            errors = self._errors(qubit, _signals(env, observation, row), measured=True)
            jacobian, names = self.jacobians[qubit]
            step = -self.gain * np.linalg.lstsq(jacobian, errors, rcond=1e-10)[0]
            changes[qubit] = dict(zip(names, (float(v) for v in step)))
        return env.action(changes)


def optimal_settings(env: Any, qubit: str, *, maxiter: int = 600, tolerance: float = 1e-3,
                     restarts: int = 3) -> dict[str, float]:
    """Return the settings of a qubit that minimize the oracle error (privileged).

    Nelder-Mead runs from the current settings in coordinates scaled by the
    knob steps, within the knob limits, and restarts from its best point with
    a fresh simplex while a run lowers the error by more than 2 %. Each
    evaluation solves the gate, so this costs a few hundred solves per qubit.

    Parameters
    ----------
    env : CalibrationEnv
        Unwrapped environment after :meth:`~CalibrationEnv.reset`.
    qubit : str
        Calibrated qubit.
    maxiter : int, default=600
        Largest number of Nelder-Mead iterations.
    tolerance : float, default=1e-3
        Convergence tolerance on the scaled knobs.
    restarts : int, default=3
        Largest number of restarts.
    """
    from scipy.optimize import minimize

    settings = env.settings()[qubit]
    limits = env.knob_limits(qubit)
    names = [name for name in settings if limits[name][2] > 0]
    origin = np.array([settings[n] for n in names])
    scale = np.array([limits[n][2] for n in names])
    low = np.array([limits[n][0] for n in names])
    high = np.array([limits[n][1] for n in names])
    slots = env.graph["slots"].get(qubit, [])
    lines = env.processor.lines

    def knobs(x: np.ndarray) -> GateKnobs:
        values = dict(settings, **dict(zip(names, np.clip(origin + scale * x, low, high))))
        cancel = {lines[n]: complex(values[f"cancel{j}.re"], values[f"cancel{j}.im"])
                  for j, n in enumerate(slots) if n is not None}
        return GateKnobs(values["amplitude"], values["drag"], values["frequency"], cancel)

    def objective(x: np.ndarray) -> float:
        error = env.processor.oracle(qubit, knobs(x), total=False, reference_time=env.task.reference_time)["error"]
        return math.log10(error + 1e-12)

    offsets = np.vstack([np.zeros(len(names)), np.eye(len(names))])
    x = np.zeros(len(names))
    value = objective(x)
    for _ in range(int(restarts) + 1):
        result = minimize(objective, x, method="Nelder-Mead",
                          options={"initial_simplex": x + offsets, "xatol": tolerance, "fatol": 1e-4,
                                   "maxiter": maxiter})
        improved = result.fun < value - math.log10(1.02)
        if result.fun < value:
            x, value = result.x, float(result.fun)
        if not improved:
            break
    best = np.clip(origin + scale * x, low, high)
    return dict(settings, **dict(zip(names, (float(v) for v in best))))


class OracleCalibration:
    """Move toward the settings that minimize the oracle error (privileged reference).

    At reset the policy finds each qubit's optimal settings with
    :func:`optimal_settings` and then steps toward them as fast as the action
    limits allow. It shows how close to the error floor a task can get in its
    step budget. The target is fixed at reset, so it does not follow drift.

    Parameters
    ----------
    maxiter : int, default=600
        Nelder-Mead iterations per qubit.
    """

    def __init__(self, maxiter: int = 600) -> None:
        self.maxiter = int(maxiter)

    def reset(self, env: Any, observation: np.ndarray, info: Mapping[str, Any]) -> None:
        """Find the optimal settings of every calibrated qubit.

        Parameters
        ----------
        env : CalibrationEnv
            Unwrapped environment.
        observation : numpy.ndarray
            First observation.
        info : mapping
            First info.
        """
        self.env = env
        self.targets = {q: optimal_settings(env, q, maxiter=self.maxiter) for q in env.qubits}

    def __call__(self, observation: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
        """Return the action toward the optimal settings.

        Parameters
        ----------
        observation : numpy.ndarray
            Current observation.
        info : mapping
            Current info.
        """
        current = self.env.settings()
        return self.env.action({q: {name: target[name] - current[q][name] for name in target}
                                for q, target in self.targets.items()})


def evaluate(policy: Any, env: Any, *, episodes: int = 10, split: str = "test", seed: int = 0) -> dict[str, Any]:
    """Run a policy for several episodes and summarize the oracle errors.

    Parameters
    ----------
    policy : callable
        ``policy(observation, info) -> action``, optionally with
        ``reset(env, observation, info)``.
    env : gymnasium.Env or str
        Environment, or a registered id such as ``"quchip/SX-Isolated-v0"``.
    episodes : int, default=10
        Number of episodes. Episode ``k`` resets with seed ``seed + k``.
    split : {"train", "test"}, default="test"
        Chip stream.
    seed : int, default=0
        First seed.

    Returns
    -------
    dict
        ``initial_error``, ``final_error`` and ``mean_error`` (time average
        over the steps), each ``(episodes, qubits)``; ``return``,
        ``success`` (final oracle error below the task's threshold on every
        qubit), ``steps_to_success`` and ``shots_to_success`` (``nan`` when
        never reached), each ``(episodes,)``; and ``errors``, a list of
        ``(steps + 1, qubits)`` trajectories.
    """
    if isinstance(env, str):
        from quchip.rl import _require_gymnasium

        env = _require_gymnasium().make(env)
    base = env.unwrapped
    initial, final, mean, returns, success, steps_to, shots_to, trajectories = [], [], [], [], [], [], [], []
    for episode in range(int(episodes)):
        observation, info = env.reset(seed=seed + episode, options={"split": split})
        if hasattr(policy, "reset"):
            policy.reset(base, observation, info)
        errors = [np.array(info["error"], dtype=float)]
        total, reached, reached_shots = 0.0, math.nan, math.nan
        if info["success"]:
            reached, reached_shots = 0.0, float(info["total_shots"])
        while True:
            observation, reward, terminated, truncated, info = env.step(policy(observation, info))
            total += float(reward)
            errors.append(np.array(info["error"], dtype=float))
            if info["success"] and math.isnan(reached):
                reached, reached_shots = float(base.steps), float(info["total_shots"])
            if terminated or truncated:
                break
        trajectory = np.stack(errors)
        trajectories.append(trajectory)
        initial.append(trajectory[0])
        final.append(trajectory[-1])
        mean.append(trajectory[1:].mean(axis=0))
        returns.append(total)
        success.append(bool(info["success"]))
        steps_to.append(reached)
        shots_to.append(reached_shots)
    return {"initial_error": np.array(initial), "final_error": np.array(final), "mean_error": np.array(mean),
            "return": np.array(returns), "success": np.array(success), "steps_to_success": np.array(steps_to),
            "shots_to_success": np.array(shots_to), "errors": trajectories}
