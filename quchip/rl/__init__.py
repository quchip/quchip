"""Reinforcement-learning environments for gate calibration on simulated chips.

The subpackage simulates a multi-qubit transmon processor gate by gate on
local patches of its chip, with line crosstalk, couplings, leakage,
decoherence, drift, readout errors and finite shots, and exposes calibration
tasks as `Gymnasium <https://gymnasium.farama.org>`_ environments. Install
the extra with ``pip install quchip[rl]``.

Importing the subpackage registers the tasks of :data:`TASKS` with Gymnasium
as ``quchip/<task>-v0``, rewarded by the error estimated from the recorded
signals, and ``quchip/<task>-Oracle-v0``, rewarded by the true gate error,
which a laboratory cannot know. ``gymnasium.make("quchip.rl:quchip/SX-Isolated-v0")``
works without a separate import.
"""

from __future__ import annotations

from typing import Any

from quchip.rl.baselines import ConventionalCalibration, RandomPolicy, ZeroPolicy, evaluate
from quchip.rl.chips import DevicePriors, Nominal, random_chip
from quchip.rl.drift import Drift, OrnsteinUhlenbeck, PinkNoise, RandomTelegraph
from quchip.rl.estimators import Estimate, estimate, estimated_error
from quchip.rl.experiments import ExperimentPlan, run_experiments
from quchip.rl.processor import GateKnobs, Processor
from quchip.rl.readout import ReadoutModel, assignment_matrix

__all__ = [
    "CalibrationEnv",
    "ConventionalCalibration",
    "DevicePriors",
    "Drift",
    "Estimate",
    "ExperimentPlan",
    "GateKnobs",
    "Nominal",
    "OrnsteinUhlenbeck",
    "PinkNoise",
    "Processor",
    "RandomPolicy",
    "RandomTelegraph",
    "ReadoutModel",
    "TASKS",
    "Task",
    "ZeroPolicy",
    "assignment_matrix",
    "estimate",
    "estimated_error",
    "evaluate",
    "random_chip",
    "run_experiments",
]

_ENV_NAMES = {"CalibrationEnv", "TASKS", "Task", "reference_gate"}


def _require_gymnasium() -> Any:
    """Return the gymnasium module, or raise an ImportError that names the extra."""
    try:
        import gymnasium
    except ImportError as error:
        raise ImportError(
            "quchip.rl environments need gymnasium 1.0 or later. Install it with:  pip install quchip[rl]"
        ) from error
    major = int(str(gymnasium.__version__).split(".")[0])
    if major < 1:
        raise ImportError(f"quchip.rl needs gymnasium 1.0 or later; found {gymnasium.__version__}.")
    return gymnasium


try:
    _require_gymnasium()
except ImportError:
    # A star import resolves every name of __all__; keep it working without the extra.
    __all__ = [name for name in __all__ if name not in _ENV_NAMES]


def __getattr__(name: str) -> Any:
    if name in _ENV_NAMES:
        from quchip.rl import env

        return getattr(env, name)
    raise AttributeError(f"module 'quchip.rl' has no attribute {name!r}")


def _register() -> None:
    """Register every task with Gymnasium when it is installed."""
    try:
        gymnasium = _require_gymnasium()
    except ImportError:
        return
    from quchip.rl.env import TASKS

    for name in TASKS:
        for suffix, reward in (("", "measured"), ("-Oracle", "oracle")):
            env_id = f"quchip/{name}{suffix}-v0"
            if env_id not in gymnasium.registry:
                # No TimeLimit: the environment truncates at its own task's max_steps, which follows overrides.
                gymnasium.register(id=env_id, entry_point="quchip.rl.env:CalibrationEnv",
                                   kwargs={"task": name, "reward": reward})


_register()
