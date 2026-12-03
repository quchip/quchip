"""End-to-end tests of the quchip.rl Gymnasium environments."""

from __future__ import annotations

import math

import numpy as np
import pytest

gymnasium = pytest.importorskip("gymnasium", minversion="1.0")

import quchip.rl  # noqa: E402,F401  (registers the tasks)
from quchip.rl import (  # noqa: E402
    TASKS,
    CalibrationEnv,
    ConventionalCalibration,
    DevicePriors,
    ExperimentPlan,
    GateKnobs,
    Task,
    ZeroPolicy,
    estimate,
    estimated_error,
    evaluate,
    run_experiments,
)


@pytest.fixture(scope="module")
def isolated():
    env = CalibrationEnv("SX-Isolated")
    env.reset(seed=11)
    return env


def test_every_task_is_registered_with_both_rewards():
    """Every task is registered with the measured and the oracle reward, without a TimeLimit wrapper."""
    for name, task in TASKS.items():
        for suffix, reward in (("", "measured"), ("-Oracle", "oracle")):
            spec = gymnasium.spec(f"quchip/{name}{suffix}-v0")
            assert spec.kwargs == {"task": name, "reward": reward}
            assert spec.max_episode_steps is None  # the environment truncates at its own task's max_steps
    quchip.rl._register()  # registering again keeps the entries
    assert gymnasium.spec("quchip/SX-Isolated-v0").kwargs["reward"] == "measured"


def test_env_passes_gymnasium_checker():
    """The environment passes Gymnasium's environment checker."""
    from gymnasium.utils.env_checker import check_env

    env = gymnasium.make("quchip/SX-Isolated-v0").unwrapped
    check_env(env, skip_render_check=True)


def test_spaces_and_layout_are_fixed_by_the_task():
    """Observation and action shapes and layouts follow from the task alone."""
    env = CalibrationEnv("CrosstalkCancel")
    assert env.observation_space.shape == (1, 44) and env.action_space.shape == (1, 7)
    assert list(env.action_layout) == ["amplitude", "drag", "frequency", "cancel0.re", "cancel0.im",
                                       "cancel1.re", "cancel1.im"]
    assert env.observation_layout["victim1"] == slice(29, 36)  # a reference, then two quadratures per train
    chip8 = CalibrationEnv("ChipCalibration-8q")
    assert chip8.observation_space.shape == (8, 44) and chip8.action_space.shape == (8, 7)


def test_reset_is_deterministic_and_splits_draw_different_chips():
    """The same seed gives the same episode, and the test split draws other chips."""
    first = CalibrationEnv("SX-Isolated")
    second = CalibrationEnv("SX-Isolated")
    obs_a, info_a = first.reset(seed=3)
    obs_b, info_b = second.reset(seed=3)
    np.testing.assert_array_equal(obs_a, obs_b)
    assert info_a["error"][0] == info_b["error"][0]
    action = np.full(first.action_space.shape, 0.4, dtype=np.float32)
    step_a = first.step(action)
    step_b = second.step(action)
    np.testing.assert_array_equal(step_a[0], step_b[0])
    assert step_a[1] == step_b[1]
    _, test_info = second.reset(seed=3, options={"split": "test"})
    assert test_info["error"][0] != info_a["error"][0]
    first.reset(seed=4, options={"device_seed": 9})
    second.reset(seed=5, options={"device_seed": 9, "split": "train"})
    assert first.processor.frequencies() == second.processor.frequencies()


def test_split_holds_for_later_resets_and_follows_the_constructor():
    """Resets without options, as vector environments make them, stay on the chosen stream."""
    built = CalibrationEnv("SX-Isolated", split="test")
    switched = CalibrationEnv("SX-Isolated")
    training = CalibrationEnv("SX-Isolated")
    built.reset(seed=3)
    switched.reset(seed=3, options={"split": "test"})
    training.reset(seed=3)
    assert built.processor.frequencies() == switched.processor.frequencies()
    assert switched.np_random_seed == 3
    for env in (built, switched, training):
        env.reset()
    assert switched.split == "test" and built.processor.frequencies() == switched.processor.frequencies()
    assert training.processor.frequencies() != switched.processor.frequencies()
    with pytest.raises(ValueError, match="split"):
        CalibrationEnv("SX-Isolated", split="eval")


def test_keep_device_reuses_the_chip_and_settings(isolated):
    """A reset that keeps the device keeps its chip and settings and restarts the step count."""
    env = isolated
    env.reset(seed=11)
    env.step(np.full(env.action_space.shape, 0.5, dtype=np.float32))
    settings = env.settings()
    frequencies = env.processor.frequencies()
    env.reset(options={"keep_device": True})
    assert env.settings() == settings and env.processor.frequencies() == frequencies
    assert env.steps == 0


def test_keep_device_keeps_the_drift_state_and_lab_clock():
    """Under drift, a reset that keeps the device keeps its drift offsets and lab time."""
    env = CalibrationEnv("DriftTracking")
    env.reset(seed=5)
    env.step(np.zeros(env.action_space.shape, dtype=np.float32))
    offsets = env.processor.offsets
    _, info = env.reset(options={"keep_device": True})
    assert info["lab_time"] == pytest.approx(600.0)
    for name, value in env.processor.offsets.items():
        np.testing.assert_array_equal(value, offsets[name])


def test_action_helper_inverts_the_cubic_map(isolated):
    """action() gives the knob changes it is asked for, clipped to one step."""
    env = isolated
    env.reset(seed=11)
    limits = env.knob_limits("q0")
    before = env.settings()["q0"]
    wanted = {"amplitude": 0.3 * limits["amplitude"][2], "drag": -0.05, "frequency": 2.0 * limits["frequency"][2]}
    action = env.action({"q0": wanted})
    assert action[0, 0] == pytest.approx(0.3 ** (1 / 3)) and action[0, 2] == 1.0
    env.step(action)
    after = env.settings()["q0"]
    assert after["amplitude"] - before["amplitude"] == pytest.approx(wanted["amplitude"], rel=1e-5)
    assert after["drag"] - before["drag"] == pytest.approx(-0.05, rel=1e-5)
    assert after["frequency"] - before["frequency"] == pytest.approx(limits["frequency"][2], rel=1e-9)


def test_step_reward_telescopes_to_the_potential_change(isolated):
    """Episode rewards add up to the change of the potential."""
    env = isolated
    _, info = env.reset(seed=11)
    start = info["potential"]
    total = 0.0
    rng = np.random.default_rng(0)
    for _ in range(3):
        _, reward, terminated, truncated, info = env.step(rng.uniform(-1, 1, env.action_space.shape))
        total += reward
        assert not terminated and not truncated
    assert total == pytest.approx(info["potential"] - start, abs=1e-12)
    assert set(info) >= {"error", "estimated_error", "coherent", "frame", "total", "coherence_floor", "shots",
                         "lab_time", "at_bound", "reward_per_qubit", "success"}
    assert info["shots"] == env.task.plan.shots * env.task.plan.circuit_count()


@pytest.mark.parametrize("max_steps", [2, 22])
def test_episodes_truncate_at_max_steps(max_steps):
    """An override above the task's 20 steps is not cut short."""
    env = gymnasium.make("quchip/SX-Isolated-Oracle-v0", max_steps=max_steps)
    env.reset(seed=1)
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    for _ in range(max_steps - 1):
        assert not env.step(action)[3]
    observation, _, _, truncated, _ = env.step(action)
    assert truncated and observation[0, env.unwrapped.observation_layout["time"]][0] == 1.0


def test_conventional_calibration_reaches_the_success_threshold():
    """The conventional calibration brings an isolated qubit below the success error."""
    result = evaluate(ConventionalCalibration(), CalibrationEnv("SX-Isolated", max_steps=6), episodes=1, seed=0)
    assert result["initial_error"][0, 0] > 1e-2
    assert result["final_error"][0, 0] < TASKS["SX-Isolated"].success_error
    still = evaluate(ZeroPolicy(), CalibrationEnv("SX-Isolated", max_steps=2), episodes=1, seed=0)
    assert still["final_error"][0, 0] == pytest.approx(still["initial_error"][0, 0])


def test_crosstalk_task_measures_victims_and_cancels_with_neighbour_lines():
    """Victim trains grow with the number of gates, and the cancellation knobs drive the neighbour lines."""
    env = CalibrationEnv("CrosstalkCancel", max_steps=2)
    obs, info = env.reset(seed=2)
    layout = env.observation_layout
    for slot in range(2):
        signal = obs[0, layout[f"victim{slot}"]]
        trains = np.hypot(signal[1::2], signal[2::2])
        assert signal[0] > 0.5  # the reference pair: two preparations make a pi pulse
        assert trains[-1] > trains[0] + 0.1  # 16 gates leak more than one
    knobs = env.gate_knobs("q1")
    assert set(knobs.cancel) == {"xy0", "xy2"}
    action = env.action({"q1": {"cancel0.re": 0.02}})
    _, _, _, _, info = env.step(action)
    assert env.gate_knobs("q1").cancel["xy0"].real == pytest.approx(knobs.cancel["xy0"].real + 0.02)
    assert info["dropped_leak"][0] == 0.0  # the patch holds the whole line of three


@pytest.mark.parametrize(("size", "calibrated"), [(2, 0), (3, 0), (3, 2)])
def test_end_qubits_keep_their_cancellation_slot(size, calibrated):
    """A qubit with one neighbour gets one slot for it, whichever side the neighbour is on."""
    task = Task(size=size, calibrated=(calibrated,), cancel=True,
                priors=DevicePriors(coupling=(5e-5, 2e-4), crosstalk=(-35.0, -20.0)),
                plan=ExperimentPlan(drag=(), ramsey=(), victims=True, shots=64))
    env = CalibrationEnv(task)
    observation, _ = env.reset(seed=0)
    qubit = env.qubits[0]
    assert env.slots == 1 and env.graph["slots"][qubit] == ["q1"]
    assert set(env.gate_knobs(qubit).cancel) == {"xy1"} and env.knob_limits(qubit)["cancel0.re"][2] > 0
    assert np.any(observation[0, env.observation_layout["victim0"]] != 0)


def test_estimated_error_matches_the_true_error_near_the_optimum():
    """With exact probabilities, the estimated error is within 25 % of the true error from 1e-5 to 1e-3."""
    env = CalibrationEnv("SX-Isolated", plan=ExperimentPlan(shots=0), calibrated_start=True,
                         miscalibration=(0.0, 0.0))
    for change in ({"amplitude": -0.01}, {"drag": -0.3}, {"frequency": 5e-6},
                   {"amplitude": 0.004, "drag": 0.15, "frequency": -3e-6}):
        env.reset(seed=4)
        if "amplitude" in change:
            change = dict(change, amplitude=change["amplitude"] * env.settings()["q0"]["amplitude"])
        _, _, _, _, info = env.step(env.action({"q0": change}))
        assert 1e-5 < info["error"][0] < 1e-2
        assert 0.8 < info["estimated_error"][0] / info["error"][0] < 1.25


@pytest.mark.parametrize(("reward", "source", "floor"), [("measured", "estimated_error", "measured_floor"),
                                                         ("oracle", "error", "error_floor")])
def test_potential_follows_the_reward_mode(reward, source, floor):
    """The potential is the mean of -log10 of the estimated or the true error, floored, as the mode says."""
    env = CalibrationEnv("SX-Isolated", reward=reward)

    def potential(info):
        return float(np.mean(-np.log10(np.maximum(info[source], getattr(env.task, floor)))))

    _, start = env.reset(seed=11)
    assert start["potential"] == pytest.approx(potential(start), abs=1e-12)
    _, reward_value, _, _, info = env.step(np.full(env.action_space.shape, 0.3, dtype=np.float32))
    assert info["potential"] == pytest.approx(potential(info), abs=1e-12)
    assert reward_value == pytest.approx(info["potential"] - start["potential"], abs=1e-12)
    assert info["estimated_error"][0] != info["error"][0]


def test_measured_error_grows_up_to_the_amplitude_limit():
    """Over-rotations up to the knob limit are estimated on their own branch, not as small aliases."""
    env = CalibrationEnv("SX-Isolated")
    env.reset(seed=5)
    processor, nominal = env.processor, env.nominal
    plan = ExperimentPlan(shots=0)
    settings = env.settings()["q0"]
    low, high, _ = env.knob_limits("q0")["amplitude"]
    true, measured = [], []
    for fraction in (0.5, 0.7, 0.9, 1.0):
        knobs = GateKnobs(settings["amplitude"] + fraction * (high - settings["amplitude"]), settings["drag"],
                          processor.frequencies()["q0"])
        signals = run_experiments(processor, "q0", knobs, plan, np.random.default_rng(0))
        est = estimate(signals, plan, contrast=nominal.contrast("q0"), decay=nominal.decay("q0", env.task.duration))
        true.append(processor.oracle("q0", knobs, total=False)["error"])
        measured.append(estimated_error(est, spectators=0))
    assert np.all(np.diff(true) > 0) and np.all(np.diff(measured) > 0)
    assert measured == pytest.approx(true, rel=0.3)


def test_conventional_calibration_sets_the_cancellation_tones():
    """The conventional calibration reaches success on CrosstalkCancel with both tones on."""
    env = CalibrationEnv("CrosstalkCancel", max_steps=8)
    result = evaluate(ConventionalCalibration(), env, episodes=1, seed=0)
    assert result["final_error"][0, 0] < TASKS["CrosstalkCancel"].success_error
    settings = env.settings()["q1"]
    assert all(abs(complex(settings[f"cancel{j}.re"], settings[f"cancel{j}.im"])) > 1e-3 for j in range(2))


def test_drift_task_advances_lab_time_and_changes_the_chip():
    """Each drift step advances ten minutes, moves the chip and rewards the potential above its floor."""
    env = CalibrationEnv("DriftTracking")
    _, info = env.reset(seed=5)
    assert info["error"][0] < 1e-4  # calibrated start
    frequency = env.processor.frequencies()["q0"]
    _, reward, _, _, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
    assert info["lab_time"] == pytest.approx(600.0)
    assert env.processor.frequencies()["q0"] != frequency
    assert reward == pytest.approx(info["potential"] - (-math.log10(env.task.measured_floor)))


def test_render_lists_settings_and_errors():
    """The text rendering lists each qubit's settings and errors."""
    env = CalibrationEnv("SX-Isolated", render_mode="ansi")
    env.reset(seed=1)
    text = env.render()
    assert "q0:" in text and "amplitude=" in text and "error=" in text
