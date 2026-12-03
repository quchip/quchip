"""End-to-end tests of the quchip.rl Gymnasium environments."""

from __future__ import annotations

import math

import numpy as np
import pytest

gymnasium = pytest.importorskip("gymnasium", minversion="1.0")

import quchip.rl  # noqa: E402,F401  (registers the tasks)
from quchip.rl import TASKS, CalibrationEnv, ConventionalCalibration, ZeroPolicy, evaluate  # noqa: E402


@pytest.fixture(scope="module")
def isolated():
    env = CalibrationEnv("SX-Isolated")
    env.reset(seed=11)
    return env


def test_every_task_is_registered_with_both_rewards():
    for name, task in TASKS.items():
        for suffix, reward in (("", "measured"), ("-Oracle", "oracle")):
            spec = gymnasium.spec(f"quchip/{name}{suffix}-v0")
            assert spec.kwargs == {"task": name, "reward": reward}
            assert spec.max_episode_steps == task.max_steps
    quchip.rl._register()  # registering again keeps the entries
    assert gymnasium.spec("quchip/SX-Isolated-v0").kwargs["reward"] == "measured"


def test_env_passes_gymnasium_checker():
    from gymnasium.utils.env_checker import check_env

    env = gymnasium.make("quchip/SX-Isolated-v0").unwrapped
    check_env(env, skip_render_check=True)


def test_spaces_and_layout_are_fixed_by_the_task():
    env = CalibrationEnv("CrosstalkCancel")
    assert env.observation_space.shape == (1, 42) and env.action_space.shape == (1, 7)
    assert list(env.action_layout) == ["amplitude", "drag", "frequency", "cancel0.re", "cancel0.im",
                                       "cancel1.re", "cancel1.im"]
    assert env.observation_layout["victim1"] == slice(28, 34)  # two quadratures for each of three trains
    chip8 = CalibrationEnv("ChipCalibration-8q")
    assert chip8.observation_space.shape == (8, 42) and chip8.action_space.shape == (8, 7)


def test_reset_is_deterministic_and_splits_draw_different_chips():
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
    second.reset(seed=5, options={"device_seed": 9})
    assert first.processor.frequencies() == second.processor.frequencies()


def test_keep_device_reuses_the_chip_and_settings(isolated):
    env = isolated
    env.reset(seed=11)
    env.step(np.full(env.action_space.shape, 0.5, dtype=np.float32))
    settings = env.settings()
    frequencies = env.processor.frequencies()
    env.reset(options={"keep_device": True})
    assert env.settings() == settings and env.processor.frequencies() == frequencies
    assert env.steps == 0


def test_action_helper_inverts_the_cubic_map(isolated):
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


def test_episodes_truncate_at_max_steps():
    env = gymnasium.make("quchip/SX-Isolated-Oracle-v0", max_steps=2)
    env.reset(seed=1)
    assert not env.step(env.action_space.sample())[3]
    assert env.step(env.action_space.sample())[3]


def test_conventional_calibration_reaches_the_success_threshold():
    result = evaluate(ConventionalCalibration(), CalibrationEnv("SX-Isolated", max_steps=6), episodes=1, seed=0)
    assert result["initial_error"][0, 0] > 1e-2
    assert result["final_error"][0, 0] < TASKS["SX-Isolated"].success_error
    still = evaluate(ZeroPolicy(), CalibrationEnv("SX-Isolated", max_steps=2), episodes=1, seed=0)
    assert still["final_error"][0, 0] == pytest.approx(still["initial_error"][0, 0])


def test_crosstalk_task_measures_victims_and_cancels_with_neighbour_lines():
    env = CalibrationEnv("CrosstalkCancel", max_steps=2)
    obs, info = env.reset(seed=2)
    layout = env.observation_layout
    assert np.any(obs[0, layout["victim0"]] != 0) and np.any(obs[0, layout["victim1"]] != 0)
    knobs = env.gate_knobs("q1")
    assert set(knobs.cancel) == {"xy0", "xy2"}
    action = env.action({"q1": {"cancel0.re": 0.02}})
    env.step(action)
    assert env.gate_knobs("q1").cancel["xy0"].real == pytest.approx(knobs.cancel["xy0"].real + 0.02)
    assert info["dropped_leak"][0] >= 0.0


def test_conventional_calibration_sets_the_cancellation_tones():
    env = CalibrationEnv("CrosstalkCancel", max_steps=8)
    result = evaluate(ConventionalCalibration(), env, episodes=1, seed=0)
    assert result["final_error"][0, 0] < TASKS["CrosstalkCancel"].success_error
    settings = env.settings()["q1"]
    assert all(abs(complex(settings[f"cancel{j}.re"], settings[f"cancel{j}.im"])) > 1e-3 for j in range(2))


def test_drift_task_advances_lab_time_and_changes_the_chip():
    env = CalibrationEnv("DriftTracking")
    _, info = env.reset(seed=5)
    assert info["error"][0] < 1e-4  # calibrated start
    frequency = env.processor.frequencies()["q0"]
    _, reward, _, _, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
    assert info["lab_time"] == pytest.approx(600.0)
    assert env.processor.frequencies()["q0"] != frequency
    assert reward == pytest.approx(info["potential"] - (-math.log10(env.task.measured_floor)))


def test_render_lists_settings_and_errors():
    env = CalibrationEnv("SX-Isolated", render_mode="ansi")
    env.reset(seed=1)
    text = env.render()
    assert "q0:" in text and "amplitude=" in text and "error=" in text
