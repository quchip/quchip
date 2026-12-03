# Calibration environments

`quchip.rl` turns simulated transmon chips into
[Gymnasium](https://gymnasium.farama.org) environments for calibrating
single-qubit gates. An agent changes the amplitude, DRAG coefficient and frame
frequency of each qubit's SX gate, and on crowded chips the cancellation tones
that it plays on neighbouring lines. After every change the environment runs a
fixed set of calibration experiments, with readout errors and finite shots,
and returns their recorded signals. The chip, its crosstalk and its drift stay
hidden, as they would in a laboratory.

Install the extra first:

```bash
python -m pip install 'quchip[rl]'
```

## Run an environment

Importing `quchip.rl` registers each task in `quchip.rl.TASKS` twice:
`quchip/<task>-v0` rewards the gate error estimated from the recorded signals,
and `quchip/<task>-Oracle-v0` rewards the true gate error, which a laboratory
cannot know.

```python
import gymnasium as gym
import numpy as np

import quchip.rl

env = gym.make("quchip/SX-Isolated-v0")
observation, info = env.reset(seed=7)
layout = env.unwrapped.observation_layout
print(observation.shape, env.action_space.shape)
print({name: (part.start, part.stop) for name, part in layout.items()})
print(f"true error {info['error'][0]:.2e}, estimated {info['estimated_error'][0]:.2e}")
```

Output:

```text
(1, 26) (1, 3)
{'amplitude': (0, 6), 'drag': (6, 12), 'ramsey': (12, 22), 'knobs': (22, 25), 'time': (25, 26)}
true error 1.71e-02, estimated 1.73e-02
```

An observation has one row per calibrated qubit. Its columns hold the pair
signals of the amplitude, DRAG and Ramsey experiments, the current settings
scaled to their ranges, and the elapsed fraction of the episode. Each pair
signal is the difference of two circuits whose ideal outcomes are symmetric
about 1/2, so preparation and readout errors cancel to first order. An action
is one row of knob changes in `[-1, 1]` per qubit; a value `a` moves a knob by
`scale * sign(a) * |a|**3`, which keeps fine steps near zero.

`info` reports the true errors of every calibrated qubit. `error` is the
coherent error of the gate plus that of its frame over a 1 µs idle, and
`estimated_error` is what the experiments infer. `total` is the open-system
error of the gate over its 40 ns, decoherence included and the frame term
left out, and `coherence_floor` is the error of an idle of the same length,
which no setting removes.

## Change settings in physical units

`action()` converts changes in GHz, ns and dimensionless units into an action,
and `settings()` returns the current settings. `knob_limits()` gives each
knob's range and the change that an action of `+1` makes: 2 % of the design
amplitude, 0.1 ns of DRAG and 100 kHz of frame frequency.

```python
base = env.unwrapped
print({name: f"{step:.2g}" for name, (_, _, step) in base.knob_limits("q0").items()})
before = base.settings()["q0"]
action = base.action({"q0": {"amplitude": 2e-4, "drag": -0.05}})
observation, reward, terminated, truncated, info = env.step(action)
after = base.settings()["q0"]
print({name: f"{after[name] - before[name]:+.2g}" for name in after})
print(f"reward {reward:+.3f}, true error {info['error'][0]:.2e}")
```

Output:

```text
{'amplitude': '0.0003', 'drag': '0.1', 'frequency': '0.0001'}
{'amplitude': '+0.0002', 'drag': '-0.05', 'frequency': '+0'}
reward -0.025, true error 1.82e-02
```

The reward is the change of the potential `-log10(max(e, 1e-5))`, where `e`
is the estimated error; the `-Oracle-v0` variants use the true error and a
floor of `1e-6`. A change that raises the error, as this guess does, earns a
negative reward, and the rewards of an episode add up to the change of the
potential between its first and last steps.

## Calibrate with a conventional model

`ConventionalCalibration` is the textbook procedure: it estimates the rotation
error, phase error, frame detuning and crosstalk from each observation and
takes a Newton step. Its Jacobian comes from the nominal chip, which has the
design anharmonicity, no crosstalk and the qubit frequencies of a coarse
spectroscopy, off by about 200 kHz; it never reads the true chip. `evaluate()`
runs a policy over chips of the test split, which `reset()` draws from a
stream disjoint from the training chips, and summarizes the true errors.

```python
from quchip.rl import CalibrationEnv, ConventionalCalibration, ZeroPolicy, evaluate


def errors(values):
    return " ".join(f"{value:.1e}" for value in values)


for policy in (ZeroPolicy(), ConventionalCalibration()):
    result = evaluate(policy, CalibrationEnv("SX-Isolated", max_steps=8), episodes=3, seed=0)
    print(f"{type(policy).__name__:24}", errors(result["final_error"][:, 0]),
          "| steps to success", result["steps_to_success"])
```

Output:

```text
ZeroPolicy               1.4e-01 9.9e-02 2.0e-01 | steps to success [nan nan nan]
ConventionalCalibration  7.3e-07 6.1e-07 2.6e-06 | steps to success [2. 5. 2.]
```

## Cancel crosstalk on a crowded chip

`CrosstalkCancel` calibrates the middle qubit of three. Its neighbours sit
15 to 40 MHz away, the couplers are parked so that only a weak exchange
remains, and each line leaks into its neighbours' lines at -35 to -20 dB. The
gate then rotates its neighbours, and the agent can play cancellation tones
on their lines. The victim experiment prepares each neighbour on the equator
at four phases, plays the gate 1, 4 and 16 times, and reads the neighbour.
Virtual Z rotations between the gates keep the leaked rotations in step, so
the signals grow with the number of gates. The first value of each victim
signal is a reference pair that measures the scale of the neighbour's
signals.

```python
env = CalibrationEnv("CrosstalkCancel")
observation, info = env.reset(seed=3)
print(env.action_layout)
for slot, neighbour in enumerate(("q0", "q2")):
    signal = observation[0, env.observation_layout[f"victim{slot}"]]
    print(neighbour, np.array2string(signal, precision=3))
print(f"true error {info['error'][0]:.2e}")
```

Output:

```text
{'amplitude': 0, 'drag': 1, 'frequency': 2, 'cancel0.re': 3, 'cancel0.im': 4, 'cancel1.re': 5, 'cancel1.im': 6}
q0 [ 0.977  0.041 -0.08   0.145 -0.107  0.41  -0.436]
q2 [ 0.943 -0.051 -0.045 -0.059 -0.197 -0.275 -0.691]
true error 2.61e-02
```

```python
result = evaluate(ConventionalCalibration(), CalibrationEnv("CrosstalkCancel", max_steps=8), episodes=3,
                  seed=0)
print(errors(result["initial_error"][:, 0]), "->", errors(result["final_error"][:, 0]))
```

Output:

```text
3.4e-01 2.0e-02 1.4e-02 -> 1.6e-05 9.5e-06 1.4e-05
```

On about nine chips in ten, the leaked rotations alone would hold the true
error above the task's success threshold, `Task.success_error = 1e-4`; the
conventional calibration sets the tones from the victim signals.

## Track drift

`DriftTracking` starts from a calibrated gate and advances ten minutes of lab
time per step. The qubit frequency, the line gain and `T1` drift. The reward
of each step is its potential minus the potential of the floor, which is
never positive, so an agent earns by keeping the error low.

```python
for policy in (ZeroPolicy(), ConventionalCalibration()):
    result = evaluate(policy, CalibrationEnv("DriftTracking", max_steps=24), episodes=2, seed=0)
    print(type(policy).__name__, f"mean error {result['mean_error'].mean():.1e}")
```

Output:

```text
ZeroPolicy mean error 9.7e-04
ConventionalCalibration mean error 1.3e-04
```

## Define a task

A `Task` sets the chip's distributions, the experiments, the knobs and the
episode. Fields that a registered task does not set keep the defaults of
`DevicePriors` and `ExperimentPlan`, which follow published transmon
processors.

```python
from quchip.rl import DevicePriors, Drift, ExperimentPlan, OrnsteinUhlenbeck, Task

task = Task(size=4, topology="line", calibrated=(1, 2), cancel=True,
            priors=DevicePriors(frequencies=(5.0, 5.03), coupling=(0.00005, 0.0002), crosstalk=(-35.0, -20.0)),
            plan=ExperimentPlan(victims=True, shots=1024),
            drift=Drift(frequency=OrnsteinUhlenbeck(2e-5, 3600.0)), step_time=300.0)
env = CalibrationEnv(task)
observation, info = env.reset(seed=0)
print(env.qubits, observation.shape, env.action_space.shape)
```

Output:

```text
('q1', 'q2') (2, 40) (2, 7)
```

## How the simulation works

A `Processor` holds the true chip. It simulates each gate on a patch around
its qubit, with the coupling neighbours and the devices that the gate reaches
through its tones or through their mixing with the patch, and corrects the
patch frequencies to those of the whole chip. Gates are solved once per
setting and placed in circuits by phase rotations, and idles are exact
solutions of the master equation. The oracle error compares
the gate with the ideal SX on the target and its neighbours, after removing
the static ZZ phase and the phases that virtual Z rotations track. PHYSICS.md
§18 gives the model and its checks: the engine against whole-circuit quchip
solves on two-device chips, and the patch gates against quchip solves of
whole lines of four and five devices and against a larger excitation cutoff.
