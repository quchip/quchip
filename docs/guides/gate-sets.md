# Gate sets and circuits

A gate set turns a chip into calibrated gates. You define native gates as pulse
templates with knobs, calibrate each native against its ideal unitary, and then
compose circuits from the calibrated gates. quchip solves each native once and
reuses its propagator at every place in a circuit where the physics allows it.

Install `dynamics` to simulate circuits and `dynamiqs` to run the gradient
example. The final section also needs qutip-qip on Python 3.12 or later.
See {doc}`installation <../get-started/installation>`.

## Calibrate a standard gate set

`chip.calibrate()` builds the chip's standard gate set, calibrates it, and
keeps it for `chip.run()`. The standard gate set, from `PulseGateSet.standard()`,
has a DRAG SX and X on each qubit and an echoed cross-resonance ZX90 on each
directed pair. Without `qubits`, it takes the computational devices with one
charge line. Without `pairs`, it takes each pair of qubits that a coupling
path joins without passing another qubit of the gate set, with the control
that gives the shorter CR. Without `cr_duration`, it picks the shortest CR
duration, in steps of 10 ns, at which the seed CR drive stays weak on the
control. The seed's Rabi rate on the control's 0-1 and 1-2 transitions, and
its perturbative two-photon rate on the 0-2 transition, stay at most 0.4 of
each transition's detuning from the tone. The fit can raise the drive past
this bound. By default, the nearest of these transitions also sets the
Gaussian edges of the CR pulses.

```python
from quchip import Capacitive, ChargeDrive, Chip, DuffingTransmon

q0 = DuffingTransmon(freq=5.1, anharmonicity=-0.33, levels=3, label="q0")
q1 = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q1")
chip = Chip([q0, q1], couplings=[Capacitive(q0, q1, g=0.003, label="J")])
chip.wire(ChargeDrive(q0, label="xy0"), ChargeDrive(q1, label="xy1"))

gateset = chip.calibrate()
print(gateset.describe())
```

Output:

```text
SX on q0 with spectators q1: 1 - F_avg = 3.008e-05, eigenvalue infidelity = 1.394e-07, leakage = 9.37e-08, status = ok
X on q0 with spectators q1: 1 - F_avg = 7.840e-06, eigenvalue infidelity = 7.077e-07, leakage = 4.97e-07, status = ok
SX on q1 with spectators q0: 1 - F_avg = 3.018e-05, eigenvalue infidelity = 1.065e-07, leakage = 9.54e-08, status = ok
X on q1 with spectators q0: 1 - F_avg = 7.020e-06, eigenvalue infidelity = 4.771e-07, leakage = 4.98e-07, status = ok
ZX90 on q0, q1: 1 - F_avg = 4.165e-05, eigenvalue infidelity = 1.080e-05, leakage = 5.29e-06, status = ok
PulseGateSet on q0, q1; solver rotating frame, product space
    gate       qubits      ns  1 - F_avg   leakage  status
      SX           q0    40.0   3.01e-05   9.4e-08  ok
       X           q0    40.0   7.84e-06   5.0e-07  ok
      SX           q1    40.0   3.02e-05   9.5e-08  ok
       X           q1    40.0   7.02e-06   5.0e-07  ok
    ZX90        q0,q1   370.0   4.16e-05   5.3e-06  ok
```

One notice gives the choices as arguments to pass: `qubits=['q0', 'q1']`,
`pairs=[('q0', 'q1')]`, and `cr_duration=290.0`. The control's 0-1
transition, 100 MHz from the tone, sets the duration. The CR in the other
direction, with the control 100 MHz below the target, would take 420 ns, so q0
is the control. The rule refuses a tone less than 5 MHz from one of these
transitions. It warns when the tone is less than 60 MHz from the 1-2
transition, near the avoided crossing of `|11>` and `|20>`, and when the
qubits are less than 60 MHz apart.

The standard gate set leaves out a pair that has no automatic CR within 5 µs,
such as two qubits that only their readout resonators join. It checks each pair
again on a copy of the chip without the couplings of the other qubits, so a
weak stray coupling that opens a path from q0 to q2 around q1 does not add
their CR, which still runs mostly through q1. The notice names each pair that
it leaves out, and `pairs=` adds it. On a shared bus, every pair of its qubits
gets a CR, and k qubits have k(k-1)/2 pairs, so pass `pairs=` to calibrate only
the pairs that you use.

`chip.calibrate()` passes `max_nfev`, `explore`, `target`, and `progress` to
`gateset.calibrate()`, and its other arguments, such as `pairs` and
`cr_duration`, to `PulseGateSet.standard()`. With these, it builds a new gate set.
Without them, a later call calibrates the kept gate set again. To keep a gate
set that you build, call `chip.set_pulse_gateset(gateset)`.

`calibrate()` prints a line for each native as its fit ends, and
`progress=False` turns this off. Each calibration reports the average gate
infidelity, the leakage, the fitted knobs, the generator of the error after the
ideal gate, and a status. A status other than `"ok"` comes with a warning:

- `"at_bound"`: a knob ends at a bound, so the optimum is outside the range.
- `"weak_direction"`: the fit does not determine some knob combination.
- `"unconverged"`: the fit used all `max_nfev` evaluations before it converged.
- `"solver_floor"`: the error is below ten times the integrator's unitarity
  defect. This is a hint, not a bound: the defect does not measure coherent
  phase errors of the solver.
- `"poor_fit"`: the infidelity is above the target (default `1e-3`) at start
  time 0, at the worst of the start times that the placement check samples,
  or in the worst computational state of the other qubits. Each state of the
  other qubits is scored on its own, so this conditional-state score does not
  see phases that these qubits gather among themselves during the gate, such
  as their own static ZZ. The joint-block score sees them only between
  spectators in the block. Circuits see them all through `unitary()` and
  `run()`.
- `"stale"`: the chip changed after the calibration, for example through
  `q0.freq = ...`, or a native inside this composite was calibrated again
  after it. The gate keeps its earlier pulses, and a circuit that uses it
  warns. Calibrate it again. The built-in natives then take their carriers
  and seeds from the changed chip. A CR keeps its duration, and warns when the
  automatic choice for the changed chip differs. Its edges get longer as the
  qubits come closer in frequency, and a change that makes them too long for
  the kept duration raises an error. For a sweep that brings the qubits close,
  pass a `cr_duration` that is long enough at the closest point. A native that
  you define keeps its template, so define it again when its carrier comes
  from the chip.

`gateset.calibration("ZX90", ("q0", "q1")).summary()` prints the full report.
For gates on up to five qubits it also gives the eigenvalue infidelity, a
spectral score that pyGSTi also reports. It compares eigenvalues only, so it
does not see errors in the eigenvectors, such as a small tilt of the rotation
axis, and it can be much smaller than the average gate infidelity. Some of
these errors only tilt the gate against state preparation and measurement, but
not all: an SY in place of an SX scores 0. `.channel` gives the gate as a
`SubspaceChannel`.

Calibrating a native again starts from its previous knobs. When that fit
converges within the target and at most doubles the previous error, the gate
set keeps it and tries no other start, so a gate that still fits costs a few
solves. Otherwise, and after `calibrate(max_nfev=0)`, every start competes,
the previous knobs among them.

`gateset.calibrate(max_nfev=0)` skips the knob search. Each native keeps its
best start, which for the built-in natives is a closed-form seed from the
chip, and the fit sets only the virtual-Z phases. On the chip above, the seeds
give SX and X errors within a factor of three of the calibrated ones. The ZX90
seed gives `7e-3`, against `4e-5` after calibration, so calibration matters
most for the two-qubit gate. A circuit that uses an uncalibrated gate
calibrates it this way, with a notice, so `gateset.unitary(...)` also works
before `calibrate()`.

## What the fit targets

The calibration block holds the gate's qubits and the gate-set qubits that
couple to them or that the gate's pulses reach through line crosstalk. The fit
targets the ideal gate times the identity on these spectators, with a free
virtual Z on every qubit of the block. Static ZZ and drive crosstalk during
the gate are part of the error. The report also gives the error with all
spectators in `|0>`, with each other qubit in `|1>`, and in the state of the
other qubits where it is largest. Pass
`PulseGateSet(..., spectators="none")` to fit with the other qubits in `|0>`.

`calibration.channel` projects the coherent evolution onto these states.
It omits dissipation even if the chip has collapse channels. A loss of trace
measures leakage. Use `gateset.run()` to include environmental noise.
`calibration.fit_duration` gives the elapsed time of the fit in ns,
including any trailing idle and delayed fields. The interval
`calibration.channel.times` is `(0.0, calibration.fit_duration)`. It
stays with the fit when the chip changes. When rebuilding a report,
pass the original `fit_duration=` value. The sequence alone can end
earlier. A virtual gate can have duration zero. If the duration is
unknown, the report still gives its scores, but `.channel` raises
until you supply the interval or recalibrate.

Static ZZ between a CR target and another qubit adds an error during the CR
tones that the echo does not remove. When the target couples to another
gate-set qubit, directly or through a bus, `PulseGateSet.standard()` gives the
echoed ZX90 rotary starts. In each, the target tone also turns the target
about the ZX axis by N turns per half, along the axis or against it, and the
echo turns it back. N takes the values at which this turn alone would average
the ZZ with the other qubit out to first order over a half. With the Gaussian
edges, these lie between whole turns. The CR also turns the target, by an
eighth of a turn per half in a direction set by the control, so the ZZ error
is reduced, not removed. The calibration solves each start once, fits from the
template and from the two best starts, and keeps the best fit.
`calibration.seed` names the start. On a chain of three transmons 100 MHz
apart with `g = 3 MHz`, the ZX90 on the first pair goes from `5.5e-3` to
`1.6e-4`, with about three times the solves. Pass `rotary=True` or
`rotary=False` to `PulseGateSet.standard()` or `cross_resonance()` to choose.

The fit places the gate at time 0. With the default drives and wiring on
this chip, the built-in SX and X have the same error at every start time.
The echoed CR uses the target's carrier for its CR pulses and the
control's for its echo, so its error changes with the start time. The
report gives the smallest and largest error over start times in [0, 100) ns.

RZ is virtual: a circuit `RZ(λ)` becomes `vz(q, -λ)` and costs no time. The
free Z phases of each fit become trailing `vz` entries of the calibrated
sequence.

## Compose and run circuits

```python
circuit = [("H", "q0"), ("CX", ("q0", "q1"))]
run = chip.run(circuit)
state_error = float(1 - run.fidelity())
average_error = float(1 - gateset.unitary(circuit).fidelity())
print({state: round(float(p), 4) for state, p in run.probabilities.items()})
print(f"State error {state_error:.2e}, average gate error {average_error:.1e}")
```

Output:

```text
{'00': 0.503, '01': 0.0001, '10': 0.0001, '11': 0.4969}
State error 1.50e-04, average gate error 2.1e-04
```

`chip.run()` runs a circuit with the gate set that the chip keeps. It solves
the circuit's schedule from `|00>`, or from a bit string or register state
that you give. The solve includes the chip's collapse channels unless you pass
`dissipation=False`. `run.fidelity()` compares the final state with the
circuit's ideal output and gives `1 - F = 1.5e-4` here.
`gateset.run(circuit)` gives the same result, and `other.run(circuit)` runs a
second gate set on this chip, for example to compare two calibrations. Copies
of the chip, such as those from `with_params()`, have no gate set.

Register states use the dressed computational basis in register order.
For `run(circuit, initial=...)` and `run.fidelity(target=...)`, supply a
unit-norm ket or a positive semidefinite, Hermitian density matrix of
trace one. For a gate fidelity, supply a unitary target. quchip rejects
invalid inputs, including nonfinite entries. A check on a traced value can
raise a JAX runtime error when the compiled program runs. The computed
output keeps its leakage, so its total population can be below one.
If the ideal output has no weight on the selected register with the other
qubits in their ground states, pass an explicit target to `run.fidelity()`.

`unitary()` composes cached gate propagators, so a long circuit costs a few
matrix products. Its `fidelity()` averages over all inputs and gives
`1 - F_avg = 2.1e-4` here. Gates that overlap in time, gates on a chip
without the RWA, gates whose pulses depend on absolute time, and gates on a
drive that overrides `signal()` are solved directly, once per placement.
If a signal transform does not set `linear_time_invariant`, the gate set
solves the whole circuit together. Even pulses in different gates can
affect one another, as when a switch selects a longer path on one line
while a second line is active.
Under an automatic excitation cutoff, a circuit with gates that overlap in
time is solved in one piece (see Large chips).

The decomposition rules turn H, X, Y, Z, S, T, RX, RY, CX, CZ, and SWAP into
the natives. A CX against the direction of the gate set's ZX90 gets an H on
both qubits before and after it. Add your own with `gateset.rule(name, qubits, expansion)`, where
`qubits` is the gate's qubit count and `expansion` returns the instructions
that replace it.

## Gradients and drift

On the dynamiqs backend, `unitary()` and `run()` take JAX-traced RZ angles,
so `jax.grad` and `jax.jit` reach a circuit's fidelity and probabilities.
Inside `jax.jit`, the gate set solves each gate once, outside the trace, and
the compiled function keeps only the algebra of the angles.

`gateset.with_params(bindings)` evaluates the calibrated gates at changed or
traced chip and pulse values, without calibrating again. `gateset.parameters`
lists the paths: chip values such as `"q0.freq"`, knobs such as
`"SX[q0].beta"`, and pulse values such as `"SX[q0].pulse.0.amplitude"`. The
pulses keep their calibrated carriers and timing, and the frame clocks keep
the calibrated qubit frequencies, so a drifted qubit shows its error as a Z
rotation. The dressed states and the idle evolution follow the changed chip.

```python
import jax
from quchip.gateset import PulseGateSet, drag_sx

d0 = DuffingTransmon(freq=5.1, anharmonicity=-0.33, levels=3, label="q0")
d1 = DuffingTransmon(freq=5.0, anharmonicity=-0.33, levels=3, label="q1")
pair = Chip([d0, d1], couplings=[Capacitive(d0, d1, g=0.003, label="J")], backend="dynamiqs")
pair.wire(ChargeDrive(d0, label="xy0"), ChargeDrive(d1, label="xy1"))
sx_set = PulseGateSet(pair, ["q0", "q1"], backend="dynamiqs")
sx_set.add(drag_sx(pair, "q0"))
sx_set.calibrate()

def sx_error(frequency):
    drifted = sx_set.with_params({"q0.freq": frequency})
    return 1 - drifted.unitary([("SX", "q0")]).fidelity()

print(f"{float(jax.grad(sx_error)(5.101)):.3g}")
```

Output:

```text
SX on q0 with spectators q1: 1 - F_avg = 3.008e-05, eigenvalue infidelity = 1.394e-07, leakage = 9.37e-08, status = ok
16.6
```

A binding of a pulse's start time or duration, or of a delay in the signal
chain, raises, since the timing stays as calibrated. A switch or a drive
that overrides `signal()` can move a field only at certain start times.
The gate set checks the windows at each placement and raises if a
binding moves one. A custom drive or transform must keep these times
concrete under JAX tracing. The copy evaluates the
gate set as it is when `with_params()` runs, so a later change of the gate
set does not reach it. A composite native, such as the echoed CR, holds its own copy
of the pulses of its parts, so a binding of a part does not reach it. A
binding of a pulse carrier, and any traced chip value, makes the gate set
solve each gate at each placement.

## Define your own native

A native is a `QuantumSequence` that starts at time 0, its knobs, and its
ideal. Knobs name pulse fields, with optional bounds and scales. This SX on
`q0` goes into a new gate set, because the standard set already has one.

```python
import numpy as np
from quchip import GaussianDRAG, QuantumSequence
from quchip.gateset import Knob, NativeGate, PulseGateSet

element = chip.drive_matrix_elements("q0")["xy0"]
sequence = QuantumSequence(chip)
pulse = sequence.schedule("xy0", envelope=GaussianDRAG(duration=40.0, sigmas=3.0, amplitude=0.012, beta=0.24),
                          freq=chip.freq("q0"), phase=-np.angle(element))
native = NativeGate("SX", ("q0",), sequence,
                    knobs={"amplitude": Knob(pulse, "amplitude"), "beta": Knob(pulse, "beta", scale=0.1)},
                    ideal="SX", free_z=("q0",))
custom = PulseGateSet(chip, ["q0", "q1"])
custom.add(native)
custom.calibrate()
```

Output:

```text
SX on q0 with spectators q1: 1 - F_avg = 3.008e-05, eigenvalue infidelity = 1.394e-07, leakage = 9.37e-08, status = ok
```

A 10 ns pulse in a native with `duration=20` leaves 10 ns of idle time.
Two copies on the same qubit start at 0 and 20 ns. A 12 ns line delay
moves the fields to [12, 22] and [32, 42] ns. The schedule still lasts
40 ns and the solve runs to 42 ns. An explicit duration must cover the
template, including its delays. When a fit adjusts pulse lengths, the gate
reserves the longer of the fitted program and the declared duration, which
defaults to the original template length. Recalibrate to use an edited
template. A native with only virtual frame shifts can take zero time.
Its calibration and circuit apply the shifts without a solver step.

A composite native, such as the echoed CR, builds its sequence from other
calibrated natives, so it follows their calibration.

## Large chips

When the chip's product space has more than 64 states and the chip sets no
space policy, gate-set solves use an excitation cutoff. The gate set starts at
one excitation above the number of gate-set qubits and raises the cutoff until
the gates stop changing, with the other qubits in `|0>` and in `|1>`. Each
drive adds a transient excitation, so `unitary()` and `run()` solve a
circuit with gates that run at the same time in one piece, with one more
excitation for each gate after the first. A warning states each cutoff. These
rules are heuristics, not bounds. Pass
`space=ExcitationCutoff(max_total=K)` to use one cutoff for every solve, or
`space=None` for the full product space.

## Solver settings

Gate-set solves use QuTiP's `vern9` integrator at `rtol=1e-8` and `atol=1e-10`,
or a dynamiqs `Dopri8` method at `rtol=1e-10` and `atol=1e-12`. In checks on
chips of two and three transmons, the calibrated errors changed by less than
2e-5 of their value against solves with `adams` at `rtol=1e-10` and
`atol=1e-12`, and the calibrations ran six to seven times faster. Pass
`options=` to `PulseGateSet` or `PulseGateSet.standard()` to replace these settings, in
the form of the backend that solves.

## Run qutip-qip circuits

`run()`, `unitary()`, `ideal()`, and `schedule()` also take a qutip-qip
`QubitCircuit`. Use Python 3.12 or later. Install the qutip-qip 0.5
development revision tested in CI before requesting the quchip extra.
From a quchip source checkout, run

```bash
python3 -m pip install "qutip-qip @ git+https://github.com/qutip/qutip-qip.git@1ee9916e987056e9b8a4ba6ba15445a0ca4aa2c4"
python3 -m pip install ".[qutip-qip]"
```

For a published 0.6 version, replace `".[qutip-qip]"` with `"quchip[qutip-qip]"`.

```python
from qutip_qip.circuit import QubitCircuit
from qutip_qip.operations.gates import CX, H

qc = QubitCircuit(2)
qc.add_gate(H, targets=0)
qc.add_gate(CX, controls=0, targets=1)
qc_state_error = float(1 - chip.run(qc).fidelity())
qc_average_error = float(1 - gateset.unitary(qc).fidelity())
assert abs(qc_state_error - state_error) < 1e-10
assert abs(qc_average_error - average_error) < 1e-10
print(f"State error {qc_state_error:.2e}, average gate error {qc_average_error:.1e}")
```

Output:

```text
State error 1.50e-04, average gate error 2.1e-04
```

Circuit qubit `i` is `gateset.qubits[i]`. The two checks compare the errors
with those of the earlier circuit before rounding. A gate that the gate
set has as a native or a rule keeps its
name and angles. qutip-qip first resolves other gates, such as ISWAP, into CX,
RX, RY, and RZ. `from_qutip_qip(qc, gateset)` gives the gate-set
instructions.

`to_qutip_qip()` turns the gate set into a
[qutip-qip](https://qutip-qip.readthedocs.io) processor, for tools that work
on qutip-qip processors, such as `plot_pulses()`.

```python
from quchip import to_qutip_qip

processor = to_qutip_qip(gateset)
result = processor.run_state(qc=qc)
state = processor.get_final_circuit_state(result.states[-1])
processor.plot_pulses()
```

The processor compiles each gate with the natives and rules of the gate set,
and `run_state` integrates the chip's Hamiltonian. Static ZZ, crosstalk, and
leakage are in the result, which matches `chip.run(qc)`. `run_state` starts
in the dressed `|0...0⟩`. Give it a bit string such as `"01"`, or a register
state, to start elsewhere. Register states use the dressed computational basis,
as in `run()`, and leakage shows as missing norm or trace.
`run_state(noisy=True)`, the default, includes the chip's collapse channels:
set T1 and T2 on the devices, not with `add_noise()`. A circuit that uses a
native without a calibration runs its closed-form seed with fitted virtual-Z
phases, with a warning.
