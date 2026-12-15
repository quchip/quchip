# Backends and solvers

QuTiP is the default backend, from the `dynamics` extra
(`pip install "quchip[dynamics]"`). Use dynamiqs for JAX gradients, compiled batches,
or accelerator execution. Both solve the model as defined, with its frame,
approximation, controls, and loss channels. The statics run on the core and need neither.

The chip hands out its operators and states as `quchip.algebra.ArrayOperator`
objects. Use `chip.state()`, `chip.bare_state()` or a ket from `chip.dress()`
as the `initial_state` of a solve. For `e_ops`, give local operators keyed by
device, for example `e_ops=chip.e_ops(q="n")` for a device labeled `q`.
A device's `lowering_operator()` is local. Both `chip.observable()` and
`chip.from_array()` return operators on the full chip.

Saved states are `qutip.Qobj` objects on QuTiP and `QArray` objects on
dynamiqs. Use `x.to_array()` for an `ArrayOperator`, `numpy.asarray(x)` for
a `QArray` and `x.full()` for a `Qobj`.

Use `.to_backend("qutip")` or `.to_backend("dynamiqs")` to use a library's
own functions. The conversion keeps the subsystem dimensions. Calling
`qutip.Qobj(x)` directly treats the whole chip as one subsystem, so a
partial trace can give the full state.

```python
ket = chip.state().to_backend("qutip")
first_device = ket.ptrace(0)
h_ghz = chip.hamiltonian().to_backend("dynamiqs")
```

The last line evaluates the Hamiltonian in the chip's frame and basis.
Use `chip.unresolved_hamiltonian()` for the lab-frame expression before the
chip applies its approximations. Both give ordinary GHz. Multiply by `2 * numpy.pi`
for a generator in rad/ns. For a driven sequence, supply the time in ns,
for example `sequence.hamiltonian().to_backend("qutip", t=4.0)`. This gives
the operator at that instant. For the whole evolution, use `sequence.simulate()`.
Individual resolved Hamiltonian terms already use angular units.

The array kernel also builds the model for a solve. In a numerical
`Coupling`, the callback `interaction(a, b, bk)` receives the two devices
and the kernel `bk`. Use `bk.tensor(left, right)` for a tensor product and
`@` for a matrix product. In the product form, `op_a(a)` and `op_b(b)` each
receive just one device. For symbolic products in a `CouplingModel`, see
the {doc}`extension guide <../extensions>`.
The backend converts this model into solver inputs. The kets from
`problem.engine_result.dress()` are kernel objects on both backends.

## Choose a backend and equation

```python
chip = Chip(devices, couplings, backend="qutip")
result = sequence.simulate(duration=100.0, backend="qutip")
```

Install `"quchip[dynamiqs]"`, which includes `dynamics`, and set `backend="dynamiqs"` on the chip or solve, or call
`set_default_backend("dynamiqs")` to use it for every chip without its own backend.
quchip cannot convert traced Hamiltonian values, operator arrays, port parameters, and
pulse coefficients to QuTiP objects, but you can bind traced parameters on a QuTiP chip
and then call `simulate(backend="dynamiqs")`.

| Request | Automatic equation |
|---|---|
| Ket, no collapse channels | `sesolve`: Schrödinger equation |
| Density matrix or collapse channels | `mesolve`: Lindblad master equation |

Leave `solver` unset for this selection, because an explicit `solver="sesolve"`
rejects collapse channels and density matrices. Use `dissipation=False` for an
intentional Hamiltonian-only calculation.

Use `frame="lab"` when a jump has terms that rotate at different frequencies.
For example, a two-level `CollapseChannel(op.sigma_x, rate, "flip")` combines
raising and lowering in the energy basis of a diagonal Hamiltonian.
With reliable reference frequencies, a time-domain solve without a frame
tries `"rotating"`, `"auto"` and `"lab"` in order. Ambiguous dressed labels
can stop the solve before this fallback. Set `reference_freq` on the
affected devices or choose a frame explicitly. An explicit frame that
cannot represent the jump raises an error.
Under differentiation quchip also checks that the cancellation of rotating
terms holds as the traced parameters vary. A trajectory needs each
individual jump to have one phase, even when the total dissipator is constant.

Both backends evolve a deterministic solve in an invariant excitation space
when quchip can prove one from the initial state and the retained operators.
Results keep the physical dimensions, and `result.stats["excitation_reduction"]`
reports the dimensions and the proof or the fallback reason. Under
`ExcitationCutoff(max_total=K)`, both backends evolve only the states with at
most `K` excitations, an explicit approximation that the same record reports.
QuTiP stores the operators of the compact space as CSR matrices. dynamiqs
stores each one as a dense array of the compact dimension, and quchip raises
`MemoryError` when its estimate of such an array exceeds the available memory.
The [model reduction guide](../guides/model-reduction.md#use-an-exact-excitation-space)
solves a 24-transmon ring in its exact space and compares a cutoff with the
full solve.

## Time grid, stepping, and saved states

Omit `tlist` for a pulse-aware grid, and use `duration` to include an idle interval.
An explicit `tlist` goes to the solver and defines the initial and final times,
while adaptive methods choose internal steps separately.

```python
result = sequence.simulate(
    tlist=times,
    e_ops=chip.e_ops(q="n"),
    states="final",
)
```

`states="all"` keeps the history, `"final"` keeps only the final state, and
`"none"` keeps neither. Requested observables remain available in all
cases. State and collapse-flux calculations after the solve need the saved
states that they use.

## QuTiP integration

```python
result = sequence.simulate(
    tlist=times,
    options={"method": "vern9", "rtol": 1e-9, "atol": 1e-11},
)
```

| Calculation | Methods |
|---|---|
| General non-stiff dynamics | `adams` (default), `vern7`, `vern9`, `dop853`, `tsit5` |
| Stiff dynamics | `bdf`, `lsoda` |
| Small constant Hamiltonian or Liouvillian | `diag` |
| Large sparse constant closed system | `krylov` |

For a constant generator, quchip automatically selects `diag` up to Hilbert
dimension 64 for `sesolve` or 32 for `mesolve`, unless you supply adaptive
controls or another method. Cascade-generated Hamiltonians keep adaptive
integration. `diag` cannot be combined with adaptive tolerances or step
controls.

An open system also needs a well-conditioned basis of eigenvectors.
For example, equal decay rates in a three-level cascade give a Jordan
block. The middle population can then contain a term proportional to
`t exp(−γt)`, which a sum of pure exponentials misses. quchip checks
`‖V‖₁ ‖V⁻¹‖₁` for the eigenvector matrix `V`. A failed inverse or a value
at least `1/√eps` (about 67 million in double precision) rules out
diagonalization. An explicit `method="diag"` on a master equation or a
jump trajectory raises `ValueError` in this case. Automatic selection
for a small constant master equation falls back to `vern9` with
`rtol=1e-10`, `atol=1e-12` and the original step limits. The same fallback
applies when the dense diagonalization workspace would exceed available
memory. An explicit request for that workspace raises `MemoryError`.

`rtol` and `atol` set error tolerances, `max_step` caps an internal step in ns,
and `nsteps` caps the step count. quchip supplies pulse-aware step limits, and an
explicit `max_step` or `nsteps` overrides the corresponding limit.
`result.stats["options"]` records the effective settings.

QuTiP's `mesolve` assembles the Lindblad generator as a D²×D² superoperator,
with one term per time-dependent Hamiltonian part. Operators with at most one
quarter nonzero entries, e.g. a reduced model's bands and jumps, are stored
as CSR, so these terms stay sparse. Before assembly, quchip estimates peak
memory from the stored coordinates, including pairs of jump entries whose
product lies below QuTiP's sparse tidy-up tolerance. If the estimate
exceeds available memory, `mesolve` warns
and uses QuTiP's `matrix_form`, which evaluates the master equation on the D×D
density matrix and is slower. Stationary states, propagators with collapse
operators and `smesolve` raise `MemoryError`. dynamiqs applies the generator
without forming it. Selecting `columns` of an open-system propagator on
QuTiP still requires the generator. The separate output check counts
only the requested columns.

In `smesolve` and `ssesolve`, QuTiP forms products of jump operators
before applying their coefficients. quchip moves a common power of two
into the jumps and the inverse into their coefficients to preserve small
rates. A constant Hamiltonian uses the square of each factor. The
measured fields keep their amplitudes and phases. If the range of
entries is too wide for the scaled products in double precision, the
solve raises `ValueError` before scaling.

## dynamiqs integration and gradients

Pass a native method object to change the integrator or its tolerances, for
example for stiff dynamics:

```python
import dynamiqs as dq

result = sequence.simulate(
    tlist=times,
    backend="dynamiqs",
    options={"method": dq.method.Kvaerno5(rtol=1e-9, atol=1e-11, max_steps=100_000)},
)
```

| Calculation | Methods |
|---|---|
| General differentiable dynamics | `Dopri8` (default, `rtol=1e-9`, `atol=1e-11`), `Dopri5`, `Tsit5` |
| Stiff dynamics | `Kvaerno3`, `Kvaerno5` |
| Fixed-step reference | `Euler(dt=...)` |
| Rouchon master equation | `Rouchon1`, `Rouchon2`, `Rouchon3` |
| Constant Hamiltonian or Liouvillian | `Expm` |

Pulse boundaries are supplied as discontinuities. `max_steps` limits work and
is not a step size. Native trajectory calls are described below.

`Expm` exponentiates a constant generator once for each save interval and
takes no steps. For two coupled 8-level transmons in the lab frame, a 200 ns
`sesolve` took 0.005 s instead of 0.51 s after compilation on an Apple-silicon
Mac. Its accuracy is that of `jax.scipy.linalg.expm`, which scales the matrix
too little before it squares
([jax-ml/jax#17756](https://github.com/jax-ml/jax/issues/17756)). In a 1 µs
lab-frame `sesolve` of two coupled transmons with save intervals of 2.5 to
10 ns, the final `Expm` state differed from the exact state by 3.5e-6 up to a
global phase, and the `Dopri8` state by 7.5e-7. When one save interval times
the 1-norm of the generator reaches about 7e5, for example with 50 µs save
intervals in a lab-frame `mesolve` of two transmons, the exponential is NaN
and the solve fails. quchip therefore does not select `Expm` automatically.
Compare an `Expm` result with `Dopri8` before you rely on its phases.

The default gradient mode supports reverse mode (`jax.grad`). For forward
mode (`jax.jacfwd` or JVPs), pass `"gradient": dq.gradient.Forward()` in
`options`. For second derivatives, such as `jax.hessian`, pass
`"gradient": dq.gradient.HigherOrder()` with `Dopri8`, `Dopri5`, `Tsit5` or
`Euler`. Keep graph structure, local dimensions, and term counts fixed
through a traced calculation. The first call compiles, and matching later
calls can reuse that compilation.

## Batches

`simulate_batch()` groups compatible problems. QuTiP distributes larger batches
across worker processes, and dynamiqs vectorizes homogeneous batches. Numerical
failure raises with the original point index and parameter values when available,
and a failed batch does not return partial results.

When only the initial ket changes, dynamiqs can share adaptive steps with
`Dopri8`, `Dopri5` and `Tsit5`. For example, pass
`seq.vary("initial_state", [{"q": 0}, {"q": 1}])` to `seq.simulate_batch()`
for a closed system. All kets use the same Hamiltonian at each stage.
The largest per-ket error determines the step size, so one rapidly evolving
ket can slow the whole batch. Individual solves may take different steps
and differ slightly at the same tolerances. If the shared integration fails,
quchip solves the points independently to recover their results or identify
the failing point. Pulse sweeps and master equations keep independent steps.

A large QuTiP master equation splits each sparse product over up to four
threads. `QUCHIP_NUM_THREADS` sets the count, and `OMP_NUM_THREADS` applies when
it is unset. Batch worker processes use one thread unless `QUCHIP_NUM_THREADS`
is set. Results do not depend on the thread count.

## Stationary states

Use `chip.steadystate()` when the chip has a unique stationary state.
A backend solve needs a constant resolved generator. QuTiP accepts native
stationary methods and linear solvers.

```python
stationary = chip.steadystate(options={"method": "direct", "solver": "spsolve"})
```

`direct` is the usual choice. `eigen`, `svd`, `power`, and `propagator` are also
available. dynamiqs uses a differentiable constrained direct solve.

Passing `options`, even `{}`, selects the backend solve. Without options,
an undriven chip that conserves total excitation can return its vacuum
when the lowering channels prove it unique. This shortcut applies with
an explicit excitation cutoff or more than 64 product states, even in
a frame with time-dependent terms. A cutoff restricts the calculation to
the retained states. Read `stationary.diagnostics["route"]` for the choice
and its reason.

Inspect `residual`, `trace_error` and `positivity_error`. By default both
backends count the independent stationary solutions only up to Hilbert
dimension 16. Within that limit a detected nonunique state raises outside
tracing and gives `NaN` inside `jax.jit`. Above it, `nullity=None` means the
check did not run. Even a small residual then leaves uniqueness open.
Raise `diagnostic_max_dimension` in `options` to request the more expensive
dense check.

Under `Exact()`, a lowering operator can transfer population out of the
dressed ground space, even at zero temperature. Ask for a separate check
when interpreting an equilibrium state or a reflection spectrum.

```python
stationary = chip.steadystate(check_cold=True)
response = VNA(chip).sweep(frequencies, check_cold=True)
```

The check warns below 99% population in the full dressed ground space
with coherent inputs off and bath occupations zero. It can cost another
solve for a warm or driven chip. `chip.steadystate_batch` accepts the same
keyword. The VNA checks only the stationary Liouvillian route and shares
one check across pump amplitudes and probe frequencies at a chip point.
The check is off by default and does not run on traced states. It leaves
the response route and the uniqueness test unchanged.

Before trusting a result, compare the observable at tighter tolerances and
larger local spaces. The [gradients guide](../guides/gradients-and-fitting.md)
checks gradients. The [readout guide](../guides/steady-state-and-vna.md) checks
stationary and transient field responses.

## Native stochastic trajectories

| Physics | QuTiP | dynamiqs |
|---|---|---|
| Quantum jumps | `mcsolve` | `jssesolve` |
| Diffusive pure states | `ssesolve` | `dssesolve` |
| Diffusive density matrices | `smesolve` | `dsmesolve` |

Use the native name in `solver`. `run_args` forwards native call keywords, and
`options` contains the native integrator options. For stochastic dynamiqs calls,
`options` holds native solver keywords: `save_states`, `cartesian_batching` and
`save_extra`. For `jssesolve`, `options` also takes `t0` and `nmaxclick`. Put `method`
and `gradient` in `run_args`. Required native arguments remain required. quchip
supplies no stochastic method, timestep, trajectory count, or stopping policy.

```python
result = sequence.simulate(
    times, solver="mcsolve", initial_state={"q": 1},
    run_args={"ntraj": 100, "seeds": 42},
    options={"keep_runs_results": True},
)
```

Omit `states` to keep native stochastic storage defaults. Explicit `states`
translates to native state-storage flags and rejects conflicting storage options.
dynamiqs keeps a final state, accessible through `result.native`, even with
`save_states=False`. QuTiP per-run results need `keep_runs_results=True`.

`result.native` exposes native keys/seeds, weights, stopping statistics, click
buffers, and measurement records. `result.expect(key)` gives the native ensemble
expectation with shape `(time,)`. `result.average()` gives a standard quchip
analysis result that uses the native weights. `result.run(i)` analyzes one kept run. Native
QuTiP `runs_expect` has axes `(observable, run, time)`, and dynamiqs `expects`
has axes `(run, observable, time)`. Native saved states keep their library's
layout. Access conditional states and observables through `result.run(i)`.

`result.records()`, `result.clicks()` and `result.run_expect(key)` read these
native fields in one layout on both backends. `records().values` has shape
`(runs, channels, intervals)`, and a QuTiP heterodyne solve adds a quadrature
axis of length 2 before the intervals. `records().sampling` names the native
signal sample of each interval: `"start"`, `"middle"` or `"end"` in QuTiP, as
`store_measurement` selects, and `"mean"` in dynamiqs. `clicks()` gives the
click times and channels of each run with its sampling weight, and the weight
of a no-click run that the native sampling solves apart. `run_expect(key)` has
shape `(runs, time)`, and row `i` equals `result.run(i).expect(key)`.

```python
from quchip import with_monitoring

problem = sequence.build_problem(
    times, solver="smesolve", initial_state={"q": 1},
    run_args={"ntraj": 100, "seeds": 42},
    options={"dt": 0.01, "store_measurement": "end", "keep_runs_results": True},
)

channel = problem.engine_result.slh.channels[0]
result = chip.solve(with_monitoring(problem, {channel.key: 0.5}))
```

Select resolved physical channels explicitly, because unselected channels remain
losses. For pure-state SSE, every loss must be monitored at unit efficiency.
Phases are measured relative to the integration frame and keep the coupling
phases as defined. Arbitrary operators use the existing `CollapseChannel` definitions.
Identical operators with different channel keys remain separate measurements.
QuTiP's `heterodyne` keyword passes through `run_args`. For an explicit
two-channel heterodyne construction, define `L/sqrt(2)` and `-1j*L/sqrt(2)` at
the same rate, so their summed dissipator equals `D[L]`.

Records describe the selected input-free coupling operators `L` in the integration
frame. A coherent incident field already drives the captured Hamiltonian, and the
native record does not add its known offset `beta`. The physical outgoing field
`b_out = beta + L` and downstream receiver processing need explicit analysis. An
identity offset defined inside a monitored operator is kept.

Records keep native normalization and intervals. QuTiP's selected start, middle
or end sampling and dynamiqs interval-averaged currents are not interchangeable. Refine
the native timestep to check discretization and norm/positivity errors. Native
advanced jump-sampling averages include the no-click contribution, so an
unweighted mean of the kept jump paths does not reproduce them.

dynamiqs 0.3.7 `Event` can exhaust `nmaxclick` before the evolution completes. The
raw result remains accessible, but quchip's analysis methods reject the incomplete
evolution. Increase the buffer and rerun. Fixed-step click buffers can truncate
records without truncating the state evolution. Check saturation before
interpreting event counts. `clicks().full` marks the runs that filled the buffer.

Parameter batches assign noise before grouping. Omitted QuTiP seeds are independent
and captured in each built point, while explicit seeds are kept for correlated
comparisons. Shared dynamiqs `keys` of shape `(runs,)` (typed keys) are folded with
the logical point index. Supply shape `(points, runs)` to keep explicit key sets,
including repeated sets. Legacy uint32 keys have a trailing dimension of two.
`solve_many([problem, ...])` keeps each point's explicit keys. Solving a built
batch point alone replays its assigned noise and skips quantum partitioning.

The native behavior above is validated with QuTiP 5.3.0 and 5.3.1 and dynamiqs
0.3.7. dynamiqs diffusive SSE supports outer JIT with a static tuple time grid.
Its fixed-noise Euler pathwise derivative is checked against a central finite
difference, which is not an unbiased ensemble-gradient claim for jump events.
dynamiqs SME supports eager execution. Outer vmap with shared concrete efficiencies
and times, and the lack of full SME JIT, were last checked on dynamiqs 0.3.4.
Different efficiencies use separate `solve_many` groups. Its public tuple-time and
outer-JIT validation limitations are kept. No solver replacement is used.

See [QuTiP Monte Carlo](https://qutip.readthedocs.io/en/stable/guide/dynamics/dynamics-monte.html),
[dynamiqs stochastic solvers](https://www.dynamiqs.org/stable/python_api/integrators/dsmesolve.html),
and [Wiseman and Milburn, chapter 4](https://doi.org/10.1017/CBO9780511813948).

## Explicit truncation diagnostics

Simulation no longer checks cutoffs automatically, so call
`check_truncation(result)` to inspect saved states. For reduced storage:

```python
from quchip import check_truncation, with_truncation

problem = sequence.build_problem(times, states="none")
result = chip.solve(with_truncation(problem))

maximum = check_truncation(result)
```

The helper also accepts a built batch. It collects cutoff observables on the
existing grid and does not rerun or change the grid. Final-only checks cover only
the final state, and missing states/samples report unavailable. Trajectory checks
return per-run maxima, separate deterministic no-click paths when present, and
the largest observed value. A small sampled boundary population cannot prove
cutoff convergence or exclude excursions between samples.
