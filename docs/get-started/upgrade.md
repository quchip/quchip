# Upgrade from quchip 0.5.x to 0.6

The 0.6 development version computes spectra, reductions and fits without
a solver. If you simulate pulses or readout, add a solver to your install.
If you use QuTiP or dynamiqs functions on states from a chip, convert the
states first. Keep the 0.5.x environment until you have recovered any saved
models and checked the results you rely on.

## Install the extras your project uses

From the 0.6 source directory, in a fresh virtual environment, run
`python3 -m pip install ".[dynamics,viz]"` for the QuTiP solves and plots
that a plain 0.5.x install included. Use `".[dynamiqs,viz]"` for both
solvers. A plain install still includes JAX for static calculations.

| Calculation or import | Extra |
|---|---|
| Pulse and stationary solves, VNA, measurements, simulation results and pulse gates | `dynamics` |
| JAX derivatives through solves and compiled batches | `dynamiqs` (includes `dynamics`) |
| Plots and interactive graphs | `viz` |
| `from_scqubits`, `to_scqubits` | `scqubits` |
| `from_qutip_qip`, `to_qutip_qip`, qutip-qip circuits | `qutip-qip` with Python 3.12 or later and a compatible 0.5 build |

The `all` extra omits qutip-qip. Python 3.11 skips that dependency even
when you request it. See {doc}`installation` and the
{doc}`gate-set guide <../guides/gate-sets>` for the install commands.
Optional names now load on first access, so even an explicit import can
raise `ImportError`. Catch the exception by type. The message can change.

`chip.backend` and `get_default_backend()` need a solver. The initial default
and `backend="qutip"` share one instance. Changes to it affect other chips.
A solve uses its own `backend=` first, then the chip's choice, then the
process default. A prepared problem keeps that choice.

## Read saved chips and gate fits

- Load 0.5.x pickles in the original environment. Moved classes can prevent
  a sequence, result or diagnostic from loading in 0.6. For a serializable
  chip, save `chip.to_dict()` as JSON and pass the decoded mapping to
  `Chip.from_dict()`. Rebuild the pulse program and attached gate set
  separately. Check any Fock device's `basis` and `projection_levels` that
  the old file omitted.
- Built-in classes keep their saved type keys. Import custom classes before
  loading. When moving a class, keep its old `type_key` or list former keys
  in `type_aliases`. Reapply any `TimeCoefficient` field with
  `serialize=False`, which now reloads at its default. Pass mappings to
  `ChargeBasisTransmon.from_dict(mapping)` and `Fluxonium.from_dict(mapping)`
  positionally across versions. The keyword changed from `data=` to `d=`.
- Preserve `GateCalibration.fit_duration` in ns, including trailing idle time
  and delayed fields. The sequence alone can give a shorter interval.
  Keep the report or copy it with `dataclasses.replace`. When reconstructing
  it, set `fit_duration=0` only for an instantaneous gate. Even a readable old
  report can lack the interval. With `None`, scores remain available but
  `.channel` raises `ValueError`. Recalibrate if the interval is unknown or
  a binding changes when a field reaches the chip.

## Use chip states and operators

`chip.state()`, `chip.bare_state()`, the kets of `chip.dress()`, numerical
device operators and the states and operators returned by a reduction map
now use `quchip.algebra.ArrayOperator` on both backends. Pass a ket directly
as `initial_state`. For solver observables, use local operators, for example
`e_ops=chip.e_ops(q="n")` for a device labeled `q`. Reserve
`chip.observable()` and `chip.from_array()` for full-chip calculations.
They already embed local operators.

Use `x.to_backend("qutip")` or `x.to_backend("dynamiqs")` for library calls
such as a partial trace or fidelity. A direct `qutip.Qobj(x)` can combine
all devices into one subsystem. Saved states of a solve still use the
solver's types. Conversion preserves units. The Hamiltonian from
`chip.hamiltonian()` gives `H/h` in GHz. A resolved Hamiltonian term already
uses rad/ns and keeps its coefficient separate.

The `Coupling(interaction=...)` form calls `interaction(a, b, bk)` with two
devices and an `ArrayAlgebra`. The product form still calls `op_a(a)` and
`op_b(b)` with one device each. Outside a callback, set
`bk = quchip.algebra.ArrayAlgebra()`. Symbolic `CouplingModel.interaction`
keeps the product `a.charge * b.charge` on different endpoints.

| Operation on numerical operators | Use in 0.6 |
|---|---|
| Matrix product, tensor product, adjoint | `a @ b`, `bk.tensor(a, b)`, `a.dag()` |
| Scale, shift by a scalar, positive integer power | `c * a`, add `c` times the identity on the same subsystems, repeat `@` |
| Replace `.full()`, `.to_jax()`, indexing and transpose | Read `x.to_array()` or `bk.to_array(x)`. Index, transpose and multiply entries on that array. |
| Compare operators | Compare `dims`, `column_dims` and the entries. |
| Trace, ket inner product and ket length | Use `numpy.trace`, `numpy.vdot` and `numpy.linalg.norm` on concrete arrays. Divide a nonzero ket by its length to normalize it. For saved states use `result.overlap(target)`. |

Concrete frequencies, energies, shifts and `PhysicsExpr.matrix()` without a
backend now use NumPy even on dynamiqs. `chip.kerr_matrix().values` still
uses JAX. For traced parameters, use `chip.energy()`, `chip.freq()`,
`chip.dispersive_shift()` or `chip.state()`. The last returns a JAX pytree.
`chip.dress()` requires concrete assignments. If a custom space gives a
physically real gap a complex dtype, take its real part before `jax.grad`.
Differentiate a complex signal one quadrature at a time. Use dynamiqs for
traced pulse solves. On QuTiP, a `RuntimeError` can wrap the original
`ValueError`.

## Replace removed calls

| 0.5.x | Use in 0.6 |
|---|---|
| `QuantumSequence.flux_to()` | Set `pulse = envelope.with_params({"amplitude": target_freq - chip.freq(q)})` in GHz. Call `sequence.schedule(flux_line, envelope=pulse, freq=None)` on the wired `FluxDrive`. |
| `Chip.collapse_contributions()` | Iterate over `chip.collapse_records()`. Read `operator`, `rate`, `support`, `source_label`, `channel_name`, `parameter_paths` and `owner` by name. |
| `result.expect_values(...)` | Call `result.expect(...)` on simulation and partitioned results. |
| `result.check_truncation()` | Call `quchip.check_truncation(result)` for simulation, partitioned and trajectory results. Pass a custom threshold as `threshold=value`. |
| `quchip.analyze_static_zz`, `quchip.analysis.analyze_static_zz`, `quchip.StaticZZResult`, `quchip.analysis.StaticZZResult` | Use `chip.static_zz(a, b)` in GHz. After a device elimination with `method="sw"`, `result.pathways({a: 1, b: 1})` gives second-order contributions for that reduction's retained state. |
| `quchip.analyze_dispersive_readout`, `quchip.analysis.analyze_dispersive_readout`, `quchip.DispersiveReadoutResult`, `quchip.analysis.DispersiveReadoutResult` | Use `chip.dispersive_shift(q, r)` for the full pull in GHz, `VNA(chip).resonances()` for weak-probe linewidths in 1/ns and `VNA(chip).sweep(freqs, when={q: 1})` for conditional response. Compute SNR and assignment error separately for your detection model. |
| `quchip.plot_energy_levels`, `quchip.viz.plot_energy_levels`, chip and device methods | Plot `chip.dress().eigenvalues` or the isolated energies from `chip.resolve().bases[label].energies`. |
| `quchip.plot_wavefunction`, `quchip.viz.plot_wavefunction`, device method | Plot columns of `chip.resolve().bases[label].energy_vectors`. |
| `quchip.plot_state`, `quchip.viz.plot_state`, result method | Plot saved states with Matplotlib or the solver library. Define your own plot modes if you used `StateMode`. |
| `quchip.plot_wigner`, `quchip.viz.plot_wigner`, result method | Pass a single-mode QuTiP state to `qutip.plot_wigner()`. |
| `quchip.viz.plot_sparameters` | Plot `result.s(output, input)` against probe frequency. |

To replace `SpectrumSweepResult.state_components_at()`, use the dressed
index directly or read `j = result.dressed_index({"q": 1})[point]`. Skip
`NaN` for missing or low-overlap assignments. Starting from the original
chip, `chip.with_params(result.params[point]).state_components(int(j))`
recomputes the leading bare probabilities, including in a rotated native
basis. If the solver basis already consists of local energy states, you can
reuse a sweep with `store_eigenstates=True`. Pair `result.bare_labels` with
`abs(result.eigenvector_matrices[point][:, int(j)])**2` and sort by
decreasing probability.

## Check calculations that can change

- Give `EffectiveTerms` a Hermitian matrix, for example
  `(h + h.conj().T) / 2`. The concrete solver reads the lower triangle and
  the traced solver symmetrizes it. Weak entries that QuTiP previously
  dropped can change mixing near resonance. Inspect assignment overlaps at
  ties and compare subspaces at degeneracies.
- The first component within a relative `1e-8` of the largest magnitude
  now fixes each local eigenvector's phase. Check signs in transitions,
  X and Y operators and ladder jumps. Recompute native-basis propagators
  and gate inputs. Transform states and observables in the same basis.
- Choose `frame="lab"` for a jump with incompatible rotating bands.
  If dressed reference frequencies are ambiguous, set a frame or supply
  `reference_freq`. Under `Exact()`, use `check_cold=True` in `steadystate()`,
  `steadystate_batch()` or a stationary Liouvillian `VNA.sweep()` to check
  local loss against the undriven cold reference. Traced states skip the check.
- Recheck the gain of a flux drive after eliminating its coupler. The
  conversion requires a common shift of adjacent level spacings. Its
  second-order gain includes counter-rotating paths under `Exact()`, even
  with `method="exact"`. A resonant path can make the gain undefined.

See the {doc}`release notes <../release-notes>` for numerical changes and
{doc}`backends and solvers <../reference/backends-and-solvers>` for solver choices.

## Move extension imports

Import from `quchip` where possible. The engine resolves the chip.
`quchip.algebra` builds its operators, `quchip.transformations` reduces
the model and `quchip.dynamics` prepares and runs solves.

### Imports that warn until 0.7.0

These imports emit `DeprecationWarning` on first access. Replace them
before their removal in 0.7.0.

| 0.5.x | Replacement |
|---|---|
| `quchip.engine.ir.Constant` | `quchip.declarative.signals.Constant` |
| `quchip.engine.ir.DriveOp` | `quchip.control.ops.DriveOp` |
| `quchip.engine.ir.SolveProblem` | `quchip.dynamics.problems.SolveProblem` |

### Chip, analysis and solve imports

For each group, import the same names from the module on the right.

| 0.5.x imports | Module in 0.6 |
|---|---|
| `quchip.chip.DressedResult`, `quchip.chip.KerrMatrix` | `quchip` |
| `quchip.chip.active_patch`, `quchip.chip.eliminate`, `quchip.chip.eliminate_spectators` | `quchip` |
| `quchip.chip.ActivePatchResult`, `quchip.chip.EliminationError`, `quchip.chip.EliminationResult`, `quchip.chip.ReductionMap`, `quchip.chip.SpectatorEliminationResult` | `quchip` |
| `quchip.analysis.VNA`, `quchip.analysis.PortTone` | `quchip` |
| `quchip.engine.simulate`, `quchip.engine.build_problem`, `quchip.engine.solve_problem`, `quchip.engine.solve_many` | `quchip` |
| `quchip.engine.build_steadystate_problem`, `quchip.engine.steadystate`, `quchip.engine.steadystate_batch` | `quchip` |
| `quchip.engine.solve_batch` | `quchip.dynamics.solve` |
| `quchip.engine.SolveProblem`, `quchip.engine.SolveBatch`, `quchip.engine.SteadyStateProblem` | `quchip.dynamics.problems` |
| `quchip.engine.build_engine_result` | `quchip.engine.assembly` |
| `quchip.engine.Carrier`, `quchip.engine.ScalarModulation` | `quchip.declarative.signals` |
| `quchip.engine.CanonicalOperator`, `quchip.backend.EigensystemData`, `quchip.backend.Operator`, `quchip.backend.State` | `quchip.algebra` |
| `quchip.backend.normalize_dims_from_list`, `quchip.backend.validate_two_body_indices` | `quchip.algebra` |
| `quchip.backend.default_solver_steps` | `quchip.algebra.dims` |

For `quchip.ChipTransform` or `quchip.chip.ChipTransform`, use the concrete
result type or define a protocol with a read-only `.chip` property.

### Modules used by extensions

| 0.5.x location | Where to look in 0.6 |
|---|---|
| `quchip.chip.analysis`, `quchip.chip.sw` | `quchip.analysis.chip_analysis`, `quchip.analysis.sw` |
| `quchip.chip.transformations`, `quchip.chip.retarget` | `quchip.transformations`, `quchip.transformations.retarget` |
| `quchip.chip.partition` | `quchip.transformations.partition` for components, `quchip.dynamics.partition_split` for drives, states and observables |
| `quchip.chip.observables`, `quchip.chip.states.bare_state` | `quchip.engine.chip_observables`, `quchip.engine.bare_states.bare_state`. Use the chip methods for `set_state_order` and `superposition`. |
| `quchip.analysis.vna`, `quchip.analysis.measurement` | `quchip.dynamics.vna`, `quchip.dynamics.measurement` |
| `quchip.engine` solve modules | Replace the prefix with `quchip.dynamics` for `problem`, `sampling`, `monitoring`, `truncation`, `partitioned`, `steady_state`, `sector_stationary`, `conditional_response`, `field_statistics` and `input_output`. |
| `quchip.engine.ir` | Signal nodes and functions moved to `quchip.declarative.signals`, controls to `quchip.control.ops`, solve requests, `StateStorage` and `aggregate_batch_metadata` to `quchip.dynamics.problems`. `LinearResponseProblem` stays. |
| `quchip.engine.basis`, `quchip.engine.excitation` | `quchip.declarative.basis` for basis resolution and `quchip.declarative.excitation` for `authored_excitation_changes`, `concrete_excitation_changes` and `excitation_sectors`. Keep `quchip.engine.BasisRecord`. |
| `quchip.engine.observables`, `quchip.engine.states`, `quchip.engine.routes` | Move solve observables, label targets and stationary route helpers to the corresponding modules in `quchip.dynamics`. |
| `quchip.engine.reference`, `quchip.engine.field_noise`, `quchip.engine.slh.ModeResponse` | Import reference elements and planes, field-noise functions and `ModeResponse` from `quchip.chip.port_network`. |

## Update extension signatures

### Models and reductions

- Replace `BaseDevice.set_tunable_param()` with assignment or
  `set_parameter_values(mapping)`. Define each tunable name as a
  `parameter()` field for `with_params()`, sweeps and fits. In
  `quchip.declarative.parameters.build_declared_signature`, pass the old
  second argument as `trailing=`. The new second argument is `leading`.
- Drop `_backend` from `ReductionMap`. Pass a device, coupling or effective
  terms directly to `eliminate(chip, target)` in place of an
  `EliminationTarget`. In `quchip.transformations.methods`, use
  `REDUCTION_METHODS.get(name)` and `tuple(REDUCTION_METHODS)` for lookup
  and enumeration. Keep the key for the method name.
- Replace `lookup_retarget_rule` with
  `quchip.transformations.retarget.retarget_rule(line, target, result_kind, chip)`.
  Pass the source chip first to
  `quchip.transformations.plumbing.plan_stranded_lines(chip, equipment, classify, result_kind)`.
- For third-party conversion use `quchip.interop.import_object` and
  `quchip.interop.export_object`. Keep your own mapping list if you used
  `registered_mappings()`.
- Replace `quchip.utils.batching.expand_axis_groups` with
  `expand_axes(axes, key)` in the same module. Pass the original sweep
  axes and a function that gives each member's key, such as
  `lambda sweep: sweep.name`. Replace
  `quchip.utils.deprecation.warn_renamed` with
  `warnings.warn(message, DeprecationWarning, stacklevel=2)` for a direct caller.

### Operators, dressing and ports

- Import `CanonicalLayout` from `quchip.algebra.canonical`. Drop `basis=`
  from `CanonicalOperator`, `from_dense`, `from_csr`, `from_dia` and
  `with_metadata`. Keep `subsystem_labels` and read `EngineResult.bases`.
  Check the layout before reading `values`. Concrete sparse operators can
  use CSR, traced ones can use DIA with a `support` mask, and mixed port
  operators can be dense.
- Use `expr.matrix(t=...)` for time-dependent expressions.
  `quchip.declarative.expr.materialize_array` no longer takes `t=`.
  For `decompose_two_body_canonical_bands`, set the approximation in
  `chip.resolve()` and read the resolved terms. Implement any custom
  `apply_operator_band_filter` logic separately. Use
  `Callable[[int, int], bool]` in place of `BandPredicate`.
- In `quchip.engine.dressing`, unpack
  `values, vectors, labeling = labeled_eigensystem(engine_result)`.
  Drop the backend argument and the returned eigensystem. For kets use
  `eigensystem_with_kets(values, vectors, engine_result.dims)`.
  Drop `warning_stacklevel=` from `materialize_dressed_result`.
  `label_eigensystem` now takes a `BareProductReference` and always uses
  `assign_rowwise_greedy`. Drop `policy=`. Implement `assign_argmax` with
  the maximum overlap index per row. Supply your own global assignment
  or continuation for `assign_global_greedy` or `track_path`. A spectrum
  sweep labels each point independently.
- In `quchip.engine.network`, replace `network.S`, `network.resolve(base)`,
  `network.dynamical_supports(chip)` and `network.fed_ports(chip, exposure)`
  with `compiled_network(network).scattering`, `composed_slh(network, base)`,
  `cascade_supports(network, chip)` and `fed_ports(network, chip, exposure)`.
- In `quchip.dynamics.input_output`, call `port_operators(engine)` without
  a backend and convert each canonical operator with `.to_backend(...)`.
  Pass the engine first to `with_applied_hamiltonian_terms`. For the former
  `engine.port_terms`, read `tuple(c.collapse_term for c in engine.slh.external_channels)`
  when `engine.dissipation` is true and `()` otherwise.
- Use `problem.drift()` in place of `response_drift(problem)`.
  `try_build_weak_probe_problem` no longer takes `conserving=`. The vacuum
  response includes broadening from excitation-conserving channels such as
  dephasing. Drop `bases` from `LabelTargets.dressed(levels, space=None)`
  and `space=` from `quchip.results.steady_state.build_steady_state_result`.

### Custom solver backends

Move operator factories, algebra and diagonalization from `Backend` to
`ArrayAlgebra`. Pass the kernel to `FockSpace.operator(name, bk)`.
Use `ArrayAlgebra(sparse=False)` for dense storage.
Replace `quchip.backend.compute_two_body_permutation` with
`bk.embed_two_body(op, i, j, dims)` to embed the pair. Read `eigenvalues`
and `eigenstates` from `bk.eigensystem_data(op)`. `bk.coherent(n, alpha)`
displaces the truncated vacuum. The former base implementation summed an
unnormalized series. Use `bk.is_native_state(x)` for kernel states and the
library type for solver states. Apply `ptrace` to each saved state in place
of `ptrace_over_time`.

In addition to existing solve and conversion methods, implement `expect`,
`from_array`, `ptrace`, `state_to_dm`, `tensor_states`, `coerce_state`,
`resolve_solver_options`, `stationary_bytes`, `prepare_batch` and
`solve_batch`. Return `quchip.backend.DeferredBatch` from `prepare_batch`.
It replaces `quchip.backend.EagerBatch`, `quchip.backend.VmappedBatch` and
`quchip.backend.PreparedBatch`. Move `batched_mesolve` and `batched_sesolve`
logic into `solve_batch`. Use `chip.steadystate()` for the sector generator
and its memory and uniqueness checks.
