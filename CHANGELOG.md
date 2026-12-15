# Changelog

This file records notable user-visible changes to quchip.

## Unreleased

### Changes since 0.5.1

[Full comparison: 0.5.1 → main](https://github.com/quchip/quchip/compare/2b8f346834376681f21e91d08828b9345b08efa2...main).

#### Migrating a 0.5.0 project

Use the package-level imports where available. The [compatibility changes](https://github.com/quchip/quchip/pull/273)
keep three old extension names until 0.7.0. The remaining import changes appear below.

##### Choose the extras you use

- A plain `pip install quchip` includes the array kernel and static calculations.
  Install `quchip[dynamics]` for QuTiP solves, result types and pulse gates,
  `quchip[dynamiqs]` for traced solves and `quchip[viz]` for plotting.
  Catch `ImportError` for a missing extra. A missing `DynamiqsBackend`
  dependency now gives a different message. Match the extra name if needed.
- `chip.backend` and `get_default_backend()` need a solver. The initial default
  and `backend="qutip"` now select the same instance. An assignment to that
  instance can affect another chip or a later test.
- Before importing `quchip.from_qutip_qip` or `quchip.to_qutip_qip`,
  install `quchip[qutip-qip]` on Python 3.12 or later with a compatible
  qutip-qip 0.5 build. On Python 3.11 the extra skips qutip-qip even if
  the error message suggests installing it. The `all` extra omits it too.
- `quchip.from_scqubits` and `quchip.to_scqubits` need `quchip[scqubits]`
  at import time.

##### Pass operators between quchip and a solver

- A coupling callback receives `ArrayAlgebra`, including in `interaction=`,
  `op_a=` and `op_b=`. Use `a @ b` to compose operators, `c * a` for a scalar
  coefficient and `bk.tensor(a, b)` for a tensor product when `bk` is the
  supplied algebra. Outside a callback, `quchip.algebra.ArrayAlgebra()` gives
  the same operations.
- Pass kernel objects from `chip.state()`, `chip.bare_state()`, `chip.from_array()`
  and `chip.observable()` directly to a solve. In `e_ops`, map device labels
  to local operators. The saved states of a solve still use the solver's types.
- Use `a.to_array()` for indexing, transposition and pointwise arithmetic.
  Compare `dims` and `column_dims` as well as the entries of two operators.
  For powers, repeat `@`. For a scalar shift, add the corresponding multiple
  of the identity on the same subsystems.
  For concrete arrays use `numpy.trace` for the trace, `numpy.vdot` for a ket
  overlap and `numpy.linalg.norm` for the length of a ket.
  Divide a nonzero ket by its length to normalize it. For a saved state use
  `result.overlap(state)`.
- For a device operator, a bare or dressed ket or a density matrix `x`, use
  `x.to_backend("qutip")` or `x.to_backend("dynamiqs")`. This also works
  for each ket `problem.engine_result.dress().eigenstates[i]`.
  Plain `qutip.Qobj(x)` combines a multi-device space into one subsystem.
  A partial trace can then give the full state. To convert a concrete object directly,
  use `qutip.Qobj(x, dims=[list(x.dims), list(x.column_dims)])`.
  For a two-level device and a three-level device these dimensions are
  `[[2, 3], [1]]` for a ket and `[[2, 3], [2, 3]]` for an operator.
- Concrete frequencies, energies, dispersive shifts and `PhysicsExpr.matrix()`
  without a backend use NumPy. `KerrMatrix.values` still uses JAX even on
  a concrete chip. Use `numpy.asarray` for a concrete NumPy array.
  Under JAX transformations, `chip.state()` returns an `ArrayOperator`
  pytree. Read its entries with `.to_array()`.
- A `CustomSpace` adapter using `matrix(backend=...)` can now yield a complex
  dtype for a real energy gap. Select its real part before `jax.grad`.
  For a complex signal, differentiate the two quadratures separately.
- For traced pulse parameters, use dynamiqs. A failed QuTiP pulse solve
  can now raise `RuntimeError` with a `ValueError` as its cause.
- `chip.hamiltonian().to_backend("qutip")` gives `H/h` in GHz.
  `term.operator.to_backend("qutip")` on a resolved Hamiltonian term keeps
  the term in rad/ns with its coefficient separate. The same conventions
  apply to dynamiqs.
- Inspect the layout and indices of `chip.resolve()` before reading sparse
  data. A concrete kernel matrix can use CSR, a traced matrix can use diagonals
  and mixed port operators can still be dense. When timing a sweep,
  measure preparation, first compilation and repeated solves separately.

##### Move extension imports

Three extension imports still work and warn on first use. Switch to these
paths before 0.7.0, when the old paths will be removed.

| 0.5.0 import | Current import |
|---|---|
| `quchip.engine.ir.Constant` | `quchip.declarative.signals.Constant` |
| `quchip.engine.ir.DriveOp` | `quchip.control.ops.DriveOp` |
| `quchip.engine.ir.SolveProblem` | `quchip.dynamics.problems.SolveProblem` |

- `quchip.analysis.measurement` moved to `quchip.dynamics.measurement`.
  Use `quchip.dynamics` in place of `quchip.engine` for `conditional_response`,
  `field_statistics`, `input_output`, `monitoring`, `partitioned`, `problem`,
  `sampling`, `sector_stationary` and `steady_state`. The request types
  live in `quchip.dynamics.problems`.
- Keep the package-level imports of `active_patch`, `eliminate`,
  `eliminate_spectators`, `ActivePatchResult`, `EliminationError`,
  `EliminationResult`, `SpectatorEliminationResult`, `ReductionMap` and
  `KerrMatrix`. Keep `quchip.engine.BasisRecord`. Their defining modules
  have changed. For `ReductionMap`, drop the old `_backend` argument.
- With the dynamics extra, keep the package-level imports of `VNA`, `PortTone`,
  `build_problem`, `simulate`, `solve_many`, `solve_problem`,
  `build_steadystate_problem`, `steadystate`, `steadystate_batch`,
  `check_truncation`, `with_truncation` and `with_monitoring`.
- Import `ModeResponse`, `ReferenceAmplifier`, `ReferenceDelay`,
  `ReferenceElement`, `ReferenceFilter`, `ReferenceLoss`, `ReferencePlane`,
  `amplifier_values`, `attenuation_value`, `noise_parameters` and
  `thermal_occupation_value` from `quchip.chip.port_network`. The reference
  classes can still be visible through `quchip.engine.reference`.
  Import `authored_excitation_changes` and `excitation_sectors` directly
  from `quchip.declarative.excitation`.
- Resolve time dependence before calling
  `quchip.declarative.expr.materialize_array(expr, bindings=...)`.
  `quchip.engine.dressing.labeled_eigensystem(engine_result)` no longer
  takes a backend. Drop `warning_stacklevel=` from
  `quchip.engine.dressing.materialize_dressed_result`.
- `quchip.results.steady_state.build_steady_state_result` reads the space
  from the problem. Drop `space=`. Replace
  `quchip.engine.input_output.port_operators(engine, backend)` with
  `quchip.dynamics.input_output.port_operators(engine)`. Each returned
  canonical operator supports `.to_backend(...)`.

- Import `CanonicalOperator` from `quchip.algebra` and `CanonicalLayout`
  from `quchip.algebra.canonical`. Drop `basis=` from the constructor,
  `from_dense`, `from_csr`, `from_dia` and `with_metadata`.
  Pass `subsystem_labels=` and read basis records from `EngineResult.bases`.
- Import `build_observable_traces` and `recombine_expect` from
  `quchip.dynamics.observables`. Import `compatible_values` and
  `materialize_compact` from `quchip.dynamics.states`.
- Import the stationary solver helpers from `quchip.dynamics.routes`.
  The moved names are `CutoffCheck`, `automatic_cutoff`, `cutoff_reason`,
  `largest_change`, `liouvillian_route`, `plan_sectors`, `sector_diagnostics`,
  `sector_route` and `warn_cutoff`, with `AUTOMATIC_SECTOR_STATES`,
  `CUTOFF_FLOOR`, `CUTOFF_TOLERANCE`, `FIRST_CUTOFF` and `WEAK_PROBE`.
- Set the approximation on `chip.resolve()`. Extensions using
  `quchip.engine.approximations.apply_operator_band_filter` must now implement
  their own custom filtering. A two-index `BandPredicate` can be annotated
  as `Callable[[int, int], bool]`. In place of `quchip.utils.deprecation.warn_renamed`,
  use `warnings.warn(message, DeprecationWarning, stacklevel=2)` for a direct caller.
- Change the prefix `quchip.chip.transformations` to `quchip.transformations`
  for the elimination functions, result types, `EliminationError`, `ReductionMap`
  and their modules. In `from quchip.transformations import active_patch`
  the name denotes the function. The root spelling is `quchip.active_patch`.
  Pass a device, coupling or effective terms to
  `eliminate` directly. Define your own callable protocol for `ChipTransform`.
  In `quchip.transformations.methods` use `REDUCTION_METHODS.get(name)`
  for lookup and `tuple(REDUCTION_METHODS)` for the available names.
  Keep the lookup key when you need the method's name.
- Replace `quchip.chip.retarget.lookup_retarget_rule` with
  `quchip.transformations.retarget.retarget_rule(line, target, result_kind, chip)`.
  Pass the source chip first to
  `quchip.transformations.plumbing.plan_stranded_lines(chip, equipment, classify, result_kind)`.
- Move operator construction, products and diagonalization from `Backend`
  to `ArrayAlgebra`. Use `ArrayAlgebra(sparse=False)` for dense storage and
  `data = bk.eigensystem_data(op)` for `data.eigenvalues` and `data.eigenstates`.
  `bk.is_native_state(x)` tests for kernel states. Check the library type
  for a solver state. `bk.coherent(n, alpha)` displaces the vacuum in the
  truncated space. The former base implementation summed a truncated series.
- A custom solver backend implements `expect`, `from_array`, `ptrace`,
  `state_to_dm` and `tensor_states`, as well as `coerce_state`,
  `resolve_solver_options`, `stationary_bytes`, `prepare_batch` and
  `solve_batch`. Use the `DeferredBatch` from `prepare_batch()`.
  The old `EagerBatch`, `VmappedBatch` and `PreparedBatch` types are
  gone from both `quchip.backend` and `quchip.backend.containers`.
- For simulation, trajectory and partitioned results, replace
  `result.check_truncation(...)` with `quchip.check_truncation(result, threshold=value)`.
- Replace the former device, chip and result plotting methods with plots
  of the eigenenergies, eigenvectors, saved states or `result.s(output, input)`
  as appropriate. For a Wigner plot of a single mode, pass a QuTiP state
  to `qutip.plot_wigner`. Define your own plotting modes if you used
  `quchip.results.results.StateMode` or `quchip.viz.results.StateMode`.

##### Read saved chips and fitted gates

- Saved chips in JSON keep their type keys across module moves.
  Call `quchip.ChargeBasisTransmon.from_dict(mapping)` and
  `quchip.Fluxonium.from_dict(mapping)` positionally on both versions.
  The keyword for these mappings changed from `data=` to `d=`.
  A `TimeCoefficient` field declared with `serialize=False` now returns to
  its default after loading. Reapply any transient settings.
- Keep `GateCalibration.fit_duration` in ns when reconstructing a report.
  The sequence alone can omit padding or a delayed field. Pass
  `fit_duration=0` for a genuine zero-duration fit. If the interval is
  unknown, `.channel` raises. Recalibrate before using the channel times.
  Keep the original report or use `dataclasses.replace` to preserve the interval.
  Bindings that change a delivered window also need a new calibration.
- For a Python pickle from 0.5.0, reload in the original environment.
  Some devices, sequences and results can still load. The moved signal,
  result and diagnostic classes can prevent others from loading. Even a
  report that loads can lack the fitted interval. Export the chip as JSON
  and rebuild the pulse program and calibration in the new version.
  A saved chip omits its attached gate set.

##### Compare results across versions

- Supply a Hermitian matrix for `EffectiveTerms`, for example
  `(h + h.conj().T) / 2`.
- To compare amplitudes, use one phase convention for the local energy
  eigenvectors.
  At a tie in dressed-state assignment, compare the overlaps.
  At an energy degeneracy, compare the subspace.
- Recompute reference propagators and register inputs for devices in a
  native basis.
  For a jump with incompatible rotating bands, use `frame="lab"`.
- Under `Exact()`, pass `check_cold=True` to `steadystate`, `steadystate_batch`
  or a stationary Liouvillian `VNA.sweep` to check whether local loss
  depopulates the dressed ground space in the undriven cold reference.
- `EliminationResult.describe()` identifies the approximation on the
  original coupling that excluded counter-rotating terms. `Chip.describe()`
  now includes the sector summary with traced parameters. Read the result
  fields directly for calculations.

#### Breaking changes

- quchip now fixes each local energy vector's phase with the first
  component within a relative `1e-8` of the largest magnitude. At a near
  tie, check relative signs when comparing with 0.5.0. They can affect
  `device.transition()`, default X and Y, the `ladder` collapse model
  and named operators of a reduced chip. ([#270](https://github.com/quchip/quchip/pull/270))
- A `Coupling` callback receives the array kernel `bk` in every solve. Replace `a * b` with `a @ b` and `qutip.tensor(a, b)` or `a & b` with `bk.tensor(a, b)`
- On callback operators replace `.full()` and `.to_jax()` with `bk.to_array(a)`, and `.trans()` with `bk.to_array(a).T`. For concrete entries `numpy.asarray(a)` also works
- Use array indexing, conjugation and elementwise products on the entries of a callback operator. Compare entries explicitly in place of operator `==`. For powers use repeated `@`, for a scalar shift add a multiple of `bk.identity(n)`, and for a trace, norm, inner product or matrix exponential use the corresponding array function
- `quchip.algebra.active_algebra()`, `algebra_context()` and `scoped_algebra()` removed. Use `quchip.algebra.ArrayAlgebra()` for operator construction and `backend=` on a solve
- `quchip.algebra.context` no longer provides `assembly_algebra()`, `on_solver()`, `scoped_solver()`, `solver_entries()`, `solver_or_kernel()` and `solver_scope()`
- `quchip.algebra.OperatorAlgebra` and `quchip.algebra.protocol.is_unit()` removed. Import `Operator` and `State` from `quchip.algebra`
- `Backend`, `QuTiPBackend` and `DynamiqsBackend` no longer provide `basis()`, `coherent()`, `create()`, `destroy()`, `diag()`, `identity()` or `number()`. Use `ArrayAlgebra` and convert with `x.to_backend("qutip")` or `x.to_backend("dynamiqs")` when needed
- `Backend.coerce_operator()`, `compact_operator()`, `compact_operators_fit()`, `dag()`, `embed()`, `embed_two_body()`, `linear_combination()`, `matmul()`, `tensor()` and `to_canonical_operator()` and their solver overrides removed. `ArrayAlgebra` provides these operations
- `Backend.eigenenergies()`, `eigensystem_data()`, `is_native_state()` and `norm()` removed with their solver overrides. `ArrayAlgebra` operates on kernel objects. `eager_operators()` removed from both solvers and the kernel
- `quchip.engine.assembly.resolution_on()` removed. `quchip.engine.dressing.eigensystem_with_kets()` no longer takes `algebra`
- `quchip.engine.pulse_space.PulseSpace.embed()` and `authored()` no longer take `solver`. `PulseSpace.create(dense=True)` selects dense storage
- `pip install quchip` installs the core without QuTiP, loky and Matplotlib. A solve needs `pip install "quchip[dynamics]"`, and a plot needs `pip install "quchip[viz]"`
- The operators and states that a chip hands out are `quchip.algebra.ArrayOperator` objects on every install and for every backend: the operators of a device such as `q.lowering_operator()`, `chip.observable()`, `chip.state()`, `chip.bare_state()`, the kets of `chip.dress()` and what a reduction map returns. In 0.5.0 they were `Qobj` or dynamiqs objects, so `.full()`, `.norm()`, `.unit()`, `.overlap()`, `.ptrace()`, `qutip.expect()` and `qutip.fidelity()` on them raise. Use `x.to_backend("qutip")` or `x.to_backend("dynamiqs")` to keep the subsystem dimensions. A solve accepts the kernel objects directly
- `Chip.freq()`, `Chip.energy()`, `Chip.dispersive_shift()`, the arrays of `Chip.dress()` and `PhysicsExpr.matrix()` with no `backend` argument are NumPy numbers for a chip on every backend, and JAX arrays only for traced values. In 0.5.0 a chip on dynamiqs returned JAX arrays
- `chip.backend` is the solver of the chip: the backend of the call, of the chip, or the default. On an install without a solver library it raises `ImportError` with the install line
- `jax.jit` of a function that returns `chip.state()` returns an `ArrayOperator`, which is a JAX pytree, where it returned a dynamiqs array
- `quchip.algebra.array.numbers_for()`, `quchip.algebra.array.takes_jax_numbers()`, `quchip.algebra.context.caller_scoped_algebra()`, `quchip.algebra.context.kernel_scope()` and `quchip.algebra.context.selected_default_algebra()` removed
- `quchip.backend.default_backend_if_installed()`, `quchip.backend.qutip_if_installed()` and `quchip.backend.qutip_installed()` removed
- `quchip.chip.chip.selected_algebra()`, `selected_algebra_for()`, `unselected_solver()` and `result_algebra()` removed
- `quchip.chip.chip.solver_backend()` removed: `chip.backend` is the solver of the chip
- `quchip.Chip.collapse_contributions()` removed: `Chip.collapse_records()` returns the same channels as records with named fields
- `quchip.chip.states.set_state_order()` and `quchip.chip.states.superposition()` removed: `Chip.set_state_order()` and `Chip.superposition()` hold their code
- `quchip.control.batch.axis_metadata()` and `quchip.sweep.axis_metadata()` to `quchip.utils.batching.axis_metadata()`, which takes all axes in one call
- `quchip.control.batch.expand_axis_overrides()` and `quchip.utils.batching.expand_axis_groups()` to `quchip.utils.batching.expand_axes()`
- `quchip.engine.basis.BasisRecord`, `resolve_local_basis()`, `resolve_device_basis()`, `lowest_eigenpairs()` and `differentiable_eigenvector()` to `quchip.declarative.basis`. `quchip.engine.BasisRecord` stays
- `quchip.engine.dressing.native_eigensystem()` to `quchip.engine.dressing.eigensystem_with_kets()`
- `quchip.engine.network.active_generated_pairs()` to `quchip.engine.network.active_pairs()` on the generated pairs of `compiled_network()`
- `quchip.sweep.SpectrumSweepResult.state_components_at()` was removed.
  Run the sweep with `store_eigenstates=True`. At each point use the dressed
  index `j` or give `dressed_index` a mapping. For one excitation on device
  `q` and none elsewhere, use `j = result.dressed_index({"q": 1})[point]`.
  Skip `NaN`, which marks a missing assignment or an overlap below the threshold.
  Pair `result.bare_labels` with `abs(result.eigenvector_matrices[point][:, int(j)])**2`
  and sort by decreasing probability to find the largest components.
- `quchip.transformations.EliminationTarget` removed: `eliminate()` gives a device, a coupling or effective terms to its reduction directly
- `quchip.transformations.methods.lookup_reduction_method()` and `reduction_method_names()` to the mapping `quchip.transformations.methods.REDUCTION_METHODS`, and `ReductionMethod.name` removed
- `quchip.transformations.ReductionMap` has no `_backend` field
- `quchip.algebra.ArrayAlgebra.overlap()` removed
- `quchip.algebra.ArrayAlgebra.trace()` removed
- `quchip.algebra.CanonicalOperator.basis` removed, with the `basis` argument of `CanonicalOperator()`, `from_dense()`, `from_csr()`, `from_dia()` and `with_metadata()`
- `quchip.algebra.OperatorAlgebra.overlap()` removed, with its QuTiP and dynamiqs overrides: `numpy.vdot(backend.to_array(a), backend.to_array(b))` gives the overlap of two kets, and `result.overlap(state)` the overlap with the states of a result
- `quchip.algebra.OperatorAlgebra.trace()` removed, with its QuTiP and dynamiqs overrides: `numpy.trace(backend.to_array(op))` gives the trace
- `quchip.analysis.dispersive_readout` removed
- `quchip.analysis.PortTone` to `quchip.dynamics.vna.PortTone`
- `quchip.analysis.VNA` to `quchip.dynamics.vna.VNA`
- `quchip.analysis.vna` to `quchip.dynamics.vna`
- `quchip.analysis.vna._PortTransfers` to `quchip.dynamics.vna.PortTransfers`, so a resonance result that quchip 0.5 pickled does not load
- `quchip.analyze_dispersive_readout()` and `quchip.analysis.analyze_dispersive_readout()` removed: `chip.dispersive_shift()` gives the pulls, and the VNA gives the linewidths and the conditional response
- `quchip.analyze_static_zz()` and `quchip.analysis.analyze_static_zz()` removed: `chip.static_zz()` gives the static ZZ, and `pathways()` of an elimination result gives its virtual pathways
- `quchip.backend.Backend.batched_mesolve()` and `quchip.backend.QuTiPBackend.batched_mesolve()` removed
- `quchip.backend.Backend.batched_sesolve()` and `quchip.backend.QuTiPBackend.batched_sesolve()` removed
- `quchip.backend.Backend.coerce_state()`, `quchip.backend.Backend.resolve_solver_options()` and `quchip.backend.Backend.stationary_bytes()` have no default, so a subclass of `Backend` that does not define them fails at construction
- `quchip.backend.Backend.eigenstates()` to `quchip.algebra.ArrayAlgebra.eigensystem_data()`
- `quchip.backend.Backend.prepare_batch()` and `quchip.backend.Backend.solve_batch()` have no default, so a subclass of `Backend` that does not define them fails at construction
- `quchip.backend.Backend.ptrace_over_time()` to `quchip.backend.Backend.ptrace()` on each saved state
- `quchip.backend.Backend.sector_generator()` removed. Use `chip.steadystate()` to select the generator.
- `quchip.backend.Backend.sector_solve_bytes()` removed. Use the memory check on the stationary solve.
- `quchip.backend.Backend.sector_unique()` removed. Use the uniqueness check on the stationary solve.
- `quchip.backend.compute_two_body_permutation()` removed. Use `ArrayAlgebra().embed_two_body(op, i, j, dims)` to place the pair.
- `quchip.backend.containers.EigensystemData` to `quchip.algebra.EigensystemData`
- `quchip.backend.default_solver_steps` to `quchip.algebra.dims.default_solver_steps`
- `quchip.backend.EagerBatch` removed
- `quchip.backend.EigensystemData` to `quchip.algebra.EigensystemData`
- `quchip.backend.normalize_dims_from_list` to `quchip.algebra.normalize_dims_from_list`
- `quchip.backend.Operator` to `quchip.algebra.Operator`
- `quchip.backend.PreparedBatch` removed: `prepare_batch()` returns a `DeferredBatch`
- `quchip.backend.protocol.Operator` to `quchip.algebra.Operator`
- `quchip.backend.protocol.State` to `quchip.algebra.State`
- `quchip.backend.State` to `quchip.algebra.State`
- `quchip.backend.validate_two_body_indices` to `quchip.algebra.validate_two_body_indices`
- `quchip.backend.VmappedBatch` removed
- `quchip.chip.active_patch()` to `quchip.active_patch()`
- `quchip.chip.ActivePatchResult` to `quchip.transformations.ActivePatchResult`
- `quchip.chip.analysis` to `quchip.analysis.chip_analysis`
- `quchip.chip.analysis.ChipAnalysis` to `quchip.analysis.chip_analysis.ChipAnalysis`
- `quchip.chip.DressedResult` to `quchip.engine.dressing.DressedResult`
- `quchip.chip.eliminate()` to `quchip.transformations.eliminate()`
- `quchip.chip.eliminate_spectators()` to `quchip.transformations.eliminate_spectators()`
- `quchip.chip.EliminationError` to `quchip.transformations.EliminationError`
- `quchip.chip.EliminationResult` to `quchip.transformations.EliminationResult`
- `quchip.chip.KerrMatrix` to `quchip.analysis.chip_analysis.KerrMatrix`
- `quchip.chip.observables` to `quchip.engine.chip_observables`
- `quchip.chip.partition.CrossEop` to `quchip.dynamics.partition_split.CrossEop`
- `quchip.chip.partition.independence_edges()` to `quchip.transformations.partition.independence_edges()`
- `quchip.chip.partition.LocalEop` to `quchip.dynamics.partition_split.LocalEop`
- `quchip.chip.partition.partition_chip()` to `quchip.transformations.partition.partition_chip()`
- `quchip.chip.partition.PartitionComponent` to `quchip.transformations.partition.PartitionComponent`
- `quchip.chip.partition.PartitionResult` to `quchip.transformations.partition.PartitionResult`
- `quchip.chip.partition.split_drive_ops()` to `quchip.dynamics.partition_split.split_drive_ops()`
- `quchip.chip.partition.split_e_ops()` to `quchip.dynamics.partition_split.split_e_ops()`
- `quchip.chip.partition.split_state_mapping()` to `quchip.dynamics.partition_split.split_state_mapping()`
- `quchip.chip.port_network.PortNetwork.dynamical_supports()` to `quchip.engine.network.cascade_supports()`
- `quchip.chip.port_network.PortNetwork.fed_ports()` to `quchip.engine.network.fed_ports()`
- `quchip.chip.port_network.PortNetwork.resolve()` to `quchip.engine.network.composed_slh()`
- `quchip.chip.port_network.PortNetwork.S` removed. Use `quchip.engine.network.compiled_network(network).scattering`.
- `quchip.chip.ReductionMap` to `quchip.transformations.ReductionMap`
- `quchip.chip.retarget` to `quchip.transformations.retarget`
- `quchip.chip.SpectatorEliminationResult` to `quchip.transformations.SpectatorEliminationResult`
- `quchip.chip.states.bare_state()` to `quchip.engine.bare_states.bare_state()`
- `quchip.chip.sw` to `quchip.analysis.sw`
- `quchip.chip.transformations` to `quchip.transformations`
- `quchip.ChipTransform` and `quchip.chip.ChipTransform` removed: it was a protocol that no call checked
- `quchip.control.sequence._FrameShiftEntry` to `quchip.control.sequence.FrameShiftEntry`, so a sequence that quchip 0.5 pickled does not load
- `quchip.control.sequence._PulseEntry` to `quchip.control.sequence.PulseEntry`, so a sequence that quchip 0.5 pickled does not load
- `quchip.control.sequence.QuantumSequence.flux_to()` removed: schedule the flux pulse with `schedule()` and the amplitude `target_freq - chip.freq(device)`
- `quchip.DispersiveReadoutResult` and `quchip.analysis.DispersiveReadoutResult` removed, with `analyze_dispersive_readout()`
- `quchip.declarative.parameters.build_declared_signature()` takes the arguments `leading` and `middle` before `trailing`, so a second positional argument is now `leading`. Use `trailing=` for the old second argument.
- `quchip.devices.base.BaseDevice.set_tunable_param()` removed: each tunable name is a `parameter()` field, so set it as an attribute or with `set_parameter_values()`
- `quchip.devices.base.BaseDevice.set_parameter_value()` sets `parameter()` fields only, so a device that lists in `tunable_param_names` a name that is no field raises `TypeError` in `chip.with_params()`, in a `SpectrumSweep` over that name and in `fit_a_dress()`: define the name in the class body as `name: Scalar = parameter()`
- `quchip.devices.base.energy_basis_dissipation()` removed: `dissipation()` of `quchip.devices.energy_basis.EnergyBasisRelaxation` builds the channels of `Fluxonium`, `ChargeBasisTransmon` and `EigenbasisDevice`
- `quchip.devices.base.validate_relaxation()` removed
- `quchip.engine.bands.decompose_two_body_canonical_bands()` removed. Let the chip resolve a two-device term. `decompose_canonical_bands` handles one mode.
- `quchip.engine.build_engine_result()` to `quchip.engine.assembly.build_engine_result()`
- `quchip.engine.build_problem()` to `quchip.dynamics.solve.build_problem()`
- `quchip.engine.build_steadystate_problem()` to `quchip.dynamics.steady_state.build_steadystate_problem()`
- `quchip.engine.CanonicalOperator` to `quchip.algebra.CanonicalOperator`
- `quchip.engine.Carrier` to `quchip.declarative.signals.Carrier`
- `quchip.engine.dressing.assign_argmax()` removed. For independent assignments that allow repeated labels, compute the maximum overlap for each row.
- `quchip.engine.dressing.assign_global_greedy()` removed: the labels of every calculation come from `assign_rowwise_greedy()`
- `quchip.engine.dressing.EigenstateReference` removed: every labeling reads a `BareProductReference`
- `quchip.engine.dressing.label_eigensystem(policy=...)` removed: the assignment is always `assign_rowwise_greedy()`
- `quchip.engine.dressing.LabelingPath` removed, with `track_path()`
- `quchip.engine.dressing.track_path()` removed: `SpectrumSweep` labels each point by its overlap with the bare states. Track continuity separately.
- `quchip.engine.excitation.authored_excitation_changes()` to `quchip.declarative.excitation.authored_excitation_changes()`
- `quchip.engine.excitation.concrete_excitation_changes()` to `quchip.declarative.excitation.concrete_excitation_changes()`
- `quchip.engine.excitation.excitation_sectors()` to `quchip.declarative.excitation.excitation_sectors()`
- `quchip.engine.field_noise.amplifier_values()` to `quchip.chip.port_network.amplifier_values()`
- `quchip.engine.field_noise.attenuation_value()` to `quchip.chip.port_network.attenuation_value()`
- `quchip.engine.field_noise.noise_parameters()` to `quchip.chip.port_network.noise_parameters()`
- `quchip.engine.field_noise.thermal_occupation_value()` to `quchip.chip.port_network.thermal_occupation_value()`
- `quchip.engine.ir.Add` to `quchip.declarative.signals.Add`
- `quchip.engine.ir.aggregate_batch_metadata()` to `quchip.dynamics.problems.aggregate_batch_metadata()`
- `quchip.engine.ir.CanonicalOperator` to `quchip.algebra.CanonicalOperator`
- `quchip.engine.ir.Carrier` to `quchip.declarative.signals.Carrier`
- `quchip.engine.ir.CarrierBand` to `quchip.declarative.signals.CarrierBand`
- `quchip.engine.ir.CoefficientRef` to `quchip.declarative.signals.CoefficientRef`
- `quchip.engine.ir.CoherenceResponseProblem` to `quchip.dynamics.problems.CoherenceResponseProblem`
- `quchip.engine.ir.CoherentOp` to `quchip.control.ops.CoherentOp`
- `quchip.engine.ir.Conjugate` to `quchip.declarative.signals.Conjugate`
- `quchip.engine.ir.ControlOp` to `quchip.control.ops.ControlOp`
- `quchip.engine.ir.decompose_carrier_bands()` to `quchip.declarative.signals.decompose_carrier_bands()`
- `quchip.engine.ir.EngineResult.port_terms` removed. Read `tuple(c.collapse_term for c in result.slh.external_channels)` if `result.dissipation` is true and `()` otherwise.
- `quchip.engine.ir.EngineResult.with_applied_hamiltonian_terms()` to `quchip.dynamics.input_output.with_applied_hamiltonian_terms()`
- `quchip.engine.ir.EnvelopeRef` to `quchip.declarative.signals.EnvelopeRef`
- `quchip.engine.ir.evaluate_signal_program()` to `quchip.declarative.signals.evaluate_signal_program()`
- `quchip.engine.ir.ImagPart` to `quchip.declarative.signals.ImagPart`
- `quchip.engine.ir.Multiply` to `quchip.declarative.signals.Multiply`
- `quchip.engine.ir.PolarScale` to `quchip.declarative.signals.PolarScale`
- `quchip.engine.ir.RealPart` to `quchip.declarative.signals.RealPart`
- `quchip.engine.ir.ScalarModulation` to `quchip.declarative.signals.ScalarModulation`
- `quchip.engine.ir.Scale` to `quchip.declarative.signals.Scale`
- `quchip.engine.ir.Shift` to `quchip.declarative.signals.Shift`
- `quchip.engine.ir.signal_children()` to `quchip.declarative.signals.signal_children()`
- `quchip.engine.ir.signal_window_bounds()` to `quchip.declarative.signals.signal_window_bounds()`
- `quchip.engine.ir.SignalNode` to `quchip.declarative.signals.SignalNode`
- `quchip.engine.ir.SignalPower` to `quchip.declarative.signals.SignalPower`
- `quchip.engine.ir.SignalProgram` to `quchip.declarative.signals.SignalProgram`
- `quchip.engine.ir.simplify_signal()` to `quchip.declarative.signals.simplify_signal()`
- `quchip.engine.ir.SolveBatch` to `quchip.dynamics.problems.SolveBatch`
- `quchip.engine.ir.StateStorage` to `quchip.dynamics.problems.StateStorage`
- `quchip.engine.ir.SteadyStateProblem` to `quchip.dynamics.problems.SteadyStateProblem`
- `quchip.engine.ir.Window` to `quchip.declarative.signals.Window`
- `quchip.engine.linear_response.response_drift(problem)` to `problem.drift()` of `quchip.engine.ir.LinearResponseProblem`
- `quchip.engine.linear_response.try_build_weak_probe_problem(conserving=...)` removed: the vacuum route always keeps the broadening of the channels that conserve the excitation number
- `quchip.engine.observables.BandMeta` to `quchip.dynamics.observables.BandMeta`
- `quchip.engine.observables.BandWeight` to `quchip.dynamics.observables.BandWeight`
- `quchip.engine.observables.collapse_number_operator()` to `quchip.dynamics.observables.collapse_number_operator()`
- `quchip.engine.observables.decompose_eops()` to `quchip.dynamics.observables.decompose_eops()`
- `quchip.engine.observables.DeviceLabels` to `quchip.dynamics.observables.DeviceLabels`
- `quchip.engine.observables.EOpKey` to `quchip.dynamics.observables.EOpKey`
- `quchip.engine.observables.OutputMeta` to `quchip.dynamics.observables.OutputMeta`
- `quchip.engine.observables.require_eops_mapping()` to `quchip.dynamics.observables.require_eops_mapping()`
- `quchip.engine.reference.ReferenceAmplifier` to `quchip.chip.port_network.ReferenceAmplifier`
- `quchip.engine.reference.ReferenceDelay` to `quchip.chip.port_network.ReferenceDelay`
- `quchip.engine.reference.ReferenceElement` to `quchip.chip.port_network.ReferenceElement`
- `quchip.engine.reference.ReferenceFilter` to `quchip.chip.port_network.ReferenceFilter`
- `quchip.engine.reference.ReferenceLoss` to `quchip.chip.port_network.ReferenceLoss`
- `quchip.engine.reference.ReferencePlane` to `quchip.chip.port_network.ReferencePlane`
- `quchip.engine.ScalarModulation` to `quchip.declarative.signals.ScalarModulation`
- `quchip.engine.simulate()` to `quchip.dynamics.solve.simulate()`
- `quchip.engine.slh.ModeResponse` to `quchip.chip.port_network.ModeResponse`
- `quchip.engine.solve_batch()` to `quchip.dynamics.solve.solve_batch()`
- `quchip.engine.solve_many()` to `quchip.dynamics.solve.solve_many()`
- `quchip.engine.solve_problem()` to `quchip.dynamics.solve.solve_problem()`
- `quchip.engine.SolveBatch` to `quchip.dynamics.problems.SolveBatch`
- `quchip.engine.SolveProblem` to `quchip.dynamics.problems.SolveProblem`
- `quchip.engine.states.label_state()` to `quchip.dynamics.states.label_state()`
- `quchip.engine.states.LabelTargets` to `quchip.dynamics.states.LabelTargets`, so a result that quchip 0.5 pickled does not load
- `quchip.engine.steadystate()` to `quchip.dynamics.steady_state.steadystate()`
- `quchip.engine.steadystate_batch()` to `quchip.dynamics.steady_state.steadystate_batch()`
- `quchip.engine.SteadyStateProblem` to `quchip.dynamics.problems.SteadyStateProblem`
- `quchip.engine.truncation` to `quchip.dynamics.truncation`
- `quchip.interop.base.registered_mappings()` removed. Use `import_object` or `export_object`. Keep your own mapping list if needed.
- `quchip.plot_energy_levels()`, `quchip.viz.plot_energy_levels()`, `Chip.plot_energy_levels()` and `BaseDevice.plot_energy_levels()` removed: plot the energies of `chip.dress()` or of the device with Matplotlib
- `quchip.plot_state()`, `quchip.viz.plot_state()` and `SimulationResult.plot_state()` removed: plot `result.states` with Matplotlib or with the plots of the solver, such as `qutip.plot_fock_distribution()`
- `quchip.plot_wavefunction()`, `quchip.viz.plot_wavefunction()` and `BaseDevice.plot_wavefunction()` removed: plot the eigenvectors of the device with Matplotlib
- `quchip.plot_wigner()`, `quchip.viz.plot_wigner()` and `SimulationResult.plot_wigner()` removed: `qutip.plot_wigner()` plots a state of a result
- `quchip.results.input_output._LazyDiagnostics` to `quchip.results.input_output.LazyDiagnostics`, so a result that quchip 0.5 pickled does not load
- `quchip.SimulationResult.expect_values()` and `quchip.PartitionedSimulationResult.expect_values()` removed: use `expect()`, which they named a second time
- `quchip.StaticZZResult` and `quchip.analysis.StaticZZResult` removed, with `analyze_static_zz()`
- `quchip.transformations.retarget.lookup_retarget_rule()` to `quchip.transformations.retarget.retarget_rule()`, which takes the line, the eliminated target, the result kind and the source chip ([#268](https://github.com/quchip/quchip/pull/268))
- `quchip.transformations.plumbing.plan_stranded_lines()` takes the source chip as its first argument ([#268](https://github.com/quchip/quchip/pull/268))
- `quchip.engine.channel_frames.local_port_bands()` takes the collapse contribution in place of the port and the carrier cutoff as its last argument ([#268](https://github.com/quchip/quchip/pull/268))
- `quchip.viz.device` removed
- `quchip.viz.plot_sparameters()` removed: plot `result.s(output, input)` with Matplotlib

#### Changes and migration

- QuTiP now retains small quadratures of static Hamiltonians and jump
  products. A slow drive now keeps its static dissipator even when the
  drive terms require separate left and right multiplication. Sparse
  memory estimates count these products. An open-system
  propagator with selected columns checks the generator and the requested
  output separately ([#266](https://github.com/quchip/quchip/pull/266))
- Equal decay rates in a ladder could freeze its population on QuTiP.
  For an ill-conditioned basis of eigenvectors, automatic diagonalization
  of a master equation now falls back to `vern9`. An explicit
  `method="diag"` on that generator raises `ValueError`
  ([#266](https://github.com/quchip/quchip/pull/266))
- A local jump such as `X = a + a†` can rotate at two frequencies. Solves
  previously held it fixed, changing the lab dynamics. With no frame set,
  a solve now tries the planned and lab frames if the rotating frame fails.
  For an incompatible explicit frame, choose `frame="lab"`. Trajectories
  check each jump separately. A port with `operator=None` now takes its
  signed frame frequency from the device's lowering operator in energy order.
  For a complete, resolved local spectrum, quchip can verify a single
  transition in native coordinates even if the rotation introduces roundoff.
  For a dephaser equal to the local Hamiltonian, an explicit rotating
  frame with traced eigenvectors requires resolved gaps between the retained
  levels. Use `frame="lab"` for a sweep through a tie
  ([#266](https://github.com/quchip/quchip/pull/266))
- A small scattering phase after a port now rotates the emitted field even
  when the exposure keeps the port label. The coherent drive is independent
  of that phase ([#266](https://github.com/quchip/quchip/pull/266))
- Distinct carrier frequencies stay distinct when checking a jump or joining
  ports. Small differences can accumulate a large phase over a long solve.
  Set a common frequency explicitly for a static connection
  ([#266](https://github.com/quchip/quchip/pull/266))
- A port with `operator=a + 1e-11 a†` used to pass a rotating-frame check
  that ignored the second term. The terms rotate in opposite directions.
  An explicit nonzero frame now raises `IncompatibleFrameError`. Use
  `frame="lab"` to keep both terms
  ([#266](https://github.com/quchip/quchip/pull/266))
- For a cascade with opposite port charges, `frame="auto"` now assigns
  opposite device frequencies. Reducing a solve to a single excitation
  sector preserves both port carriers. `series_product()` and `feedback_reduce()`
  keep nonzero Hamiltonian corrections below 1e-8 rad/ns
  ([#266](https://github.com/quchip/quchip/pull/266))
- QuTiP checks the two-million-sample limit before allocating a grid
  to estimate the curvature of a long pulse window
  ([#266](https://github.com/quchip/quchip/pull/266))
- `pip install quchip` installs the core: the chip definition, the resolved
  model, the statics, the reductions and the fits, with NumPy, SciPy, JAX,
  psutil and tqdm. The extras add the rest: `pip install "quchip[dynamics]"`
  adds QuTiP for the solves, the results and the pulse-calibrated gate set,
  `dynamiqs` the JAX backend, `viz` the plots, `scqubits` and `qutip-qip`
  the adapters. The `all` extra includes `dynamics`, `dynamiqs`, `viz` and
  `scqubits`. The qutip-qip dependency needs Python 3.12 or later. `import quchip`
  loads only the core, and the root names of an extra load on first use. A name
  or a call whose extra is missing raises `ImportError` with its install line.
  The root also exports `plot_port_network`. ([#260](https://github.com/quchip/quchip/pull/260))
- `quchip.chip` holds the description of a chip, and its modules import the
  engine only inside the methods that use it. The reductions are in
  `quchip.transformations`, and `ChipAnalysis` and the Schrieffer-Wolff code
  are in `quchip.analysis`. Keep the root imports for the reduction functions. A chip builds
  `chip.analysis` on first use. ([#260](https://github.com/quchip/quchip/pull/260))
- `PortNetwork` holds the definition of a network: its components, ports,
  wiring, reference sections and saved form. `quchip.engine.network` compiles
  it, and `quchip.chip.port_network` imports no engine module. ([#260](https://github.com/quchip/quchip/pull/260))
- The `check_truncation()` methods of `SimulationResult`, `TrajectoryResult`
  and `PartitionedSimulationResult` are removed, as their deprecation in 0.5
  announced. Call `quchip.check_truncation(result)`, which returns the same
  report. ([#256](https://github.com/quchip/quchip/pull/256))
- The package `quchip.algebra` holds `ArrayAlgebra`, `CanonicalOperator`
  and `EigensystemData`. `Backend` handles conversions, solves and result
  states. ([#258](https://github.com/quchip/quchip/pull/258))
- The dressed statics (`Chip.dress()`, `freq()`, `energy()`,
  `dispersive_shift()`, `kerr_matrix()` and the calculations built on them)
  need no solver library. `ArrayAlgebra` builds and diagonalizes the static
  Hamiltonian independently of the selected solver. For concrete inputs,
  `freq()`, `energy()`, `dispersive_shift()` and the eigenvalues from `dress()`
  use NumPy. Traced values use JAX. `kerr_matrix().values` uses JAX in both
  cases. The kets are `ArrayOperator` objects.
  A static calculation on a chip with `backend="qutip"` or with no
  backend now accepts JAX-traced parameters, where it raised before. ([#258](https://github.com/quchip/quchip/pull/258))
- The array kernel keeps a static matrix element below `1e-14` GHz, which QuTiP's
  sparse addition removed: two identical two-level resonators at 0.001 GHz
  with `g = 1e-15` GHz under `Exact()` had both one-excitation energies at
  0.001 GHz and now have `0.001 ± 1e-15` GHz, each an equal mixture of the
  two bare states. The energies move by the size of that element, and the
  states change wherever two levels are detuned by about as little: with the
  second resonator at `0.001 + 2e-15` GHz, the two states mix by 14.64% in
  probability. The Hermitian solver reads the lower triangle of a matrix of
  numbers, and `EffectiveTerms` accepts an asymmetry of
  `1e-12 + 1e-12 |h|`, so such terms can move an energy by the asymmetry
  that they hold: 6.25e-13 GHz for opposite entries of 2 and `2 + 2e-12` GHz
  on a two-level mode at 5 GHz, and 4.994e-11 GHz for 200 and
  `200 + 1e-10` GHz. A traced value uses the symmetrized matrix. ([#258](https://github.com/quchip/quchip/pull/258))
- Concrete statics use the same LAPACK solver on dynamiqs and QuTiP.
  Compare subspaces at degeneracies and check label assignments at ties.
  Inside an exactly degenerate
  eigenspace, the vectors are now the basis of LAPACK's Hermitian solver.
  At an exact tie of the label assignment between distinct eigenvalues, a
  label can move to the other tied state: for two identical three-level
  transmons (5.0 GHz, anharmonicity -0.25 GHz, `g = 0.01` GHz) under
  `Exact()`, `energy({a: 1, b: 2})` was 14.770020492 GHz on dynamiqs and is
  now 14.730020534 GHz, as on QuTiP. A solve on dynamiqs that starts from such
  a label starts from the other tied eigenvector. Rounding in the eigenvectors
  decides which of the two tied levels a label takes, so it can differ between
  LAPACK builds. Both backends now share that assignment for concrete inputs. ([#258](https://github.com/quchip/quchip/pull/258))
- `Chip.resolve()`, `hamiltonian()`, `unresolved_hamiltonian()`,
  `describe()` and `status()` need no solver library, and neither do
  `QuantumSequence.resolve()`, `hamiltonian()` and `describe()`.
  `ArrayAlgebra` builds the resolved model. A chip with no backend
  no longer loads QuTiP for these calls. Check the resolved frame if a
  weak term affects the choice of rotating frequencies. For a chip on
  dynamiqs with concrete inputs, the `CanonicalOperator.values` of
  `chip.resolve()` are now NumPy arrays, with the sparse terms in the CSR
  layout, where v0.5.0 held JAX arrays, with the sparse terms in the DIA
  layout, and `chip.resolve().dress()` gives a
  tied label to the same state as on QuTiP. The solver converts the model
  from the kernel. A call selects the solver, followed by the chip's
  backend, then the default. A prepared problem keeps that backend.
  `Chip.resolve()`, `Chip.hamiltonian()`, `QuantumSequence.resolve()` and
  `QuantumSequence.hamiltonian()` also accept JAX-traced parameters on a chip
  with `backend="qutip"` or with no backend, where they raised while QuTiP
  was the default backend. `Chip.unresolved_hamiltonian()` already built its
  expression from traced parameters, and `.matrix()` of it raised.
  `PhysicsExpr.matrix()` with no
  `backend` argument, as in `chip.hamiltonian().matrix()`, builds on the
  kernel, loads no solver library and accepts traced values. A matrix of
  numbers is a NumPy array under every default. For the detuned pair
  above, `<01|H|10>` of `chip.unresolved_hamiltonian().matrix()` is
  `1e-15` GHz, where it was zero on QuTiP. ([#258](https://github.com/quchip/quchip/pull/258))
- The reductions build on the array kernel for a chip on every backend:
  `eliminate()`, `eliminate_spectators()`, `active_patch()` and
  `Chip.partition()`. The `chip.settings` property names the backend
  without loading it. A chip with no backend no longer loads QuTiP for
  these calls. A reduction keeps the same weak matrix elements as the
  statics. For the detuned pair above, exact elimination of the second
  resonator lifts the
  retained `|1>` to a state with 14.64% of its probability on the removed
  resonator, where it gave zero. The reduction map of a result returns
  `ArrayOperator` objects. A coupling or a device whose operators come
  from Python code receives the kernel in a reduction, as in the statics. ([#258](https://github.com/quchip/quchip/pull/258))
- The operator and state helpers of a device and of the chip return
  `ArrayOperator` objects of the array kernel on every install:
  `q.lowering_operator()`, `chip.observable()`, `chip.state()`,
  `chip.bare_state()` and the kets of `chip.dress()`, where 0.5.0 returned
  `Qobj` or dynamiqs objects. An `ArrayOperator` adds, scales and multiplies
  with `@`, and it has `.dag()`, `.dims` and `.shape`.
  `numpy.asarray(x)` gives its matrix. Use `x.to_backend("qutip")` before a
  partial trace to keep the tensor factors. A solve accepts the kernel
  object as an initial state and as an observable
  on both backends, and the results of a solve hold the types of the solver.
  `result.overlap(state)` gives the overlap with a state of a result.
  `chip.backend` names only the solver: the backend of the call, the backend
  of the chip, then the default. On an install without a solver library it
  raises `ImportError` with the install line, and the first
  `chip.bare_state()` of a new process no longer imports QuTiP. ([#263](https://github.com/quchip/quchip/pull/263))
- `Coupling(interaction=...)` receives `ArrayAlgebra` in statics and solves.
  A traced coupling strength can scale a fixed QuTiP matrix returned by
  the callback. Concrete device operators and the kets from
  `problem.engine_result.dress()` are `ArrayOperator` objects on both solvers. ([#266](https://github.com/quchip/quchip/pull/266))
- A traced pulse parameter under `jax.jit` on QuTiP raises `RuntimeError`
  with the original `ValueError` as its cause. Trace solves with dynamiqs. ([#266](https://github.com/quchip/quchip/pull/266))
- QuTiP uses the kernel's entries below `1e-14`. A `1e-15` GHz exchange
  at references of 5 and 6 GHz now selects (5, 5) GHz in the automatic
  frame. Scaling a sum of `1e-15` exchange terms by `1e15` recovers a
  0.02 GHz coupling that used to vanish. The same scaling on a two-level
  displacement gives energies −0.1925824 and 5.1925824 GHz in place of 0 and 5. ([#266](https://github.com/quchip/quchip/pull/266))
- Weak rotating interactions retain both quadratures on conversion to
  QuTiP. Preserving a `1e-13` GHz exchange increased a matrix-form solve
  from 121 to 196 ms and three trajectories from 194 to 364 ms. Directly
  sampling a nine-term generator took 525 µs per matrix, up from 8 µs. ([#266](https://github.com/quchip/quchip/pull/266))
- In a device's eigenbasis the local Hamiltonian uses its eigenvalues.
  For a 216-state pulse, QuTiP kept 216 static entries and the warm solve
  took 417.4 ms, previously 417.1 ms. On dynamiqs the static term took
  one diagonal and the generator 15, down from dense matrices. The warm
  solve took 568 ms, down from 9998 ms. ([#266](https://github.com/quchip/quchip/pull/266))
- Sparse product-space operators keep their diagonals on dynamiqs even
  when padding costs more than dense storage. Seven diagonals of a 4 × 4
  matrix occupy 28 slots. Compact solves still check memory before building
  dense operators on dynamiqs and use CSR on QuTiP. ([#266](https://github.com/quchip/quchip/pull/266))
- A direct resonator port now gives dynamiqs one jump diagonal. A renamed
  or phase-shifted exposure can still give a dense matrix. A 12-level
  steady state with port and internal loss took 15.28 ms, up from 12.48 ms.
  A driven 30-state solve took 13.29 ms, down from 36.73 ms. QuTiP times
  were 2.85 to 2.86 ms and 47.90 to 47.98 ms. ([#266](https://github.com/quchip/quchip/pull/266))
- The dynamiqs layout warning disappeared for a direct three-level port
  in a steady state. A pumped example still warns once when mixing layouts. ([#266](https://github.com/quchip/quchip/pull/266))
- A warm five-transmon problem build took 31.43 to 11.53 ms on dynamiqs
  and 17.35 to 10.92 ms on QuTiP. Reusing the prepared problem on dynamiqs
  took 7.84 ms per solve, up from 7.56 ms. ([#266](https://github.com/quchip/quchip/pull/266))
- The first jitted gradient through a dynamiqs solve without reference
  frequencies took 3.64 s, up from 3.08 s at 256 states on Mac, and
  19.32 s, up from 18.63 s at 4096 states on Colab. ([#266](https://github.com/quchip/quchip/pull/266))
- At a retained energy degeneracy the derivative of the local Hamiltonian
  includes the perturbation inside the tied subspace. In a rotating frame
  an exponential solve can require an extra block of dimension `2d` for
  kets or `2d²` for density matrices when differentiating. ([#266](https://github.com/quchip/quchip/pull/266))
- Native-basis propagators apply the frame at both ends in energy
  coordinates, including for selected inputs and quantum channels. ([#266](https://github.com/quchip/quchip/pull/266))
- Gate simulations and the qutip-qip processor transform dressed register
  inputs and coherences into the solver basis. Increasing the excitation
  cutoff across parallel gates preserves native-basis amplitudes. ([#266](https://github.com/quchip/quchip/pull/266))
- Tracing only `T1` now applies `collapse_rate_threshold` to concrete
  transition ratios. In a three-level charge transmon with threshold 0.25,
  the second excited population after 4 ns changed from 0.87380 to 0.88803.
  Tracing offset charge still retains every transition. ([#266](https://github.com/quchip/quchip/pull/266))
- Rounding differences can change a calibration's search. In one QuTiP
  fit the reported solve count rose from 29 to 32 and beta from 0.245119
  to 0.245156. Its status stayed `poor_fit`. ([#266](https://github.com/quchip/quchip/pull/266))
- `Chip.describe()` of a chip with JAX-traced parameters shows the sector
  line on every backend, where a chip on QuTiP showed "not available". ([#258](https://github.com/quchip/quchip/pull/258))
- With the Hamiltonian as defined held fixed, a static quantity depends on no
  loss rate, apart from the rates of the ports in a cascade or a feedback
  loop, which generate a Hamiltonian term. A custom device that uses a loss
  parameter in its own Hamiltonian is the other case, and the statics follow
  that parameter. A chip
  under `Exact()` with `T1=UNBOUND` on a device now returns its dressed
  frequencies, where it raised a `TypeError`. ([#258](https://github.com/quchip/quchip/pull/258))
- Two vocabularies of `quchip.engine.ir` moved to the packages that own
  them. The signal programs (`SignalNode`, `Constant` and the other signal
  nodes, `ScalarModulation`, `CarrierBand`, `decompose_carrier_bands()` and
  the other signal functions) are in `quchip.declarative.signals`. The control
  operations `DriveOp`, `CoherentOp` and `ControlOp` are in
  `quchip.control.ops`. ([#259](https://github.com/quchip/quchip/pull/259))
- The time-domain solves moved to the new package `quchip.dynamics`. The solve
  calls `simulate`, `build_problem`, `solve_problem`, `solve_batch` and
  `solve_many` are in `quchip.dynamics.solve`. Import `build_steadystate_problem`,
  `steadystate` and `steadystate_batch` from `quchip.dynamics.steady_state`
  or keep the root imports with `quchip[dynamics]` installed. The modules
  `quchip.engine.problem`, `sampling`, `monitoring`, `truncation` and
  `partitioned` are `quchip.dynamics.problem` and the others of the same name.
  The root names, such as `quchip.simulate`, do not change. ([#259](https://github.com/quchip/quchip/pull/259))
- The steady-state, VNA and measurement code moved to `quchip.dynamics`. The
  modules `quchip.engine.steady_state`, `sector_stationary`,
  `conditional_response`, `field_statistics` and `input_output` are
  `quchip.dynamics.steady_state` and the others of the same name,
  `quchip.analysis.vna` and `quchip.analysis.measurement` are
  `quchip.dynamics.vna` and `quchip.dynamics.measurement`, and the
  stationary route choice of `quchip.engine.routes` is in
  `quchip.dynamics.routes`. The solve requests `SolveProblem`, `SolveBatch`,
  `StateStorage`, `SteadyStateProblem` and `CoherenceResponseProblem` are in
  `quchip.dynamics.problems`, and `LinearResponseProblem` stays in
  `quchip.engine.ir`. The root names, such as `quchip.VNA`, do not change.
  ([#259](https://github.com/quchip/quchip/pull/259))
- The rest of the code that only a solve reads moved from `quchip.engine` to
  `quchip.dynamics`: the decomposition of `e_ops` and the output observables
  to `quchip.dynamics.observables`, the label states of a solve to
  `quchip.dynamics.states`, and the batch metadata to
  `quchip.dynamics.problems`. `quchip.engine` keeps the resolution of a chip.
  ([#259](https://github.com/quchip/quchip/pull/259))
- The API reference shows what a user calls: the root names, the exports of
  the user packages, the types that they return, and the names that their
  docstrings link to. The modules and the helpers that only quchip reads have
  no page, and `help()` still gives their docstrings. ([#262](https://github.com/quchip/quchip/pull/262))
- `Backend` holds only what the QuTiP and dynamiqs backends use. The default
  batch path, which solved the points of a batch one by one through
  `batched_sesolve()` and `batched_mesolve()` with an `EagerBatch` or a
  `VmappedBatch`, is removed, and each backend solves a batch with its own
  `solve_batch()`. The sector solve of a steady state no longer goes through
  the backend. A custom backend implements `prepare_batch()`, `solve_batch()`,
  `coerce_state()`, `resolve_solver_options()`, `stationary_bytes()`, `expect()`,
  `from_array()`, `ptrace()`, `state_to_dm()` and `tensor_states()`. ([#263](https://github.com/quchip/quchip/pull/263))
- A statics call builds the cache key of the chip once and passes it down,
  where a call such as `chip.dress()` or `chip.freq()` built it up to four
  times. On a cached chain of four transmons `chip.freq()` takes 0.14 ms,
  from 0.36 ms. ([#263](https://github.com/quchip/quchip/pull/263))

#### New features

- `GateCalibration.fit_duration` gives the fitted interval in ns. Pass it when rebuilding
  a report. An unknown interval raises on `.channel`. ([#272](https://github.com/quchip/quchip/pull/272))
- `x.to_backend("qutip")` and `x.to_backend("dynamiqs")` preserve subsystem
  dimensions and units for states, operators and Hamiltonians. ([#272](https://github.com/quchip/quchip/pull/272))
- The class keywords `type_key` and `type_aliases` fix the type that
  `to_dict()` writes for a device, coupling, drive, envelope, signal
  transform or time coefficient, and add former types that `from_dict()`
  loads. Every class that quchip ships fixes its current type, so saved chips
  keep loading after a class moves to another module.
  ([#255](https://github.com/quchip/quchip/pull/255))

#### Fixes

- `CanonicalOperator` sums repeated CSR coordinates and DIA offsets in dense matrices,
  exports and gate placement checks. These checks used to take the last CSR entry.
  DIA padding and entries excluded by `support` no longer contribute. ([#272](https://github.com/quchip/quchip/pull/272))
- A warning about a discarded coupling band now shows the selected
  `RWA(keep_bands=...)` when supplied. The warning refers to the explicit
  coupling term. A retained term can still couple the same devices.
  ([#271](https://github.com/quchip/quchip/pull/271))
- Under `Exact()`, pass `check_cold=True` to `steadystate()`, `steadystate_batch()` or
  `VNA.sweep()` on the stationary Liouvillian route to warn below 99% dressed ground
  population in the undriven cold reference. The default skips this work.
  ([#271](https://github.com/quchip/quchip/pull/271), [#272](https://github.com/quchip/quchip/pull/272))
- `pickle` can save a `PulseGateSet` with the built-in `drag_sx` and
  `cross_resonance` gates before or after calibration. The gate set
  rebuilds the lab model and free evolution when needed. After a chip
  edit, an echoed gate warns and runs its earlier pulses until the next
  calibration. It used to lose the pulse timing and raise `ValueError`.
  ([#271](https://github.com/quchip/quchip/pull/271))
- A native reserves its full duration on each gate qubit. Serial idles
  wait for earlier gates, including on qubits without a drive line. ([#271](https://github.com/quchip/quchip/pull/271))
- Gate solves follow the delivered fields when a switch responds to
  other pulses or a drive changes its delay with the start time. A
  binding that moves a delivered field's window raises at the affected
  placement. ([#271](https://github.com/quchip/quchip/pull/271))
- A zero-duration native now calibrates with its virtual frame shifts
  and no solver step. ([#271](https://github.com/quchip/quchip/pull/271))
- `GateCalibration.channel.times` includes the trailing idle and delayed
  fields in the original coherent fit. ([#271](https://github.com/quchip/quchip/pull/271))
- An unknown gate raises a `KeyError` that prints its message without
  extra quotes in both `PulseGateSet.ideal()` and `PulseGateSet.unitary()`.
  ([#271](https://github.com/quchip/quchip/pull/271))
- A `PulseGateSet` accepts a chip with a signal transform that has no
  saved form and notices changes to its declared parameters and settings,
  including fields with `serialize=False`.
  ([#271](https://github.com/quchip/quchip/pull/271))
- `PulseGateSet.ideal()` uses the ideal matrix of a native gate even if
  the gate table gives a different matrix under the same name.
  ([#271](https://github.com/quchip/quchip/pull/271))
- If a coupling rejects a drive, `chip.wire()` keeps the chip's earlier
  control equipment. A `ParametricDrive` rejected by a static `Capacitive`
  used to leave a line on the chip. ([#271](https://github.com/quchip/quchip/pull/271))
- A `basis` or `projection_levels` set on a Fock device such as a
  `Resonator` now survives saving and loading the chip and a JAX pytree
  round trip. Devices with neither setting keep their saved form.
  ([#271](https://github.com/quchip/quchip/pull/271))
- `ControlEquipment.crosstalk_matrix()` adds repeated edges with the same
  delay as phasors. It raises `ValueError` for a path back to its own
  source, different delays on a pair, an edge that reads a line an
  earlier stage wrote or a transform between two active stages.
  `set_crosstalk_matrix()` keeps the first active stage in place, even
  when a zero edge or identity matrix comes before a gain.
  ([#271](https://github.com/quchip/quchip/pull/271))
- `CrosstalkMatrix` rejects duplicate labels. Setting or extracting a
  matrix requires wired axes. ([#271](https://github.com/quchip/quchip/pull/271))
- `chip.connect()` preserves intermediate signals and warns about
  incomplete paths in a chain of built-in transforms. ([#271](https://github.com/quchip/quchip/pull/271))
- A list observable in a partitioned solve keeps its length when the
  same device enters a correlator. For a list of two observables,
  `result.expect(q, index=2)` now raises `IndexError`. It used to return
  an operand of the correlator. A single local observable now rejects
  an index even when it shares the device with a correlator. This also
  applies to `expect_final()`. ([#271](https://github.com/quchip/quchip/pull/271))
- `chip.energy()`, `chip.freq()`, `chip.transition_frequency()`,
  `chip.static_zz()`, `chip.dispersive_shift()`, `chip.dressed_anharmonicity()`
  and `chip.kerr_matrix()` give an `AccuracyWarning` when a dressed label
  keeps more than 0.1 of its bare weight in states whose labels enter the
  value with a different coefficient. Near a `|11>` and `|20>` resonance,
  `chip.freq(a, when={b: 1})` and `chip.static_zz(a, b)` can depend on the
  assignment. Their values do not change. The hybridized-label warning
  from `chip.dress()` now points at the caller. ([#270](https://github.com/quchip/quchip/pull/270))
- At a tie, rounding could reverse a drive matrix element between machines
  or under `jax.jit`. The sign now agrees when the first component in the
  phase window stays the same. For a charge-basis transmon at `n_g = 0.5`,
  `E_C = 0.2` and `E_J = 20` GHz, the charge element is −1.3048 at both
  25 and 31 charge states. ([#270](https://github.com/quchip/quchip/pull/270))
- `fit_a_dress()` can now seed a negative cross-Kerr even when the
  strong-coupling endpoint gives a positive value. If the endpoints do
  not bracket the target, the seed searches a logarithmic grid from
  the weak end for the first interval that does. ([#270](https://github.com/quchip/quchip/pull/270))
- A chip with numbers that is first resolved inside `jax.jit` kept traced
  values in its caches after the call: the frame of `chip.resolve()` and the
  labeling of `chip.freq()`. Inside `jax.jit`, such a chip now computes its
  model and its statics in `jax.ensure_compile_time_eval()`, where an
  operation on numbers gives numbers and an operation with a traced input is
  traced. Its caches hold numbers, a later call reuses them, and the compiled
  function holds the numbers in place of the operations that gave them. A
  traced value whose input the cache key does not show, such as that of a
  callback that closes over a traced value, is not cached. `chip.dress()`
  of a chip with numbers now also runs inside `jax.jit` before its first
  eager call. The first call pays for this. For `jax.jit(jax.grad(...))` of
  the dressed frequency of a transmon and a resonator, with the chip built
  from the traced coupling, the first call of a new process takes 1.63 s
  where it took 0.92 s, with 74 single compilations where the trace had 2.
  A second compilation of the same function takes 97 ms where it took 75 ms,
  and a warm call does not change. ([#264](https://github.com/quchip/quchip/pull/264))
- After a projection with no excitation-change record, a global
  `eliminate()` now checks the bands of a retained channel when it resolves
  a frame. The lab solve keeps the sectors reached by the projected jump.
  A channel with two different phases raises the same frame error as on
  the source chip. ([#268](https://github.com/quchip/quchip/pull/268))
- Coherent inputs and output fields now use the signed carrier of the
  projected port, even when it acts on another device. ([#268](https://github.com/quchip/quchip/pull/268))
- After a port projection, dressed frequencies and states under an excitation
  cutoff keep the sectors that the cascade couples. The truncation warning
  also uses the projected ports. ([#268](https://github.com/quchip/quchip/pull/268))
- `dJ_domega_c` and the gain of a converted flux line include every
  second-order path through the coupler. On two transmons under `Exact()`,
  the counter-rotating path changes the gain from 0.00145354 to 0.00149767.
  A number-conserving Hamiltonian keeps its previous gain. The gain assumes
  slow modulation of the coupler frequency at fixed matrix elements, even
  for `method="exact"`. ([#268](https://github.com/quchip/quchip/pull/268))
- At zero detuning a path with zero product contributes zero. A nonzero
  product makes `dJ_domega_c` undefined, even on an edge with zero unit
  exchange element. `method="exact"` reports NaN and adds a note. Converting
  a flux line then raises `EliminationError` or gives a traced gain of NaN.
  Opening a resonant path by varying a zero leg gives NaN in forward and
  reverse mode. See `PHYSICS.md` §10.2 for the limits of that gradient. ([#268](https://github.com/quchip/quchip/pull/268))
- `eliminate()` converts a `FluxDrive` only when its signal moves the
  coupler's level spacings together. Unsupported lines, including a
  fluxonium phase drive and a line on a charge-basis transmon, raise
  `ValueError`. A label conflict with existing equipment or a pump missing
  the required exchange element raises `EliminationError`. A traced
  mismatch gives a nonzero pump a gain of NaN. See `PHYSICS.md` §11.2
  for the conversion limits. ([#268](https://github.com/quchip/quchip/pull/268))
- The notes of `eliminate()` now describe the second-order gain and the
  survivor Lamb-shift modulation that a converted pump omits. ([#268](https://github.com/quchip/quchip/pull/268))
- A frequency control still converts after an independent reduction when
  its operator acts as the identity on the other devices. ([#268](https://github.com/quchip/quchip/pull/268))
- `pickle` can save the results of `chip.dress()` and `eliminate()`.
  A loaded result builds kets and computes pathway contributions on
  request, just as the original does. ([#268](https://github.com/quchip/quchip/pull/268))
- A write of `coupling_channel` or `collapse_rate_threshold` on a
  `Fluxonium`, a `ChargeBasisTransmon` or an `EigenbasisDevice` gets the
  checks of the constructor. Before, an `EigenbasisDevice` took any
  `coupling_channel` and each device took a negative threshold. ([#263](https://github.com/quchip/quchip/pull/263))
- A time coefficient leaves out of `to_dict()` a parameter defined with
  `serialize=False`, as the devices, couplings, drives and envelopes do,
  and loads it at its default. ([#263](https://github.com/quchip/quchip/pull/263))
- `get_default_backend()` returns the shared QuTiP backend that
  `backend="qutip"` names. Before, the default was a second instance with its
  own operator cache. ([#258](https://github.com/quchip/quchip/pull/258))
- A port network whose channel mixes several ports, or whose ports form a
  cascade, raises `MemoryError` before it builds a dense coupling or cascade
  Hamiltonian that does not fit in memory, as the rest of the resolve does.
  Before, the allocation itself failed or exhausted the machine. ([#260](https://github.com/quchip/quchip/pull/260))
- `ArrayAlgebra.coherent()` returns the displacement
  `exp(alpha a† - alpha* a)` of the n-level vacuum for every truncation.
  The default coherent state of a custom backend used to sum the analytic
  series without normalizing and raised above 21 levels.
  ([#258](https://github.com/quchip/quchip/pull/258))
- For an operator with traced values, the planner of `frame="auto"` uses
  the candidate bands that the stored entries of the operator and its
  defined excitation changes allow. A dense traced matrix with neither
  restriction supplies every candidate band. An operator with numbers is
  still pruned by its values inside a traced call. With reliable references
  and no frame defined, a time-domain solve tries `rotating`, `auto` and
  `lab` in that order until it finds a frame that fits. An operator with a
  traced factor now keeps the entries of its factors with numbers. Before,
  the traced model carried further bands whose entries were all zero, and
  the planner counted them. Take two two-level resonators at 5 and 6 GHz
  with these reference frequencies under `Exact()`, and a `Coupling` whose
  callback returns `z * bk.from_array(M)` with `M = 1 ⊗ X`. Take the
  coefficient of `1 ⊗ X` to be 0.03 GHz in this example. With numbers, the
  frames are (5, 6) GHz and the model has 2 time-dependent terms. Under
  `jax.jit`, 0.5.0 gave (5, 5) GHz and 6 terms, of which four were zero,
  and the frames are now (5, 6) GHz with 2 terms. `result.frame`, the stored
  states of the integration frame and the terms of `chip.resolve()` follow
  the frame. A change of the integration frame alone keeps the lab-frame
  energies and states, and the expectation values of observables that are
  transformed consistently (`PHYSICS.md` §4.1). A call with numbers also
  applies tests on values, which a traced call cannot apply to a traced
  value. Where such a test decides, the two calls can still differ, as in
  0.5.0. The known cases are in `PHYSICS.md` §4.4. One of them touches this
  change: a callback that returns `bk.from_array(z * M)` hands over a dense
  traced matrix. Neither stored entries nor defined excitation changes
  restrict it, so it supplies every candidate band and keeps the frames
  (5, 5) GHz. ([#264](https://github.com/quchip/quchip/pull/264))

#### Performance

- On the QuTiP backend, `VNA.sweep(..., when={q: 1})` now solves small
  coherence blocks for several probe frequencies at once and reuses the
  jump terms across the sweep. ([#281](https://github.com/quchip/quchip/pull/281))
- After `eliminate(..., local=True)`, `QuantumSequence.resolve()` splits a
  dense drive operator into bands by grouping its nonzero entries. This
  avoids one scan of the matrix for each possible level change.
  ([#270](https://github.com/quchip/quchip/pull/270))
- A chip with traced parameters builds its model on the array kernel, where
  0.5.0 built it with the solver backend of the chip. The kernel stores the
  traced terms of `chip.resolve()`, `sequence.resolve()` and the statics
  that have a structure in diagonal form where possible, with fixed offsets
  and traced values. A Hamiltonian that a port network generates can stay
  dense. For a chain of five 4-level transmons (dimension 1,024) with every
  parameter traced, one value and
  gradient of the static term of `chip.resolve()` takes 0.18 s where it took
  0.28 s in 0.5.0, and the peak memory of the process is 775 MiB where it
  was 891 MiB. The static term holds 0.15 MB of diagonals, and a dense matrix
  of this dimension holds 16.8 MB. `ArrayOperator.data` of an operator in
  diagonal form is a
  `quchip.algebra.diagonals.Diagonals`, and `CanonicalOperator` has the new
  field `support` for the entries of a traced DIA operator. ([#264](https://github.com/quchip/quchip/pull/264))
- `import quchip` no longer loads `scipy.optimize`. `fit_a_dress()` and the
  gate-set calibration load it when they start, and the import takes about a
  fifth less time.
  ([#265](https://github.com/quchip/quchip/pull/265))
- A pulse-calibrated gate set with an automatic excitation cutoff propagates
  each block once for each cutoff that it compares, where it propagated it
  twice. It looks up each clock frequency once for each set of computational
  states, and it checks the excitation charges of the chip's own terms without
  a dense matrix.
  ([#265](https://github.com/quchip/quchip/pull/265))
- `from_scqubits()` of a `HilbertSpace` takes one eigensystem of each
  subsystem, where it took one more for each coupling factor, and
  `to_scqubits()` lifts the coupling operators of a subsystem with one
  eigensystem, where it took one for each coupling.
  ([#265](https://github.com/quchip/quchip/pull/265))
- One call repeats less work. `SpectrumSweep` with `store_eigenstates=True`
  builds a ket only for each stored state. `RWA()` filters a coupling by the
  total level of each state, with a third of the memory. The band
  decomposition sorts the entries of an operator once, and an operator that
  gets a new tag or a scalar factor shares its buffers.
  ([#265](https://github.com/quchip/quchip/pull/265))
- `fit_a_dress(evaluator="local")` builds one restricted chip for each
  distinct neighborhood in a residual evaluation, where each target built and
  diagonalized its own, and the fit no longer computes the residuals at its
  start and at its solution twice. A fit of two coupled transmons with
  readouts takes 0.16 s where it took 0.26 s.
  ([#265](https://github.com/quchip/quchip/pull/265))
- `eliminate()` of a device resolves the local bases of its patch once, where
  the Hamiltonian, the excitation analysis and the projections each resolved
  them.
  ([#265](https://github.com/quchip/quchip/pull/265))
- An exact reduction stops the inverse square root of its overlap matrix once
  the iteration repeats bit for bit, with the result of the 64 iterations that
  it ran before. A traced reduction keeps 64 iterations.
  ([#265](https://github.com/quchip/quchip/pull/265))
- `result.populations` of a solve in a compact excitation space reads the
  saved amplitudes or diagonal entries, where it lifted every saved state to
  the product space. For six 3-level resonators with loss and 41 saved states
  it takes 0.15 ms and 0.6 MB, where it took 62 ms and 0.7 GB. A device in a
  rotated native basis keeps the lifted route.
  ([#265](https://github.com/quchip/quchip/pull/265))
- A dynamiqs batch shares the observables that its problems copied from one
  source without a dense comparison.
  ([#265](https://github.com/quchip/quchip/pull/265))
- `ResonanceResult.scattering()` evaluates the reference-plane transfers of an
  unchanged chip directly, where it built the weak-probe model again at each
  call. A chip that was edited after `VNA.resonances()` is read again, as
  before.
  ([#265](https://github.com/quchip/quchip/pull/265))

#### Development

- `tests/test_layering.py` checks the imports between the packages against
  the layout that separates the core from the solvers, and
  `tests/layering_known.txt` lists the imports that still break a rule.
  `tests/public_api.txt` records every public name, and a test checks that
  each one imports. `tools/write_refactor_references.py` writes reference
  numbers for the statics, resolve and solve paths. The `core-only` CI job
  runs the test modules of `tests/core_only.txt` without the optional
  libraries.
  ([#255](https://github.com/quchip/quchip/pull/255))
- The packages call each other through public names. Collapse channels come
  as `CollapseContribution` records from `Chip.collapse_records()`, and
  code that nothing reached is removed. A call whose optional library is
  missing raises one `ImportError` with the install line in quotes, as in
  `pip install "quchip[scqubits]"`.
  ([#256](https://github.com/quchip/quchip/pull/256))
- The `core-only` CI job installs quchip with no extra and runs eight more
  test modules, and it checks a plain `pip install .` with
  `tools/check_core_install.py`. The other test jobs install every extra, the
  Python 3.12 job adds qutip-qip from a pinned revision, and the docs job
  installs from the constraint file. The `test` and `docs` extras install
  the extras that their runs need. ([#260](https://github.com/quchip/quchip/pull/260))

## [0.5.1] - 2026-12-12 <a id="quchip-0-5-1"></a>

### 0.5 series highlights

The 0.5 series extends simulations and model reduction to large chips, and adds
gate and pole analysis of pulses and readout:

- Pulse solves on QuTiP and dynamiqs evolve in an exact excitation space when
  quchip can prove one, and dressed queries diagonalize only the sectors they
  need. A ring of 24 three-level transmons with one excitation evolves in 24
  states instead of 3²⁴.
- `ExcitationCutoff(max_total=K)` keeps the states with at most `K`
  excitations. On large conserving chips, finite-power VNA calls, output
  spectra and correlation functions choose `K` themselves, compare it with
  `K + 1`, and warn which cutoff they kept.
- `eliminate_spectators(chip, keep)` reduces a chip to the kept devices, one
  Schrieffer–Wolff step at a time. With `local=True`, each step works on a
  patch around the removed device. Removed readouts keep their dressed VNA
  response on their own port, on a shared feedline, and on a two-way hanger
  feedline. `pathways()` attributes each retained element to virtual states.
- `VNA.sweep(..., when={q: 1})` gives the weak-probe response conditioned on a
  qubit state, with every declared loss channel. `VNA.resonances()` returns the
  poles of the weak-probe response with their linewidths, mode composition and
  residues.
- `subspace_propagator()` reads a pulse sequence as a closed-system gate on
  dressed qubit states, with the leakage of each input and the average gate
  fidelity. `chip.rotation_amplitude()` gives a first-guess amplitude from the
  envelope area. Pulse `detuning=` and `frame=` keep calibrated rotation axes
  when pulses move or use cross-resonance control.
- Flux-tunable transmons scale their charge and phase operators with the
  static bias, in couplings, drives, observables and ports.

A level label such as `{"q0": 1}` now names the dressed state in every
workflow, also as an initial state. Pulse solves on a chip without a frame
use the rotating frame, and a pulse without `freq` on a charge, phase or
two-photon line takes a carrier at its device. Every built-in device uses the
textbook charge sign `[φ, n] = +i`, so charge-drive matrix elements on Fock
devices change sign.
[Changes since 0.4.0](https://docs.quchip.org/release-notes.html#quchip-0-5-0)
describes these rules and every other change that can need action when you
upgrade.

### Changes since 0.5.0

[Full comparison: v0.5.0 → v0.5.1](https://github.com/quchip/quchip/compare/v0.5.0...v0.5.1).

#### Fixes

- Under `RWA()`, a carrier and detuning that cancel exactly now give the full
  stationary drive under JAX. A nonzero sum still selects one sideband.
  ([#275](https://github.com/quchip/quchip/pull/275))

#### Performance

- On dynamiqs, forward-mode derivatives of a pulse solve with respect to
  carrier frequencies (`jax.jvp`) no longer evaluate the control signals once
  per matrix element of dense operators, such as those of a chip reduced with
  `eliminate()`. For four 4-level transmons with three eliminated couplers,
  crosstalk and four tones on each line, the derivative took about 20 min
  on two x86 CPU cores and now takes 8 s. Its first call compiles longer
  than before and takes 2.8 min; on three such transmons, the first call
  takes 37 s instead of 27 s.
  ([#269](https://github.com/quchip/quchip/pull/269))
- Dense dynamiqs solves preserve double precision for signals and their
  derivatives even when another signal uses single precision.
  ([#275](https://github.com/quchip/quchip/pull/275))

#### Documentation and examples

- The README is shorter. "How quchip works" now follows the example, and the
  README points to the documentation for the install options, guides and
  studies. The installation page gains the install from source. Each README
  figure sits on its own white card and reads on light and dark pages, since
  GitHub picked the light or dark image by the system's color scheme and not
  by its own theme. The spectrum colors each branch by the state that it
  resembles.
  ([#269](https://github.com/quchip/quchip/pull/269))

## [0.5.0] - 2026-12-09 <a id="quchip-0-5-0"></a>

### 0.5 series highlights

quchip 0.5 lets you simulate large chips, reduce them to a few devices
and calibrate gates with spectator qubits present.

- QuTiP and dynamiqs can evolve pulses in an exact excitation space.
  A ring of 24 three-level transmons with one excitation evolves in 24
  states instead of 3²⁴. For an approximate solve, set
  `ExcitationCutoff(max_total=K)`.
- `eliminate_spectators()` reduces a chip to the kept devices, and removed
  readouts keep their VNA response.
- `quchip.gateset` calibrates DRAG and echoed cross-resonance gates and runs
  circuits, also from qutip-qip.
- You can condition a VNA sweep on a qubit state, extract resonance poles
  and linewidths, and analyze dispersive readout from the chip model.

When upgrading, check your initial states, rotating frame, pulse carriers
and charge-drive phases. The defaults and conventions below can change
your results.

### Changes since 0.4.0

[Full comparison: v0.4.0 → v0.5.0](https://github.com/quchip/quchip/compare/v0.4.0...v0.5.0).

#### Changes and migration

- Level labels such as `{"q0": 1}` now select dressed states, including in
  `initial_state`, `chip.superposition()` and `chip.compact_state()`.
  Pass `chip.bare_state(...)` for a bare start.
  ([#205](https://github.com/quchip/quchip/pull/205))
- `Chip()` sets no frame: time-domain solves use the rotating frame and warn,
  and static calculations stay in the lab frame. Stored states are in the
  solve frame, and `result.state(..., frame="lab")` converts them. Pass
  `Chip(frame="lab")` for the 0.4 behavior.
  ([#214](https://github.com/quchip/quchip/pull/214))
- A pulse without `freq` on a charge, phase or two-photon line takes a carrier
  at its device's dressed `0 -> 1` frequency, twice that on two-photon lines,
  and warns. Pass `freq=None` for the 0.4 baseband pulse. `charge(freq=None)`
  now also gives a baseband pulse, where 0.4 used the device frequency: omit
  `freq` instead.
  ([#213](https://github.com/quchip/quchip/pull/213))
- The charge convention is now `[φ, n] = +i`. On Fock devices and
  `FluxTunableTransmon`, charge-drive matrix elements flip sign. Add π to
  calibrated `ChargeDrive` phases to preserve the gates. On a
  `ChargeBasisTransmon`, the phase operator flips sign instead. Recheck
  `PhaseDrive` populations at nonzero offset charge.
  ([#222](https://github.com/quchip/quchip/pull/222))
- Capacitive couplings use each device's charge operator, so their
  counter-rotating terms change sign. `FluxTunableTransmon` scales charge by
  `s = (E_J(Φ)/E_J,max)^(1/4)` and phase by `1/s`, so `g` and drive
  amplitudes refer to the sweet spot. To keep a calibration at another bias,
  divide `g` and charge amplitudes by `s` and multiply phase amplitudes by it.
  ([#108](https://github.com/quchip/quchip/pull/108))
- With real-carrier halving, `IX_per_amplitude` and `ZX_per_amplitude`
  have half their 0.4 magnitudes. Between Fock devices both also flip sign.
  Under `RWA()`, carrier drives keep their longitudinal bands, and
  `keep_bands=` must list the adjoint of each band.
  ([#122](https://github.com/quchip/quchip/pull/122))
- `pulse.<n>` counts only pulses, so `vz()`, `delay()` and `barrier()` no
  longer shift later paths. `pulse.<n>.detuning` is the carrier detuning.
  ([#106](https://github.com/quchip/quchip/pull/106),
  [#221](https://github.com/quchip/quchip/pull/221))
- The default approximation still uses `RWA()`. Coupled chips and chips with
  effective terms now issue an `AccuracyWarning` when they contain a
  `Fluxonium` or `EigenbasisDevice` and you omit the approximation. Level
  indices can misidentify near-resonant exchange. Compare with
  `approximation=Exact()` or select `approximation=RWA()` explicitly.
  ([#244](https://github.com/quchip/quchip/pull/244))
- On excitation-conserving chips with more than 64 product states, finite-power
  VNA and output statistics now choose a cutoff `N <= K` by default. They
  compare with `K + 1` when memory permits and report the cutoff used.
  If loss channels prove the vacuum unique, `steadystate()` returns it in
  the compact `N <= 1` space. Pass `options={}` for the product-space solve.
  ([#185](https://github.com/quchip/quchip/pull/185),
  [#205](https://github.com/quchip/quchip/pull/205))
- `analyze_dispersive_readout(chip, qubit, resonator, *, tau, ...)` takes the
  chip in place of `chi`, `kappa`, `kappa_detected` and `n_crit`, and reports
  `chi`, `kappa`, `kappa_detected`, `resonator_frequencies` and
  `nonlinearity` in place of `chi_eff` and `validity`.
  ([#231](https://github.com/quchip/quchip/pull/231))
- Removed:
  - the names that 0.4 deprecated: `thermal_population` → `thermal_occupation`,
    `collapse_flux()` → `jump_rate()`, `side()` → `port()`, `exposure()` →
    `external_port()`, `FieldExposure` and `FieldSide` → `NetworkPort` and
    `ComponentPort`;
  - `Bath` and `Chip(baths=...)`: set each device's `thermal_occupation`;
  - `analyze_cross_resonance()`: use `analyze_cr_susceptibility()` or a
    `PulseGateSet`;
  - `quchip.extensions`: its classes are code in the extensions guide, and
    `CosineEnvelope` is built in;
  - the `register_*` reduction hooks.
  ([#219](https://github.com/quchip/quchip/pull/219),
  [#228](https://github.com/quchip/quchip/pull/228),
  [#229](https://github.com/quchip/quchip/pull/229))
- Use `quchip.check_truncation(result)`. The result methods of that name warn
  and go in 0.6. ([#188](https://github.com/quchip/quchip/pull/188))
- Warnings are shorter and have categories, `AutoChoiceWarning` and
  `AccuracyWarning`. Fit reports read "defined value" and "defined sign".
  ([#164](https://github.com/quchip/quchip/pull/164),
  [#219](https://github.com/quchip/quchip/pull/219),
  [#221](https://github.com/quchip/quchip/pull/221))
- Smaller changes:
  - Space matrices now return read-only NumPy arrays except for traced
    phase-grid extents. Use `jnp.asarray(...)` for JAX.
    ([#227](https://github.com/quchip/quchip/pull/227))
  - Diagonal devices keep their level order under JAX tracing.
    ([#138](https://github.com/quchip/quchip/pull/138))
  - `frame="auto"` ranks only bands with a nonzero net weight.
    ([#141](https://github.com/quchip/quchip/pull/141))
  - Dressed vectors have a real, nonnegative amplitude on their bare state.
    ([#170](https://github.com/quchip/quchip/pull/170))
  - `active_patch()` uses the order of `eliminate_spectators()`.
    ([#183](https://github.com/quchip/quchip/pull/183))
  - `pathways` keys are occupation tuples.
    ([#208](https://github.com/quchip/quchip/pull/208))
  - `DroppedTerm` records report the entry with the largest `|V|²/ΔE`.
    ([#137](https://github.com/quchip/quchip/pull/137))
  - `thermal_occupation=0` keeps a zero-rate absorption channel.
    ([#125](https://github.com/quchip/quchip/pull/125))

#### New features

- `quchip.gateset` calibrates DRAG SX and X gates and echoed cross-resonance
  ZX90 gates with their spectator qubits, and runs circuits with noise.
  `chip.calibrate()` and `chip.run()` keep and use a gate set.
  ([#225](https://github.com/quchip/quchip/pull/225),
  [#242](https://github.com/quchip/quchip/pull/242))
- `to_qutip_qip(pulse_gateset)` returns a processor that runs qutip-qip
  circuits on the chip. The `quchip[qutip-qip]` extra requires Python 3.12
  or later and accepts qutip-qip from 0.5.0.dev0 onward.
  ([#234](https://github.com/quchip/quchip/pull/234))
- `subspace_propagator()` and `subspace_channel()` read a pulse sequence as a
  gate on dressed levels, with its leakage, fidelity and error map.
  `QuantumSequence.propagator()` returns the full propagator.
  ([#207](https://github.com/quchip/quchip/pull/207),
  [#223](https://github.com/quchip/quchip/pull/223),
  [#225](https://github.com/quchip/quchip/pull/225))
- `chip.rotation_amplitude()` gives a first-guess pulse amplitude from
  `Envelope.area()`, also through the signal chain. Pulses take `detuning=`
  and `frame=` to keep calibrated rotation axes, as cross-resonance needs.
  ([#105](https://github.com/quchip/quchip/pull/105),
  [#106](https://github.com/quchip/quchip/pull/106),
  [#207](https://github.com/quchip/quchip/pull/207),
  [#221](https://github.com/quchip/quchip/pull/221))
- Pulse solves evolve in an exact excitation space when quchip can prove one,
  and `ExcitationCutoff(max_total=K)` keeps the states with at most `K`
  excitations. Dressed calculations, `fit_a_dress()`, steady states and VNA
  solve only the sectors they need, and `chip.excitation_structure()` shows
  whether the chip conserves `N`.
  ([#114](https://github.com/quchip/quchip/pull/114),
  [#125](https://github.com/quchip/quchip/pull/125),
  [#180](https://github.com/quchip/quchip/pull/180),
  [#185](https://github.com/quchip/quchip/pull/185),
  [#205](https://github.com/quchip/quchip/pull/205))
- `eliminate_spectators(chip, keep)` reduces a chip one step at a time, and
  `eliminate(..., local=True)` works on a patch around the removed device.
  `eliminate()` removes readouts from shared and two-way feedlines and keeps
  their VNA response, and `pathways()` attributes retained elements to
  virtual states.
  ([#85](https://github.com/quchip/quchip/pull/85),
  [#139](https://github.com/quchip/quchip/pull/139),
  [#140](https://github.com/quchip/quchip/pull/140),
  [#183](https://github.com/quchip/quchip/pull/183),
  [#208](https://github.com/quchip/quchip/pull/208))
- `VNA.sweep(..., when={q: 1})` gives the response conditioned on a qubit
  state, and `VNA.resonances()` returns its poles with their linewidths.
  ([#124](https://github.com/quchip/quchip/pull/124),
  [#208](https://github.com/quchip/quchip/pull/208))
- Results record their frame in `result.frame`, and state reads take
  `frame="lab"`. `TrajectoryResult.records()`, `clicks()` and `run_expect()`
  read QuTiP and dynamiqs trajectories in one layout.
  ([#205](https://github.com/quchip/quchip/pull/205),
  [#207](https://github.com/quchip/quchip/pull/207))
- `fit_a_dress(evaluator="local")` accepts port networks, and fit results
  keep their parameter history. Batches take `max_workers`.
  ([#109](https://github.com/quchip/quchip/pull/109),
  [#168](https://github.com/quchip/quchip/pull/168),
  [#205](https://github.com/quchip/quchip/pull/205))

#### Fixes

- Under `RWA()`, zero and negative carriers drive with the right band and
  amplitude. ([#221](https://github.com/quchip/quchip/pull/221),
  [#224](https://github.com/quchip/quchip/pull/224))
- Reduced chips: `drive_matrix_elements()` follows the retained maps, exact
  steps keep the removed mode's loss in `effective_params`, and outputs that
  would miss a removed readout's response raise.
  ([#150](https://github.com/quchip/quchip/pull/150),
  [#172](https://github.com/quchip/quchip/pull/172),
  [#178](https://github.com/quchip/quchip/pull/178),
  [#211](https://github.com/quchip/quchip/pull/211))
- JAX: reduced chips resolve the same under `jax.jit` as eagerly, traced
  frequencies pass the collapse-frame check, and squared magnitudes have
  exact second derivatives at zero.
  ([#82](https://github.com/quchip/quchip/pull/82),
  [#138](https://github.com/quchip/quchip/pull/138),
  [#238](https://github.com/quchip/quchip/pull/238))
- Cascaded ports keep their Hamiltonian with `dissipation=False` and at small
  rates. ([#179](https://github.com/quchip/quchip/pull/179))
- A generic `Coupling` uses the chip's backend, `active_patch()` keeps the
  timing of the source schedule, `VNA.sweep()` runs models that are static
  only in the lab frame, and dynamiqs `LowRank` solves run.
  ([#155](https://github.com/quchip/quchip/pull/155),
  [#166](https://github.com/quchip/quchip/pull/166),
  [#167](https://github.com/quchip/quchip/pull/167),
  [#239](https://github.com/quchip/quchip/pull/239))
- Memory checks run before large QuTiP solves, also on macOS and Windows, and
  `mesolve` falls back to `matrix_form` when the Liouvillian does not fit.
  ([#82](https://github.com/quchip/quchip/pull/82),
  [#205](https://github.com/quchip/quchip/pull/205),
  [#241](https://github.com/quchip/quchip/pull/241))
- QuTiP samples pulse envelopes to the solver's `rtol`.
  ([#216](https://github.com/quchip/quchip/pull/216))
- Dressed label calculations warn when couplings reach past the levels of a
  truncated device. ([#211](https://github.com/quchip/quchip/pull/211))
- Chips with port networks and most results pickle.
  ([#211](https://github.com/quchip/quchip/pull/211),
  [#216](https://github.com/quchip/quchip/pull/216))

#### Performance

Reported times and memory use depend on the chip and hardware.

- Sector solves: `VNA.output_spectrum()` on 81 states takes 0.07 s
  instead of 86.7 s on QuTiP. A weak-probe `VNA.sweep()` at dimension 64
  takes 10 s instead of 540 s. ([#110](https://github.com/quchip/quchip/pull/110),
  [#205](https://github.com/quchip/quchip/pull/205))
- For two default `Fluxonium` devices, `chip.freq()` peaks below 256 MB.
  The previous dense calculation required an estimated 820 GB.
  ([#107](https://github.com/quchip/quchip/pull/107))
- On dynamiqs, repeating a 20 ns SX propagator on two transmons takes
  0.01 s instead of 0.6 s. On a 576-state chip, a jitted gradient through
  exact elimination and a pulse takes 3.7 s instead of 830 s.
  ([#85](https://github.com/quchip/quchip/pull/85),
  [#235](https://github.com/quchip/quchip/pull/235))
- On QuTiP, a lossy pulse on the 576-state chip takes 145 s instead of 400 s.
  ([#85](https://github.com/quchip/quchip/pull/85))

#### Compatibility

- quchip requires QuTiP 5.3 or later and psutil. The optional dynamiqs
  backend requires dynamiqs 0.3.7 or later and drops the JAX version cap.
  ([#205](https://github.com/quchip/quchip/pull/205),
  [#237](https://github.com/quchip/quchip/pull/237),
  [#241](https://github.com/quchip/quchip/pull/241))
- The `scqubits` extra drops its QuTiP cap. For chip or `HilbertSpace`
  conversion with QuTiP 5.3.1 or later, use scqubits 5.0. Single devices
  still convert with scqubits 4.x.
  ([#245](https://github.com/quchip/quchip/pull/245))
- Custom backends accept `guess` in `steadystate()` and `max_workers` in
  `solve_batch()`, and implement `coherence_response()` for conditional VNA.
  ([#85](https://github.com/quchip/quchip/pull/85),
  [#124](https://github.com/quchip/quchip/pull/124),
  [#205](https://github.com/quchip/quchip/pull/205))

#### Documentation and examples

- The docs separate guides from studies, each with its notebook, and add
  resonance fluorescence and fridge wiring guides.
  ([#164](https://github.com/quchip/quchip/pull/164),
  [#232](https://github.com/quchip/quchip/pull/232))

## [0.4.0] - 2026-09-29 <a id="quchip-0-4-0"></a>

### 0.4 series highlights

The 0.4 series adds continuous-measurement trajectories and extends custom-device
and effective-Hamiltonian workflows:

- Quantum-jump and diffusive trajectories on QuTiP and Dynamiqs, with native
  results, parameter batches, and explicit monitored channels.
- Custom operator names across noise, ports, observables, and elimination,
  plus an ideal two-level `Qubit` model.
- Elimination of retained `EffectiveTerms`, with dressed parameter reports
  and inspectable approximation notes. Dressed analysis follows the chip's
  selected approximation.

### Changes since 0.3.2

[Full comparison: v0.3.2 → v0.4.0](https://github.com/quchip/quchip/compare/v0.3.2...v0.4.0).

#### Changes and migration

- Dressed analysis now follows `chip.approximation`, including frequencies,
  states, Kerr shifts and drive matrix elements. Previously these queries
  silently retained all coupling bands even on an `RWA()` chip. Construct the
  chip with `approximation=Exact()` to recover the previous full-Hamiltonian
  analysis. Dressed queries remain independent of the integration frame.
  Elimination and its χ report follow the same choice; `method="exact"`
  diagonalizes the selected Hamiltonian without restoring discarded bands. ([#71](https://github.com/quchip/quchip/pull/71))
- Solves with `initial_state=None` now use the all-ground-labeled eigenstate of
  the undriven static lab-frame Hamiltonian retained by the solve's
  approximation. The default RWA with ordinary couplings remains a bare
  product. Before the frame transform, a solve using the chip's approximation
  selects the same physical state as `chip.state()` for the all-ground label.
  Retained bands, effective terms, or network Hamiltonian terms that couple
  the vacuum can dress an RWA start. Rotating-frame solves apply `U(tlist[0])†`. Pass `chip.bare_state()`
  explicitly to keep the previous bare start. ([#64](https://github.com/quchip/quchip/pull/64))
- Deterministic Dynamiqs solves default to `Dopri8(rtol=1e-9, atol=1e-11)` instead of the
  native `Tsit5()` (`rtol = atol = 1e-6`), at which pulse-parameter gradients
  could be off by a factor of two. Pass `method` to restore the old integrator. ([#57](https://github.com/quchip/quchip/pull/57))
- VNA S-parameters, finite-power fields, field correlations, and IQ statistics now follow the
  engineering `e^{+jωt}` convention, where `j = −i`, including network phases
  and delays. Remove manual conjugation of VNA outputs; conjugate old complex
  probe and pump amplitudes to reproduce the same physical drive. Internal
  mode observables and authored network parameters keep their physics convention. ([#46](https://github.com/quchip/quchip/pull/46))
- Wiring-derived IQ readouts share the VNA convention for supplied boundary
  means, detector fields, and receiver filtering. Conjugate raw simulation
  fields before supplying them as readout templates. Receiver-filter validation
  now also accepts JAX arrays. ([#46](https://github.com/quchip/quchip/pull/46))
- Truncation diagnostics are now explicit. Remove `check_truncation` and
  `truncation_threshold` from solve calls; use `result.check_truncation()` or
  prepare `with_truncation(problem)` when saving only diagnostics. ([#45](https://github.com/quchip/quchip/pull/45))
- Omitted stochastic storage uses native defaults. Put native call keywords
  in `run_args` and integrator options in `options`. For stochastic Dynamiqs
  calls, `options` holds native solver keywords; `method` and `gradient` go
  in `run_args`. See the
  [backend options](https://docs.quchip.org/guides/choosing-a-backend.html#native-stochastic-trajectories). ([#45](https://github.com/quchip/quchip/pull/45))

#### New features

- Added native quantum-jump trajectories (`mcsolve` on QuTiP, `jssesolve` on
  Dynamiqs), diffusive stochastic Schrödinger equations (`ssesolve` /
  `dssesolve`), and diffusive stochastic master equations (`smesolve` /
  `dsmesolve`). Supports parameter batches, native results, and explicit
  monitored-channel selection. See the
  [solver and storage guide](https://docs.quchip.org/guides/choosing-a-backend.html#native-stochastic-trajectories). ([#45](https://github.com/quchip/quchip/pull/45))
- Added the ideal two-level `Qubit` model. ([#45](https://github.com/quchip/quchip/pull/45))
- Custom devices can use declared operator names for ports and observables,
  and existing lowering, raising and number hooks for T1/T2 channels.
  Elimination supports non-capacitive mediated exchange, derives decay
  summaries from declared channels, and accepts custom harmonic Fock boundaries. ([#58](https://github.com/quchip/quchip/pull/58))
- `eliminate()` accepts the label of an `EffectiveTerms` contribution. With
  `method="exact"` it diagonalizes those terms together with the local
  Hamiltonians of their devices, keeps every device and edge authored, and
  retains the level shifts as a correction, so dressed queries on the reduced
  chip return the source spectrum. `effective_params` reports each device's
  dressed transition, Lamb shift, anharmonicity and cross-Kerr shifts.
  `Chip` rejects effective-term labels that collide with device or coupling labels. ([#69](https://github.com/quchip/quchip/pull/69))
- `EffectiveTerms` carry producer `notes`. `Chip.physics_notes()` lists each
  contribution under `effective:<label>` with its support, assembly rule,
  channels and notes, and `describe()` lists them. Device and coupling
  eliminations record their approximations on the retained terms, including
  the notes of earlier contributions they absorb. Serialized effective terms
  include `notes` when present; payloads without them still load.
  `Resonator.physics_notes()` states its harmonic approximation once. ([#69](https://github.com/quchip/quchip/pull/69))
- `fit_a_dress` summaries mark targets whose error exceeds 1% of the target. ([#57](https://github.com/quchip/quchip/pull/57))

#### Fixes

- `from_scqubits` and `to_scqubits` now convert energies between scqubits'
  global unit, `scqubits.get_units()`, and GHz. Previously they assumed GHz, so
  objects built after `scqubits.set_units("MHz")`, such as Quantum Metal's LOM
  composites, imported 1000 times too large. ([#72](https://github.com/quchip/quchip/pull/72))
- Per-call backend overrides no longer re-project QuTiP `Qobj` or dynamiqs
  `QArray` initial states returned by `chip.state()`, `chip.bare_state()`, or
  `chip.superposition()` in `simulate()` or `simulate_batch()`. Hand-built
  foreign-backend states now also use resolved solver coordinates. NumPy/JAX
  arrays and symbolic or callable states remain authored-space kets. ([#63](https://github.com/quchip/quchip/pull/63))
- `effective_hamiltonian` and `effective_hamiltonian_between_states` index the
  resolved product basis, so eigen-projected charge-basis devices no longer
  raise a singular-Gram-matrix error. Traced dressed states and `describe()`
  report the same retained dimensions. ([#50](https://github.com/quchip/quchip/pull/50))
- Collective and other multi-device collapse channels are now checked for a
  single removable frame phase. Unequal device frames raise before solving
  instead of silently retaining a static jump operator. ([#50](https://github.com/quchip/quchip/pull/50))
- Retained effective terms enter the dressed-analysis cache key; a chip
  resolved before a coupling elimination no longer reports bare energies. ([#57](https://github.com/quchip/quchip/pull/57))
- Preserve shifted square-pulse endpoints when floating-point subtraction
  rounds the local time past the pulse duration. ([#46](https://github.com/quchip/quchip/pull/46))
- The hybridization warning has fixed text and is shown once per call site. ([#57](https://github.com/quchip/quchip/pull/57))

#### Compatibility

- The dynamiqs backend targets dynamiqs 0.3.6, whose qarray rewrite broke the
  previous import. The `dynamiqs` extra requires dynamiqs 0.3.6 or newer and
  caps jax below 0.11.1 until a dynamiqs release includes dynamiqs/dynamiqs#1145.
  Stochastic Dynamiqs `options` are passed as native solver keywords:
  `save_states`, `cartesian_batching` and `save_extra`, plus `t0` and
  `nmaxclick` for `jssesolve`. ([#59](https://github.com/quchip/quchip/pull/59))

#### Documentation and examples

- Added an NV-centre guide modelling a spin-1 defect and its ¹⁴N nucleus through
  field-dependent resonances, pulsed ODMR, and Ramsey fringes.
  ([#66](https://github.com/quchip/quchip/pull/66))
- Added a continuous-measurement guide for stochastic trajectories.
  ([#45](https://github.com/quchip/quchip/pull/45))
- Clarified that `Capacitive` authors `g n_a n_b` on charge and phase-grid endpoints;
  `PortNetwork.filter` leaves Purcell decay unchanged. ([#57](https://github.com/quchip/quchip/pull/57))

#### Development

- The contributor workflow starts PRs as drafts. Marking a PR ready for
  review runs validation; later pushes rerun it. Documentation, workflow changes and version-only
  release metadata use lightweight checks. ([#73](https://github.com/quchip/quchip/pull/73))
- Historical release notes are consolidated in this changelog. Tagged
  releases extract their notes from the matching dated section. ([#68](https://github.com/quchip/quchip/pull/68))

## [0.3.2] - 2026-09-10 <a id="quchip-0-3-2"></a>

Changes since [v0.3.1](https://github.com/quchip/quchip/compare/v0.3.1...v0.3.2).

### Network noise API

- Passive network components now use `thermal_occupation`; replace previous
  `occupation` and `loss_occupation` arguments and saved parameter keys.
- Amplifiers require explicit `added_noise`. Temperature, noise-figure, and
  `noise_frequency` constructor arguments have been removed; convert these
  inputs to noise quanta before declaring components. See the
  [network-noise migration guidance](docs/cookbook.md#define-network-noise).

### API documentation

- Added parameter options, defaults, units, `None` behavior, result shapes,
  and physics references across public constructors and methods.
- Reuse inherited backend contracts and suppress empty type-only parameter
  tables. A coverage check detects missing descriptions and stale names.
- Serve README images from the documentation site for consistent rendering.

### Development and releases

- PR fast and pre-merge test selections cover the suite without repeating the
  fast tests on Python 3.11. Merges require checks against current `main`.
- Remove post-merge test reruns, make benchmarks manual, and fail change
  classification when Git cannot read the compared revisions.
- Tagged releases verify package metadata and release notes, publish to PyPI,
  and create the corresponding GitHub Release after publication.

## [0.3.1] - 2026-09-08 <a id="quchip-0-3-1"></a>

Changes since [v0.3.0](https://github.com/quchip/quchip/compare/v0.3.0...v0.3.1).

### Measurements and fridge noise

- `VNA.measure()` captures the driven steady-state response, internal mode amplitudes and photon numbers, and output noise spectra. Receiver bandwidth, integration time, calibration and repeated IQ sampling reuse those results without another physical solve.
- Fridge noise propagates through declared attenuators, isolators, circulators, filters and amplifiers. Measurements report output noise density and contributions by source, including cross-output IQ covariance.
- `result.measure()` samples saved quantum states after either Schrödinger or master-equation evolution. Joint measurements preserve correlations and support assignment errors and calibrated conditional IQ distributions.
- `result.iq_readout()` uses captured downstream wiring; `IQReadout.from_wiring()` uses a supplied wired model. Both transform supplied conditional coherent fields and accumulate receiver noise without requiring a readout pulse. These detector models do not infer IQ signals from qubit populations or add measurement backaction to the simulated evolution.

### Documentation

- Added section navigation and aligned page titles across headings, sidebars and the README.
- Extended the fridge guide with steady-state versus sampled resonator responses and Rabi counts and IQ using the same wiring.
- Moved the Purcell calculation into Focused studies, retaining its existing URL.
- Shortened the cookbook to practical API choices and common pitfalls; example-authoring guidance now lives under Contribute.

### Public names and compatibility

Public names now distinguish bath occupation, jump rates and network ports:

| Previous name | Preferred name |
|---|---|
| `thermal_population` | `thermal_occupation` |
| `result.collapse_flux(...)` | `result.jump_rate(...)` |
| `component.side(...)`, `block.side(...)` | `component.port(...)`, `block.port(...)` |
| `network.exposure(...)`, `network.exposures` | `network.external_port(...)`, `network.external_ports` |
| `FieldExposure`, `FieldSide` | `NetworkPort`, `ComponentPort` |

The previous names remain compatibility aliases through 0.4 and are scheduled
for removal in 0.5. Old thermal constructor arguments, parameter bindings,
noise configurations and saved device dictionaries are accepted. Parameter
discovery and new serialized dictionaries use `thermal_occupation` only;
supplying both spellings in one update raises an error. The value is the bath's
mean occupation, not an initial qubit population. Jump rates include absorption
and dephasing channels and are not generally emitted photon fluxes.

The new measurement results are named `StateMeasurement` and `StateSamples`
for saved quantum states, and `VNAMeasurement`, `VNAMeasurementStatistics` and
`VNAMeasurementSamples` for VNA calculations. `result.measure(...)` and
`VNA.measure(...)` keep their existing call syntax. `fit_a_dress` is unchanged.

## [0.3.0] - 2026-09-06 <a id="quchip-0-3-0"></a>

### Fixes

- Fixed solver selection so density-matrix initial states use `mesolve` even without collapse terms. QuTiP and dynamiqs now reject a density matrix passed explicitly to `sesolve`.
- QuTiP no longer selects `method="diag"` automatically when the resolved SLH Hamiltonian contains network-generated static terms, avoiding diagonal-propagator failures for cascaded degenerate modes. Solver failure messages now include the underlying exception details.
- Replaced the local eigensolver's custom VJP with a custom JVP. `jax.jacfwd` and `jax.hessian` now work through traced device parameters, while `jax.grad` is unchanged; exact degeneracies mask the eigenvector connection to zero, and second derivatives through a degeneracy remain undefined.
- Automatic QuTiP `method="diag"` now covers open systems up to Hilbert dimension 32 (Liouvillian dimension 1024), up from 12. It made a static 20-dimensional transmon-resonator chip 100× faster than adaptive stepping.

### Network and state diagnostics

- `chip.state()` now warns when the requested label's assignment overlap is below `0.9` and points to `chip.bare_state()` for the product state. Degenerate cascaded modes can dress into superpositions and weaken the product-state assignment.
- `PHYSICS.md` now states the multi-port Lamb-shift convention: `phase_shift(phase=2π f τ)` gives `+γ sin φ`, matching Kockum et al. It also states that the SLH core is Markovian: `delay()` shifts reference planes and is not retardation.
- `Port` now documents that `rate` and `external_quality_factor` remain constant within each solve. Shaped emission uses an explicit buffer or coupler device with a static `Port` and a modulated Hamiltonian coupling.
- Added `SimulationResult.collapse_channels`, `collapse_flux()`, and `collapse_integral()` for resolved per-channel jump rates and cumulative expected jump counts. Batch results provide the same methods with `reduce=`; an exposed plane's `raw_photon_flux` matches its collapse flux only for vacuum input.

### Frames

- Added opt-in `frame="auto"`, which chooses per-device frame frequencies from retained couplings and delivered scheduled signals. Drive tones include control gain, attenuation, delay, and crosstalk; coherent-input tones include network scattering and the `2π` conversion to ordinary GHz. Frequencies, pins, clusters, and residual oscillations are available through `resolved_frame.plan`, `chip.describe()`, and `sequence.describe()`.
- `QuantumSequence.build_problem()`, `build_solve_problem()`, and `prepare_solve_problem_context()` now accept `frame=`. Entry-axis batches resolve `"auto"` at each point and use per-point problems when the selected frames differ. Stationary VNA and steady-state analyses retain their existing errors for incompatible tones or dynamic Hamiltonians; chips still default to `"lab"`, and `"rotating"` is unchanged.

### Input-output architecture

- Added an immutable, input-free scalar-S SLH normal form to every resolved engine snapshot. With no ports, ordinary closed/open-system quchip workflows retain their existing behavior.
- Added public `series_product`, `concatenate`, and `feedback_reduce` helpers in `quchip.engine` for textbook composition of resolved SLH triples.
- Added `PortNetwork` for symbolic series composition, named exposures, convenient scalar scattering, and unitary vacuum dilation of attenuation. Two-sided reference sections use `network.delay(...)`; their sweepable, differentiable duration lives at `network.component.<label>.duration`, outside the Markovian `S`, `L`, and `H`. The engine applies their reference-plane factors, so backends no longer apply reference-plane phases. `network.filter(...)` adds passive two-sided reference sections with sweepable, differentiable transfer parameters; continuous-wave response uses `H(f)` exactly, while transients use its narrowband carrier value. `network.amplifier(...)` adds phase-preserving output-line gain with sweepable, differentiable input-referred added noise.
- `VNA(chip)` selects every external plane, while `VNA(chip, ports=...)` selects a subset. Each sweep returns the complete small-signal matrix as `result.matrix`; `result.s(output, input)` selects one entry. Backends solve all input columns from one factorization per frequency. Ordinary chip-parameter `Sweep` axes are accepted beside pump axes and rebind the chip at each point.
- `VNA.sweep()` now also reports the phase-conjugating small-signal matrix `T` as `result.conjugate_matrix`, with the same `[..., output, input]` layout as `result.matrix`; `result.t(output, input)` selects one entry. Around a phase-sensitive operating point, `delta <b_out> = S delta beta + T conj(delta beta)`. The stationary route obtains both matrices from one shifted-Liouvillian factorization, while the passive-linear route returns zero for `T`.
- Added `vna.finite_power(...)`, which solves the stationary Liouvillian for a finite coherent probe and returns a `MeanFieldResponseResult` containing `<b_out>`, `<b_out>/beta`, and the broadcast incident field at every selected plane.
- `PortNetwork.cascade(*items)` accepts variadic chains of ports, single-channel components, and explicit field terminals; `PortNetwork.expose(...)` accepts ports or components as shorthand for their sole or signal terminals. VNA pump tones own their frequency and amplitude axes through `pump.vary(...)`, with `name=` setting the result axis name; `vna.zip(...)` pairs axes point by point.
- Added physical connector sides through `port.side` and `component.side(k)`, bidirectional cabling through `PortNetwork.link(...)`, side exposures through `PortNetwork.expose(..., at=...)`, and ideal `PortNetwork.circulator(...)` and `PortNetwork.isolator(...)` components. `PortNetwork.attenuator(...)` is two-sided and reciprocal, with two hidden vacuum channels.
- `PortNetwork` now compiles instantaneous feedback loops inside the Markov core. It reduces each connection cycle with the scalar Gough–James feedback rule, including loop gain in `S`, `L`, structural reachability, and the generated series/feedback Hamiltonian; closing the same connections in turn with `feedback_reduce` gives the same resolved triple. Reference sections cannot lie inside a loop. Concrete singular loops raise, while traced JAX scattering produces non-finite values at the singular point.
- Added external-plane input scheduling through `network.expose(...).input`; coherent amplitudes are in `sqrt(photons/ns)` and are not stored on `ResolvedSLH`.
- Added complete transient field traces through `result.output(plane)`, with complex amplitude, arbitrary post-solve quadratures, normally ordered photon flux, and the Markov-boundary values before outbound reference sections derived from the same `b_out = S b_in + L` model. `VNA.sweep()` remains small signal, while `VNA.finite_power()` reports the stationary mean field.
- Renamed the `OutputSpectrumResult` fields to distinguish `total_fluctuation_spectrum` from `signal_fluctuation_spectrum` and `added_noise_spectrum`, and to mark `signal_photon_flux`, `signal_coherent_flux`, and `signal_incoherent_flux` as signal-only fluxes. Added amplifier noise remains a spectral density because converting it to flux requires a detection bandwidth; `total_flux` was removed.
- `beam_splitter` now uses the directional convention `[[sqrt(eta), sqrt(1-eta)], [-sqrt(1-eta), sqrt(eta)]]`; directional splitters and 90-degree hybrids have no physical sides, so `component.side(...)` points callers to terminals or `cascade()`.
- `PortNetwork.to_dict()` now records every built-in component by factory `kind` and `parameters`, and `PortNetwork.from_dict()` rebuilds it through that factory. Generic `component(...)` entries retain their terminals and scattering matrix; unknown kinds raise `TypeError`.
- Added `PortNetwork.restrict(ports)`, which copies the independent field-graph components reached from selected ports, including their connections, exposures, tracked parameters, filter callables, and boundary scattering. `Chip.partition()` now carries separable field lines into their device-group sub-chips; if a field graph spans groups, contains components unreachable from any one group's ports, or has boundary scattering that mixes groups, it keeps one joint solve and records why in `partition.notes`. This includes a passive swap between otherwise independent ports.
- Added reusable network blocks through `host.include(template, prefix=...)`. A portless template without boundary scattering can be copied repeatedly under distinct label prefixes; its exposures become interfaces reached through `block.side()`, `block.input()`, or `block.output()`, and copied parameters use paths such as `network.component.<prefix>/<label>.<name>`. Exposure membership checks are now direction-aware, so one side's input and output may belong to different asymmetric planes.

### Visualization

- Added `plot_port_network(...)` for field-network schematics and `plot_sparameters(...)` for magnitude, dB-and-phase, and complex-plane views of small-signal scattering results.

### Resolved analysis and transformations

- Added `EngineResult.dress(at_time=...)`. Static snapshots may omit the time; dynamic snapshots require it and return an instantaneous eigensystem rather than a Floquet spectrum. `Chip.dress()` keeps its exact intrinsic lab-static meaning.
- Partition connectivity now records resolved multi-device support, including Hamiltonian terms generated by SLH cascade composition. Passive scattering alone does not connect independent devices, and field-reference-plane requests safely use the joint solve.
- `eliminate()` can transform default ports on a linear resonator into an effective lowering channel on one unprojected Fock-space survivor while preserving the attached network and exposure. Custom or collective ports, active cascades, projected bases, and multi-survivor field reductions raise rather than dropping or double-counting field physics.

### Current scope

- Scattering is scalar and instantaneous in 0.3; operator-valued scattering, time-dependent collapse channels, Floquet dressing, and thermal input fields remain outside this release. Static composition of several quantum-port couplings requires a shared rotating-frame frequency.

### Breaking changes and migration

- Labels are immutable; create a replacement component to rename one. Replace `device.dressed_freq` and chip-bound `device.drive_freq` with `chip.freq(device)`.
- Local state indices, populations, and Pauli operators use isolated energy levels; excited-state Z is −1.
- Replace `population_array()` / `overlap_array()` with `population()` / `overlap()` (NumPy on QuTiP, JAX on dynamiqs).
- Set `states="all"`, `"final"`, or `"none"` instead of native storage options. For the old nearest-time behavior, pass `method="nearest"` to `state_at()` / `dm_at()`; the default is now `"exact"`.
- `chip.parameters` includes unset optional fields as `None`. Skip them before numerical conversion; unchanged rebinding still works.
- Replace deprecated fitting arguments `coupling_targets`, `observable_targets`, and `fit_parameters` with `constraints`, `vary`, and `start`. Fitting defaults to `evaluator="full"`; choose `"local"` explicitly.
- Replace reduction metadata key `"folded_into"` with `"coupling"`. Keep the returned chip's effective terms; parameter summaries no longer reconstruct the reduction.
- Custom signal transforms use `parameter()` / `setting()` instead of `_parameter_names`; custom reductions implement `retained_hamiltonian(ctx)` and `embedding(ctx)`. See [extensions](docs/extensions.md).
- Saved models require `format_version: 1`; recreate older models from Python declarations.

## [0.2.1] - 2026-08-28

### Fixed

- `ControlEquipment.set_crosstalk_matrix()` now accepts nested Python lists and preserves JAX tracers when stacking their rows.
- Sequence parameter rebinding preserves traced array leaves when rebuilding engine records, keeping `QuantumSequence.with_params()` differentiable through dynamiqs solves.

### Documentation

- Added a post-talk guide that follows the SQA 2026 presentation from dressed statics and pulse-level dynamics through model reduction and differentiation using public APIs.
- Added three executed notebooks covering a bus-mediated avoided crossing with an RWA audit, active-patch reduction with a forward comparison, and pulse-gradient checks against central finite differences.

### Inverse design

- `fit_a_dress(desired)` treats component values as numerical dressed targets and accepts additional `constraints=`, an explicit `vary=` allowlist, and `start=` overrides.
- Fit results now report target sources, bare-parameter seed and sign choices, bounds, final Jacobian rank, condition number, and weak parameter directions through structured fields and `fit.summary()`.

### Analysis

- Added `chip.kerr_matrix()`, returning a frozen, labeled, differentiable matrix of dressed self-Kerr and full-pull cross-Kerr coefficients in chip device order.
- Devices with fewer than three resolved levels report `NaN` only on the self-Kerr diagonal; their defined pairwise cross-Kerr entries remain available.
- `FluxTunableTransmon.flux_bias` is now a bindable, sweepable chip parameter. A flux-only rebind preserves the SQUID calibration and retunes the local Hamiltonian; supplying `freq` and `flux_bias` together defines a new anchor.

### Deprecated

- `fit_a_dress()` keyword arguments `coupling_targets=`, `observable_targets=`, and `fit_parameters=` retain their 0.2.x seed-chip behavior but now emit `DeprecationWarning`. Use the desired-chip API with `constraints=`, `vary=`, and `start=`; the compatibility keywords will be removed in 0.3.0.

## [0.2.0] - 2026-08-14

### Highlights

- Inspect authored and solver-resolved physics as backend-neutral symbolic expressions without first evaluating a numerical matrix.
- Choose explicit Fock, charge, phase-grid, or custom local spaces, with native or energy-eigenstate solver bases.
- Extend every part of the model, from custom devices to classical signal transforms, through tested public contracts.

### Physics and modelling

- Added `PhysicsExpr` for symbolic parameters, matrices, time-dependent scalars, labels, and opaque JAX callables. Expressions support semantic display, immutable parameter rebinding, and explicit numerical evaluation through `.matrix()`. [#4]
- Added `LocalSpace`, `FockSpace`, `ChargeSpace`, `PhaseGridSpace`, and `CustomSpace`. A chip or individual device can use its authored native basis or project into a retained local energy basis with `projection_levels`. [#6]
- Basis resolution now transforms Hamiltonians, couplings, drives, pumps, states, observables, collapse operators, frames, and RWA bands through one engine-owned boundary. Native solving remains the default. [#6]
- Added distinct inspection paths: `unresolved_hamiltonian()` preserves authored static physics, while `hamiltonian()` reports the canonical result after basis, frame, and RWA resolution. Sequence Hamiltonians also include scheduled drives. [#6]
- Added declarative surfaces for custom devices, couplings, component-owned time dependence, drives, envelopes, scalar time coefficients, dissipation, local spaces, classical signal transforms, and scqubits mappings. Installed references exercise each supported path. [#10]
- Drives now map complete delivered analytic signals to quantum Hamiltonians through `hamiltonian(target, signal)`. Envelopes define local pulse shapes, while scheduling and `ControlEquipment` own carrier, phase, gain, delay, filtering, and crosstalk. [#10]
- Added isolated and dressed transition queries through `device.transition_frequency(...)` and `chip.transition_frequency(...)`; `chip.freq(target)` remains the concise dressed `0 -> 1` query. [#10]

### Engine and performance

- Replaced the previous Hamiltonian containers with the frozen `EngineResult`, `SolveProblem`, and `SolveBatch` contracts shared by QuTiP and dynamiqs. [#4]
- Preserved sparse canonical operators through assembly, compiled native batches once, avoided unnecessary result densification, and selected compact dynamiqs storage. [#6]
- Reused resolved engine assembly and chip snapshots when their physics inputs are unchanged, including the common state-preparation and sequence-build path. [#8]
- Added reproducible QuTiP and dynamiqs benchmark CI with separate cold-build, repeated-build, first-solve, and warm-solve measurements, physics-parity checks, environment receipts, and raw samples. Timing changes remain informational. [#7]

### Developer tooling and CI

- Added per-Python CI constraint files and a weekly unconstrained dependency canary. Published package metadata remains unpinned. [#3]
- Added a format-aware prose audit for Python docstrings, Markdown, and rendered HTML. It reports recognizable patterns and coverage without guessing authorship. [#9]
- Added a pull-request template covering verification, documentation, paired notebooks, `PHYSICS.md`, and AI-assistance disclosure. [#9]
- Declarative constructors now expose required fields, defaults, and positional or keyword-only arguments to third-party type checkers through PEP 681 metadata, without generated stubs. [#10]

### Documentation

- Updated the README, physics reference, cookbook, API docstrings, documentation home, and executed hello-chip example for symbolic inspection, local spaces, basis projection, and authored versus resolved Hamiltonians. [#9]
- Kept the hello-chip plots unchanged after clean execution, receipt checks, strict Jupytext pairing, and image comparison. [#9]

### Breaking changes and migration

0.2.0 intentionally breaks compatibility with 0.1.x. The removed APIs below have no compatibility aliases, and the 0.2.0 loader rejects serialized chip payloads produced by 0.1.x. Rebuild those models in code and serialize them again with 0.2.0.

- Replace `HamiltonianDescription` with `EngineResult`, `build_hamiltonian_description()` with `build_engine_result()`, and `SolveProblem.hamiltonian` with `SolveProblem.engine_result`.
- Replace `ProblemBatch` and `BatchedHamiltonianDescription` with `SolveBatch` and the `QuantumSequence` batch APIs.
- `CircuitDevice` is no longer public. Custom devices should declare an explicit `LocalSpace` through `BaseDevice` or `FockDevice`, as appropriate; built-in charge-basis and phase-grid devices use the same boundary.
- Declarative methods receive the symbolic parameter namespace `p`. Custom models use `local_hamiltonian(op, p)`, `interaction(a, b, p)`, and `time_terms(...)` returning `TimeDependentTerm` values.
- Replace Boolean and per-component `rwa=` arguments with the chip-level `approximation=RWA()` or `approximation=Exact()` strategy. `RWA(keep_bands=...)` supports an explicit structural band selection.
- Replace `DriveChannel`, `DriveModulation`, and `DriveSignalSpec` with drive methods: implement `hamiltonian(target, signal)` and override `signal(pulse, target)` only when needed. The delivered signal exposes physical `signal.i` and `signal.q` quadratures after the classical signal chain.
- Replace `EnvelopeShape` with `Envelope`. Custom envelopes implement `value(local_time)`; pulse timing, global phase, and carrier frequency belong to scheduling. In particular, move `Square.phase` to `QuantumSequence.schedule(..., phase=...)`.
- Replace `Modulation` with component `time_terms(...)` returning `TimeDependentTerm` values and a `TimeCoefficient`, such as `CosineCoefficient`.
- Replace `NoiseChannel` with `dissipation(...)` returning `CollapseChannel` values containing unscaled operators and rates in inverse nanoseconds.
- `BaseDrive` and `SignalTransform` are no longer top-level exports. Import them from `quchip.control`; extension authors should normally start from `DeviceDrive` or `CouplingDrive`.
- Use `chip.unresolved_hamiltonian()` when authored lab-frame physics is required. `chip.hamiltonian()` now returns the resolved basis/frame/RWA view used by the engine.
- Required CI currently constrains `qutip<5.3.1` because scqubits 4.3.1 and earlier cannot consume the SciPy sparse arrays returned by qutip 5.3.1. This is a CI compatibility constraint, not a package dependency pin. [#3]

## [0.1.1] - 2026-07-21

### Added

- Added the executed [Hello, drive and readout] example, its reader-facing walkthrough, and a cookbook for executable quchip studies. [#1]
- Added `CITATION.cff` with the accompanying paper as the preferred citation.
- Published the API and physics documentation at [docs.quchip.org].

### Fixed

- Heterogeneous QuTiP problem lists now use the loky process pool while preserving input order. [#2]
- Aligned the physics reference with the implementation and widened one physics-sentinel symmetry bound to a platform-independent solver-accuracy floor.

### Packaging and infrastructure

- Added PyPI trusted publishing for version tags, project links, Python 3.11/3.12 pull-request checks, and scheduled full-suite CI.
- Served README figures from quchip.org so they render consistently on GitHub and PyPI.

## [0.1.0] - 2026-07-19

- Initial public release of the open-source Python toolkit for modelling superconducting quantum chips.
- Included device, coupling, control, frame, RWA, dissipation, transformation, sweep, visualization, and inverse-design APIs; QuTiP and dynamiqs backends; and JAX-compatible differentiation paths.
- Published the README, contribution guide, code of conduct, physics reference, and test suite.

[0.3.2]: https://github.com/quchip/quchip/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/quchip/quchip/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/quchip/quchip/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/quchip/quchip/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/quchip/quchip/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/quchip/quchip/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/quchip/quchip/tree/v0.1.0
[#1]: https://github.com/quchip/quchip/pull/1
[#2]: https://github.com/quchip/quchip/pull/2
[#3]: https://github.com/quchip/quchip/pull/3
[#4]: https://github.com/quchip/quchip/pull/4
[#6]: https://github.com/quchip/quchip/pull/6
[#7]: https://github.com/quchip/quchip/pull/7
[#8]: https://github.com/quchip/quchip/pull/8
[#9]: https://github.com/quchip/quchip/pull/9
[#10]: https://github.com/quchip/quchip/pull/10
[Hello, drive and readout]: https://docs.quchip.org/examples/hello-chip.html
[docs.quchip.org]: https://docs.quchip.org
