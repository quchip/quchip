# Changelog

This file records notable user-visible changes to quchip.

## [0.6.1] - 2026-12-23 <a id="quchip-0-6-1"></a>

### 0.6 series highlights

- Define a chip, calculate dressed spectra, reduce a model and fit bare
  parameters without installing a solver. The same array kernel builds
  the Hamiltonian for both QuTiP and dynamiqs.
- Export a state, operator or Hamiltonian to either solver with
  `.to_backend()`. The conversion preserves subsystem dimensions.
- Recheck native-basis gates, rotating-frame loss channels and flux drives
  on eliminated couplers. Corrections in these calculations can change
  predictions made with 0.5.x.

### Changes since 0.6.0

[Full comparison with 0.6.0](https://github.com/quchip/quchip/compare/v0.6.0...v0.6.1)
· [Upgrade guide from 0.5.x](docs/get-started/upgrade.md)

#### Compatibility

- The `dynamics` extra, and each extra that includes it, now requires
  `qutip>=5.3,<5.4`. On Python 3.12 or newer, a fresh install of 0.6.0
  takes QuTiP 5.4.0, which changed solver internals that quchip extends.
  Some QuTiP solves with loss then raise an error, such as a T1 decay on a
  small chip or a pulse on a chip with 48 or more states. To keep 0.6.0 or
  0.5.x, install it together with `"qutip<5.4"`. On Python 3.15, pip must
  build QuTiP 5.3 from source, since it has no wheel there.
  ([#288](https://github.com/quchip/quchip/pull/288))

#### Development

- The docs build generates the dark figures. The repository no longer holds
  them or the figure PDFs that no page links.
  ([#253](https://github.com/quchip/quchip/pull/253))

## [0.6.0] - 2026-12-16 <a id="quchip-0-6-0"></a>

### 0.6 series highlights

- Define a chip, calculate dressed spectra, reduce a model and fit bare
  parameters without installing a solver. The same array kernel builds
  the Hamiltonian for both QuTiP and dynamiqs.
- Export a state, operator or Hamiltonian to either solver with
  `.to_backend()`. The conversion preserves subsystem dimensions.
- Recheck native-basis gates, rotating-frame loss channels and flux drives
  on eliminated couplers. Corrections in these calculations can change
  predictions made with 0.5.x.

### Changes since 0.5.1

[Full comparison with 0.5.1](https://github.com/quchip/quchip/compare/v0.5.1...v0.6.0)
· [Upgrade guide and import replacements](docs/get-started/upgrade.md)

#### Changes and migration

- **Installation.** The core no longer installs QuTiP, loky or Matplotlib.
  For pulses and plots on QuTiP, install `"quchip[dynamics,viz]"`. For
  gradients through a solve, install `"quchip[dynamiqs]"`. The `all`
  extra includes scqubits and omits qutip-qip. For qutip-qip, use a
  compatible build on Python 3.12 or newer. See the
  [installation options](docs/get-started/installation.md).
  ([#260](https://github.com/quchip/quchip/pull/260))
- **Operators and states.** Numerical device operators and the states from
  `chip.state()` and `chip.bare_state()` now use quchip arrays on both
  backends. Use `x.to_array()` to read entries and `x.to_backend(name)`
  for solver libraries. Use `@` for matrix products and
  `bk.tensor(a, b)` for tensor products in a numerical coupling callback.
  Only the `interaction(a, b, bk)` form receives the array kernel.
  A solve still returns states in its backend's format.
  ([#258](https://github.com/quchip/quchip/pull/258),
  [#266](https://github.com/quchip/quchip/pull/266))
- **State labels.** Check warnings on conditional frequencies, energies,
  pulls and static ZZ near hybridization. A small change in the model can
  change which eigenstate carries a label. Inspect the overlaps before
  comparing a sweep across an avoided crossing. Each point uses its own
  assignment. At a degeneracy, compare the subspace. The phase convention
  for nearly tied components can change signs in drive and loss matrices.
  ([#270](https://github.com/quchip/quchip/pull/270))
- **Frames and loss.** A jump with several rotating frequencies, such as
  a two-level bit flip, could previously stay fixed as the frame rotated.
  An incompatible explicit frame now raises an error. Use `frame="lab"`
  to keep all components. With reliable references and no frame set, a
  time-domain solve tries the rotating, automatic and lab frames in order.
  Set a common carrier explicitly for a static connection. Inspect
  `result.frame` before comparing stored states across versions.
  ([#266](https://github.com/quchip/quchip/pull/266))
- **Gates.** Recompute native-basis propagators and recalibrate pulse
  gates. The propagator now applies the energy-basis frame at both
  endpoints. Gate simulations and qutip-qip circuits transform dressed
  register states and coherences into the solver basis. Changing an
  excitation cutoff during parallel gates preserves the input amplitudes.
  ([#266](https://github.com/quchip/quchip/pull/266))
- **Fidelity.** quchip now rejects invalid circuit inputs and targets
  that could give a fidelity above one. For states, supply a unit ket or
  a physical density matrix of trace one. For gates, supply a unitary
  target. Leakage still lowers the score. Mixed-state fidelity
  gradients now handle repeated positive eigenvalues.
  ([#283](https://github.com/quchip/quchip/pull/283))
- **Extensions.** Prefer imports from `quchip`. Dynamics and reductions
  moved to `quchip.dynamics` and `quchip.transformations`. Numerical
  operator construction moved from the backend to `quchip.algebra`.
  Update [extension imports](docs/get-started/upgrade.md#move-extension-imports)
  and [custom solver backends](docs/get-started/upgrade.md#custom-solver-backends).
  ([#259](https://github.com/quchip/quchip/pull/259),
  [#263](https://github.com/quchip/quchip/pull/263))
- **Removed helpers.** Read the pull and ZZ with
  `chip.dispersive_shift()` and `chip.static_zz()`. Use `VNA.sweep()`
  for conditional reflection. Replace `expect_values()` with `expect()`
  and use `quchip.check_truncation(result, threshold=...)`. Plot energies,
  eigenvectors, saved states and complex scattering data directly. See the
  [replacements for removed calls](docs/get-started/upgrade.md#replace-removed-calls).
  ([#261](https://github.com/quchip/quchip/pull/261))

#### New features

- `x.to_backend("qutip")` and `x.to_backend("dynamiqs")` export a state
  or operator. `chip.hamiltonian().to_backend("qutip")` gives the
  Hamiltonian divided by Planck's constant in GHz. Supply `t=` in ns
  to evaluate a time-dependent Hamiltonian. See
  [backends and solvers](docs/reference/backends-and-solvers.md).
  ([#272](https://github.com/quchip/quchip/pull/272))
- `GateCalibration.fit_duration` records the fitted interval in ns,
  including padding and delayed fields. Preserve it when rebuilding a
  report. If it is unknown, recalibrate before reading `.channel`.
  ([#272](https://github.com/quchip/quchip/pull/272))
- Under `Exact()`, pass `check_cold=True` to `steadystate()`,
  `steadystate_batch()` or a stationary Liouvillian `VNA.sweep()` to
  check the undriven cold reference. The diagnostic warns below 99%
  dressed ground population. It adds no solve by default.
  ([#271](https://github.com/quchip/quchip/pull/271),
  [#272](https://github.com/quchip/quchip/pull/272))

#### Fixes

- QuTiP preserves small Hamiltonian and jump terms during conversion.
  An ill-conditioned decay eigenbasis could freeze populations in a ladder
  with equal rates. Automatic diagonalization now falls back to `vern9`.
  Explicit `method="diag"` raises on that generator.
  ([#266](https://github.com/quchip/quchip/pull/266))
- At a retained energy degeneracy the Hamiltonian derivative includes
  perturbations within the tied subspace. Differentiating a rotating-frame
  exponential can require extra memory. Tracing only `T1` now respects
  `collapse_rate_threshold` for concrete transition ratios.
  ([#266](https://github.com/quchip/quchip/pull/266))
- Reducing a coupler under `Exact()` includes counter-rotating paths in
  `dJ_domega_c` and converted flux-drive gains. The pump model still
  assumes slow modulation at fixed matrix elements and uses second-order
  gains even with `method="exact"`. Inspect the reduction notes for omitted
  shifts, resonant denominators and unsupported controls.
  ([#268](https://github.com/quchip/quchip/pull/268))
- Projected ports use their signed carrier frequencies. A scattering phase
  after the port rotates the emitted field. Projected cascades keep the
  sectors that they couple under a cutoff.
  ([#266](https://github.com/quchip/quchip/pull/266),
  [#268](https://github.com/quchip/quchip/pull/268))
- Gate schedules reserve each native gate's full duration on every qubit
  it uses. Simulations account for delayed fields and switches driven by
  other pulses. A gate with only virtual frame shifts can calibrate to
  zero duration.
  ([#271](https://github.com/quchip/quchip/pull/271))
- `ControlEquipment.crosstalk_matrix()` adds paths between the same two
  lines as phasors when their delays match. It rejects paths it cannot
  represent, such as two delays for the same pair of lines.
  ([#271](https://github.com/quchip/quchip/pull/271))
- `chip.connect()` preserves intermediate signals in a chain of transforms.
  A rejected drive leaves the previous wiring intact.
  ([#271](https://github.com/quchip/quchip/pull/271))
- In a partitioned solve, `expect()` and `expect_final()` no longer
  count a correlator's operands as extra local observables. An index
  outside the requested list now raises `IndexError`.
  ([#271](https://github.com/quchip/quchip/pull/271))
- Assigning a noise channel or rate threshold after construction now
  applies the same checks as the constructor. Mixed ports and cascades
  check available memory before allocating dense operators.
  ([#263](https://github.com/quchip/quchip/pull/263),
  [#260](https://github.com/quchip/quchip/pull/260))
- `fit_a_dress()` can find a negative cross-Kerr seed even if the two
  endpoints do not bracket the target. A first call inside `jax.jit`
  no longer leaves traced frame or labeling values in a concrete chip.
  ([#270](https://github.com/quchip/quchip/pull/270),
  [#264](https://github.com/quchip/quchip/pull/264))
- Sparse conversions and observable bands sum repeated entries before
  testing their magnitude. Padding outside the operator support contributes
  zero. ([#280](https://github.com/quchip/quchip/pull/280))
- On dynamiqs, compiled initial-state batches accept string labels and
  level mappings with different keys. Errors identify the failed input
  by its original index and use device labels under `jax.jit`.
  ([#284](https://github.com/quchip/quchip/pull/284))

#### Performance

- For closed systems on dynamiqs, `simulate_batch()` can share adaptive
  steps when only the initial ket varies. The largest scaled local error
  among the kets determines the step size. On a Colab CPU, `Dopri8`
  evolved 16 kets for 40 ns in a driven 256-state system. The median
  time after compilation fell from 37.07 s in
  [#283](https://github.com/quchip/quchip/pull/283) to 5.66 s, a 6.55×
  speedup. ([#284](https://github.com/quchip/quchip/pull/284))
- On QuTiP, `VNA.sweep(..., when={q: 1})` batches direct solves over
  frequencies and reuses the jump map. In a CPU comparison with #280,
  building a transmon–readout pair and computing both 201-point reflection
  spectra took 3.86 ms instead of 22.78 ms on Apple silicon. Larger
  matrix-free solves still process one frequency at a time.
  ([#281](https://github.com/quchip/quchip/pull/281))
- dynamiqs can keep traced operators in diagonal form. A 216-state pulse
  took 568 ms after compilation, down from 9,998 ms in the same benchmark.
  First compilation can take longer. Compare cold and warm timings
  separately for your model.
  ([#264](https://github.com/quchip/quchip/pull/264),
  [#266](https://github.com/quchip/quchip/pull/266))

#### Compatibility

- Importing `Constant`, `DriveOp` or `SolveProblem` from `quchip.engine.ir`
  emits a `DeprecationWarning` on first access. Version 0.7.0 will remove
  these aliases. Use the
  [replacement imports](docs/get-started/upgrade.md#imports-that-warn-until-070).
  ([#273](https://github.com/quchip/quchip/pull/273))
- Built-in JSON type keys remain stable. Fock devices now save the basis
  and projection settings. Extension classes can set
  `type_key` and `type_aliases`. Restore transient coefficients after
  loading. To migrate a pickle, load it in the original environment,
  export the chip as JSON and rebuild the sequence and gate calibrations.
  ([#255](https://github.com/quchip/quchip/pull/255),
  [#271](https://github.com/quchip/quchip/pull/271))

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
