# Physics reference

This document defines quchip's physics conventions. It states what each Hamiltonian method returns,
where quchip applies local bases, frames and the RWA, which
approximations each workflow makes, and the conventions of its results.
Docstrings, tests and code comments cite its sections by number. A change to
quchip's physics updates the matching section in the same pull request.

Sections 1–7 describe how quchip builds and resolves a model. Sections 8–11
describe what it computes: observables, stationary response, dressed
quantities, model reductions and parametric control. Sections 12–16 state the
engine's assumptions, the limits of JAX tracing, source pointers and
measurement records. Section 17 describes propagators, gate sets and circuits.

## Conventions at a glance

| Topic | Convention | Section |
| --- | --- | --- |
| Units | Frequency and `E/h` in ordinary GHz, time in ns, temperature in mK. Hamiltonian assembly applies `2π` once. | §1 |
| Rates | Lindblad rates in 1/ns. Conversion to backend operators applies `sqrt(rate)` once. | §3.3 |
| Charge sign | `[φ, n] = +i` on every built-in device: `Q = i(a† − a)` and `P = a + a†` on the Fock devices. `Capacitive` is `g Q_a Q_b`. | §2.2, cross-walk |
| Pauli operators | They act on the two lowest isolated energy states, with `Z = \|0><0\| − \|1><1\|`. | §2.1 |
| Level labels | `{"q": 1}` names a dressed eigenstate of the static chip. `chip.bare_state(q=1)` is the bare product. | §2.1, §9 |
| Dressed-state phase | The amplitude on the assigned bare state is real and nonnegative. | §9 |
| Frames | The chip default is `None`: statics use `"lab"`, and solves use `"rotating"`, or the `"auto"` plan or `"lab"` when it does not fit. `"rotating"` uses each device's `reference_freq`, or its dressed `0 -> 1` transition. In every frame, dict-form `e_ops` are demodulated to each device's reference frequency. | §4, §8 |
| Band weight | `column − row` in the isolated energy basis, so lowering has weight +1. A band of weight `w` turns as `exp(−i 2π w f_frame t)` in a frame of frequency `f_frame`. | §5 |
| `RWA()` | Keeps the bands whose weights sum to zero. It counts levels, not energy. | §6 |
| Drive field | The real field `Re[s(t) exp(−i 2π f t)]`. A tone of peak amplitude `A` has resonant amplitude `A/2`. | §6.2, §9.2 |
| Pulse rotation | `θ = 2π \|m\| \|∫ s dt\|` for the dressed drive matrix element `m`. | §6.2.1 |
| Traveling fields | `beta` in `ns^(-1/2)`, `\|beta\|²` in photons/ns, and `b_out = b_in + L`. | §3.3.1 |
| Time convention | Physics `exp(−iωt)` inside quchip. VNA results use the engineering `exp(+jωt)`, with `j = i`. | §8.1 |
| Dispersive shift | The full pull `χ = f_r\|1 − f_r\|0 = E(1,1) − E(1,0) − E(0,1) + E(0,0)`. | §10.1 |
| Kerr matrix | Off the diagonal the full pull (static ZZ), on the diagonal the dressed anharmonicity. | §9.3 |
| Virtual Z | `vz(θ)` adds θ to the phase of later pulses. It acts as `exp(+iθZ/2) = R_z(−θ)`. | §5.3, cross-walk |
| Gate error | The error map acts after the ideal gate: `Λ = E ∘ U`. Channels act on column-stacked density matrices. | §9.5 |

### Cross-walk to common references

The table compares quchip with Krantz et al. ([Krantz][krantz]), Koch et al.
([Koch][koch]), Blais et al. ([Blais][blais]), Vool and Devoret
([Vool][vool]), Rasmussen et al. ([Rasmussen][rasmussen]) and scqubits.
Equation numbers refer to the arXiv versions. Frequencies are in ordinary
GHz on both sides, so a reference written with angular frequency ω compares
through `ω = 2π f`.

| Topic | quchip | References | Relation |
| --- | --- | --- | --- |
| Charge sign | `[φ, n] = +i`. Fock devices: `Q = i(a† − a)`, `P = a + a†`. Charge basis: `e^{iφ}` raises `n`. Phase grid: `n = −i ∂/∂φ`. | Krantz Eqs. 12 and 77, Koch Eq. 3.4, Blais Eqs. 23–24, Vool Eqs. 3.13–3.14 and scqubits use `+i`. Rasmussen Eqs. 45, 48 and 58b use `−i`, with `n` counting Cooper pairs of charge `−2e`. | Same sign as Krantz, Koch, Blais, Vool and scqubits. quchip's `Q` and `P` carry no zero-point factors, and on a truncated Fock space `[P, Q] = 2i` except on the top level. |
| Dispersive shift | `chi_pull = E(1,1) − E(1,0) − E(0,1) + E(0,0)` (§10.1). | Koch Eq. 3.8 and Krantz Eq. 145 write `χ σ_z a†a`. Blais Eq. 50 writes the cross-Kerr `χ_ab a†a b†b`. | `chi_pull = 2χ_Koch = 2χ_Krantz = χ_ab`, with the same sign, within the dispersive approximation of each reference. |
| σ_z sign | `Z = \|0><0\| − \|1><1\|`, so `chi_Z = −chi_pull/2` (§10.1). | Krantz §IV agrees. Koch Eq. 3.8, Krantz Eqs. 19 and 145 and Blais Eq. B13 give the excited state `σ_z = +1`. | `chi_Z` has the opposite sign of their χ. |
| Kerr cavity | `KerrCavity` is `f n − K n(n − 1)` (§3.2.1). | Blais Eq. 50 writes the self-Kerr `(K/2) a†² a²`. | `K = −K_Blais/2`. |
| I/Q channels | The field is `Re[s e^{−iωt}] = I cos ωt + Q sin ωt` (§6.2). | Krantz Eqs. 85–88 put I on the sine. | quchip's I channel is the cosine. |
| Virtual Z | `vz(θ)` adds θ to the phase of every later pulse in the frame (§5.3). | McKay et al. ([McKay][mckay]) and Krantz Eqs. 96–99 use the same recipe. | For transverse pulses at a positive carrier under `RWA()`, with `R_z(θ) = exp(−iθZ/2)`, `vz(θ)` acts on the qubit as `exp(+iθZ/2) = R_z(−θ)`, and the later pulses track the frame. Use `vz(−θ)` for `R_z(θ)`. A negative carrier conjugates the envelope phase (§6.2) and reverses this. |
| Drive matrix element | `m = <1~\|Q\|0~>` with the dressed-state phase rule of §9. | Krantz Eq. 77 gives `+i` times the zero-point charge. | `m = +i` on the isolated `0 -> 1` transition of an unscaled Fock device. The isolated elements are imaginary on `Fluxonium` and real on `ChargeBasisTransmon`, whose charge operator and eigenvectors are real, and their sign depends on the transition. The same pulse phase therefore turns about different axes on different device kinds (§6.2.1). Rotation angles do not change. |

From parity-invariant initial states, such as energy eigenstates, populations
under a charge drive alone, or through charge couplings alone, do not depend
on the sign of `[φ, n]`. The sign changes observable physics when
one device couples through both charge and phase, for example through the
extension guide's `ChargePhaseDrive`, or through a `ChargeDrive` and a `PhaseDrive` on one device.

## 1. Units and the 2π convention

User-facing Hamiltonians give `E/h` in ordinary GHz, and solver assembly
converts them to angular frequency.

| Quantity | Unit |
| --- | --- |
| Frequency | GHz, ordinary frequency |
| Time | ns |
| Temperature | mK |
| Energy / h | GHz |
| Angular frequency `omega=2π f` | rad/ns |
| Lindblad rate, energy linewidth | 1/ns |
| Reduced flux `Phi/Phi_0` | dimensionless |
| Phase | radians |
| Traveling-field amplitude `beta` | `ns^(-1/2)`, with `\|beta\|²` in photons/ns |
| Cavity amplitude, ladder operators, level index | dimensionless |

The domain layer stays in ordinary GHz. The `2π` enters once, where quchip
builds a solver-facing generator: in
[`quchip/engine/assembly.py`](https://github.com/quchip/quchip/blob/main/quchip/engine/assembly.py) for time-domain
solves, and in the sector solvers for stationary states and weak-probe
response (§6.5, §8.1). Rates are already in 1/ns and get no assembly `2π`. A component's intrinsic `2π`, such as a resonator's
`κ = 2π f/Q`, belongs to its own physics.

## 2. What `.hamiltonian()` means

### 2.1 Device Hamiltonians

`BaseDevice.unresolved_hamiltonian()` returns the static Hamiltonian as the
device defines it, in the device's local space, in the lab frame and in
ordinary GHz.
For example, `DuffingTransmon` returns `f * n + (alpha / 2) * n * (n - I)`, and
`Resonator` returns `f * n`. This Hamiltonian has no `2π`, no rotating-frame
subtraction, no drive term and no explicit time dependence.

`BaseDevice.hamiltonian()` resolves the isolated device through the engine,
with the device's basis policy and the lab frame. For another local frame,
pass `frame=` to `device.resolve()`. The results of these methods do not
change when you attach the device to a chip. For the coupled system, use `chip.hamiltonian()`
or `chip.freq(device)`.

Level indices follow the energy order of each device's isolated Hamiltonian.
`chip.bare_state(q=1)` prepares the bare product with `q` in its first excited
level, and `result.population(q, 1)` measures the occupation of that level,
summed over the other devices. A level label such as `{"q": 1}` instead names
the dressed state of the coupled chip (§9). A result keeps the energy vectors
that its calculation used.

Device Pauli operators act on the two lowest isolated energy states and vanish
on higher levels: `Z = |0><0| - |1><1|`, `X = |0><1| + |1><0|` and
`Y = -i|0><1| + i|1><0|`. quchip does not renormalize leakage away. For each
energy vector, quchip makes one component in the device's own basis, the pivot,
real and positive. The pivot is the first component whose magnitude is within a
relative `1e-8` of the vector's largest magnitude. For a resolved energy level,
the solvers select the same pivot when rounding leaves the first component
inside the window unchanged. This convention can select a genuinely smaller
component. The pivot can jump along a sweep or change with the truncation.
At `n_g = 0.5` the reflection `n -> 1 - n` does not preserve the finite charge
grid `[-N, N]`. A finite fluxonium grid can also have unequal peaks.

Rephasing levels `i` and `f` by angles `theta_i` and `theta_f` multiplies a
fixed drive element `<f|D|i>` by `exp(i (theta_i - theta_f))`. Its squared
magnitude does not change. The phases do enter state preparation,
`device.transition()` and the default Pauli X and Y. A constructed transition
can interfere differently with a fixed operator. In the `ladder` collapse
model, adjacent transitions add in one jump, so their relative signs can
change the decay of a superposition. After an exact coupling reduction,
a named operator in the new coordinates can also depend on these phases.
To compare a fixed source observable, apply the same projection to the
state and the observable.

The convention fixes the phase locally but leaves the basis of a degenerate
eigenspace undetermined. Derivatives of vector components follow the pivot.
Derivatives therefore require resolved eigenvalue gaps and a stable phase pivot
(§13), and quchip does not promise a globally continuous eigenvector phase.
Dressed eigenvectors of the coupled chip follow a different rule (§9).

`LocalOps` operators as defined, including `op.sigma_z` written into a
Hamiltonian, keep their local-space definitions and do not diagonalize the
Hamiltonian they define. A named-observable lookup uses the component's
operators and transforms them into the selected solver basis.

### 2.2 Coupling `.interaction_hamiltonian()`

`BaseCoupling.interaction_hamiltonian()` returns the coupling's full two-body
operator in the pair subspace, in the lab frame and in ordinary GHz. It takes
no RWA argument, and each coupling defines exactly one interaction. The chip
and the engine apply the RWA to its bands, not the coupling (§6.1).

`Capacitive` is `g * Q_a Q_b`, where `Q` is each endpoint's charge operator,
the same operator that `ChargeDrive` uses. Between two Fock devices,
`Q = i(a† − a)`, and

```text
full: g * i(a† − a) * i(b† − b)
    = g * (a†b + ab†) − g * (ab + a†b†)
```

`interaction_hamiltonian()` always returns this full form. The RWA form
`g * (a†b + ab†)` is what remains after the chip masks out, or the engine
filters, the bands that change the total excitation, and you never write it
directly.

A device defines its charge operator with `charge_coupling_operator()`, and
`EndpointOps.charge` ([`quchip/declarative/ops.py`](https://github.com/quchip/quchip/blob/main/quchip/declarative/ops.py))
returns it. On a device without that method, the local space sets the
operator: `a + a†` on a `FockSpace`, and `n` on a `ChargeSpace` or
`PhaseGridSpace`. The `FockSpace` fallback is the phase quadrature. For an
excitation-conserving device Hamiltonian, `a → −ia` maps it to the charge
`i(a† − a)`, so couplings that use only this operator give the same physics.
The built-in devices define these operators, all with `[φ, n] = +i`:

| Device | Charge operator `Q` |
| --- | --- |
| `DuffingTransmon`, `Resonator`, `KerrCavity`, `Qubit` | `i(a† − a)` |
| `FluxTunableTransmon` | `s(Φ) i(a† − a)` |
| `ChargeBasisTransmon`, `Fluxonium` | `n` |
| `EigenbasisDevice` | the supplied `charge_operator` |

At fixed `E_C`, the transmon charge amplitude scales as `E_J^{1/4}`
([Koch et al.][koch], section III A). The `FluxTunableTransmon` factor

```text
s(Φ) = (E_J(Φ)/E_J,max)^{1/4} = (cos²(πΦ) + d² sin²(πΦ))^{1/8}
```

takes it relative to Φ = 0, so `g` and the `ChargeDrive` amplitude refer to the
sweet spot. A chip at `flux_bias = 0` therefore keeps its exchange, and the
exchange decreases as `flux_bias` moves away from 0. The phase operator is
`(a + a†)/s(Φ)`. `s` follows the static `flux_bias`, and a `FluxDrive` pulse
changes only the device frequency (§6.2), so `s` keeps its static value during
the pulse.

The charge operators have different matrix elements. `|<0|Q|1>|` is 1 on a
`DuffingTransmon` or a `Resonator`, `s(Φ)` on a `FluxTunableTransmon`, and
about `(E_J/8E_C)^{1/4}/√2` on a `ChargeBasisTransmon`. One numerical `g` is
therefore not one physical coupling across bases. Match models across bases
through dressed quantities (exchange, χ, ZZ), not through `g`.

### 2.3 Chip and sequence Hamiltonians

`Chip.unresolved_hamiltonian()` embeds every device Hamiltonian as defined and
every full coupling interaction into the Hilbert space that the chip defines. It is the
exact static lab-frame expression before local-basis resolution, level
truncation, frame transformation or RWA.

quchip rebuilds `Chip.hamiltonian()` from `Chip.resolve()`, the frozen
`EngineResult` that backends use. Resolution:

1. resolves each device's own local space into the selected solver basis and retained dimension
2. multiplies solver-facing operators by `2π`
3. subtracts the chosen frame generator
4. splits non-static pieces into excitation-change bands and applies the chip's approximation
5. attaches explicit time-dependent phases where necessary

The returned expression shows these canonical terms in ordinary GHz, while the
solver-facing `EngineResult` keeps the internal `2π`.
`QuantumSequence.hamiltonian()` follows the same path and adds the sequence's
scheduled drive and crosstalk terms.

The array kernel (`quchip.algebra.ArrayAlgebra`) builds the model for
`Chip.resolve()`, `QuantumSequence.resolve()`, the Hamiltonian methods of
this section and every solve. It stores numbers as NumPy arrays, with sparse
operators in CSR, and traced values as JAX arrays, with sparse operators in
DIA. The diagonal offsets follow from the structure of the chip. A solver
converts the operators to its own format, CSR for sparse terms on QuTiP and
DIA on dynamiqs. Some operators of a port network are dense. A call selects
its backend, then falls back to the chip's backend and finally the default.
A prepared problem keeps its backend. Its `engine_result.dress()` uses the
model's frame at the requested time, the eigensolver of §9 and kernel kets.
The states of a simulation result use the solver's types.

`x.to_backend("qutip")` and `x.to_backend("dynamiqs")` preserve the row
and column spaces of a kernel operator, ket or bra. For example, the
first device of the ket √0.7 |00⟩ + i √0.3 |12⟩ has reduced purity
0.7² + 0.3² = 0.58. Flattening the two devices into one before the
partial trace gives the full pure state instead. Export leaves the basis,
frame and units unchanged. Sparse matrices use CSR on QuTiP and diagonals
on dynamiqs. Dynamiqs can store a full set of coordinates as a dense matrix.
For a `CanonicalOperator`, repeated CSR coordinates and repeated DIA
offsets contribute their sum. DIA padding and positions excluded by
`support` contribute neither a value nor a derivative. The gate placement
check sums before testing for a change in excitation number. Two entries
`+1` and `−1` at `|00⟩⟨01|` therefore cancel. One entry alone has charge −1.

`chip.hamiltonian().to_backend("qutip")` gives `H/h` in GHz.
Multiply by `2π` once to evolve in ns outside quchip. A time-dependent
expression needs `t` in ns and gives one instantaneous matrix. Export of
an individual `term.operator` in the resolved Hamiltonian keeps its
angular units and leaves its coefficient separate. Only dynamiqs accepts
traced values.

A coupling callback such as `Coupling(interaction=...)` receives the array
kernel as its third argument `bk`. Device methods such as
`lowering_operator()` return `ArrayOperator` objects even during a solve.
Use `bk.tensor(a, b)` for a tensor product, `a @ b` for a matrix product,
`a.dag()` for an adjoint and `bk.to_array(a)` for the entries. A scalar
factor can multiply an operator. Multiplying two operators with `*` raises
`TypeError`.

The kernel keeps entries below QuTiP's sparse tidy-up tolerance of
`1e-14`. This matters even for a large final interaction. Let `X` exchange
one excitation in one direction. With reference frequencies of 5 and 6 GHz,
`1e-15 X + 1e-15 X†` selects an automatic frame of (5, 5) GHz. Assembly
on QuTiP used to give (5, 6) GHz. With a coupling of 0.02 GHz,
`1e15 (1e-15 X + 1e-15 X†)` gives a 0.02 GHz matrix element where it
gave zero. A two-level device with `H/h = 5 a†a + 1e15 (1e-15 a + 1e-15 a†)`
in GHz has energies `(5 ± √29)/2`, or −0.1925824 and 5.1925824 GHz, where
it gave 0 and 5 GHz. The conversion also keeps weak rotating terms when
forming the time-dependent QuTiP generator. For a static Hamiltonian and
jumps including their rate factors, the generator on column-stacked
density matrices is

```text
K = −i H − Σ_j L_j† L_j / 2,
G = I ⊗ K + K* ⊗ I + Σ_j L_j* ⊗ L_j.
```

Here `H` is in rad/ns and a star denotes entrywise conjugation. The
sparse sums and products preserve both quadratures without an absolute
cutoff. Multiplying every frequency and rate by `s > 0` and dividing the
time interval by `s` leaves the evolution unchanged. Resolving small
amplitudes can require tighter integration tolerances.

These methods return `PhysicsExpr`, the backend-neutral algebra for physics
as defined and as resolved. It keeps the defined parameters, matrices, time-dependent
scalars, labels and opaque JAX callables without forcing numerical values.
`.matrix()` or conversion to backend operators produces numbers explicitly.

| Method | Meaning |
| --- | --- |
| device `.unresolved_hamiltonian()` | local static lab-frame physics as defined |
| device `.hamiltonian()` | resolved one-device engine Hamiltonian |
| coupling `.interaction_hamiltonian()` | static lab-frame interaction as defined |
| `Chip.unresolved_hamiltonian()` | embedded static lab-frame chip Hamiltonian as defined |
| `Chip.hamiltonian()` | resolved canonical chip Hamiltonian without scheduled drives |
| `QuantumSequence.hamiltonian()` | resolved canonical Hamiltonian with scheduled drives |

## 3. Device models

### 3.1 Duffing transmon

Source: [`quchip/devices/transmon/duffing.py`](https://github.com/quchip/quchip/blob/main/quchip/devices/transmon/duffing.py)

```text
H/h = f * n + (alpha / 2) * n * (n - I)
```

`f` is the `0 -> 1` frequency and `alpha` is the anharmonicity, both in GHz.

### 3.2 Resonator

Source: [`quchip/devices/resonator.py`](https://github.com/quchip/quchip/blob/main/quchip/devices/resonator.py)

```text
H/h = f * n
```

If you set `internal_quality_factor`, the resonator contributes unobserved
photon loss with the device's own operator `a` and the rate
`2π * f / Q_internal` in `1/ns`. Conversion to backend operators forms the Lindblad
operator `sqrt(2π * f / Q_internal) * a`. The 2π belongs to the definition of Q,
`κ = ω/Q = 2π f/Q`, and is not the conversion from ordinary to angular units:
`Q/(2π)` is the number of cycles at `f` per e-folding of the energy.

### 3.2.1 Other built-in models

Sources: [two-level qubit](https://github.com/quchip/quchip/blob/main/quchip/devices/qubit.py),
[charge transmon](https://github.com/quchip/quchip/blob/main/quchip/devices/transmon/charge_basis.py),
[fluxonium](https://github.com/quchip/quchip/blob/main/quchip/devices/fluxonium.py),
[flux-tunable transmon](https://github.com/quchip/quchip/blob/main/quchip/devices/transmon/flux_tunable.py),
[Kerr cavity](https://github.com/quchip/quchip/blob/main/quchip/devices/kerr_cavity.py), and [local spaces](https://github.com/quchip/quchip/blob/main/quchip/devices/spaces.py)

The Hamiltonians below use ordinary GHz. Physical charge `n` and phase `phi`
differ from an energy-level index.

| Device | Hamiltonian `H/h` and parameters |
| --- | --- |
| `Qubit` | `freq * \|1><1\|`. Intrinsically two-level, so it has no truncation boundary. Use a transmon model when higher levels matter. |
| `ChargeBasisTransmon` | `4 E_C (n-n_g)^2 - E_J cos(phi)`. `n_g` is offset charge in Cooper-pair units. |
| `Fluxonium` | `4 E_C n² + E_L (phi+2π phi_ext)²/2 - E_J cos(phi)`. `phi_ext` is reduced flux. |
| `FluxTunableTransmon` | Duffing form with a calibrated SQUID frequency and fixed anharmonicity. |
| `KerrCavity` | `f n - K n(n-1)`, with anharmonicity `-2K`. |
| `EigenbasisDevice` | Supplied energy levels and physical operator matrices, with caller-defined normalization. |

The transmon model follows [Koch et al.][koch], and the fluxonium circuit
follows [Manucharyan et al.][fluxonium-ref]. The plus sign in quchip's
inductive term fixes its flux gauge, and operators and drive signs use the
same gauge.

`ChargeBasisTransmon.num_basis` sets the integer-charge basis size, and its
retained energy levels are a separate truncation. Fluxonium uses an
endpoint-excluded phase grid with nonperiodic second-order differences. Its
`n²` operator discretizes the second derivative directly, so it differs from
`n@n`. Converge the phase range and the spacing separately.

For `FluxTunableTransmon`, let `d=asymmetry` and `Phi=flux_bias`:

```text
E_C = |alpha|
r(Phi) = sqrt(cos²(pi Phi) + d² sin²(pi Phi))
E_J,max = (f_anchor+E_C)² / (8 E_C r(Phi_anchor))
f(Phi) = sqrt(8 E_C E_J,max r(Phi)) - E_C
```

The current `freq` and `flux_bias` define the calibration anchor. Rebinding
flux alone follows this curve, and rebinding frequency resets the anchor. The
anharmonicity stays fixed, and the charge scaling follows §2.2. A scheduled
flux pulse applies the device's flux operator without rebinding this SQUID
curve or its charge scale.

Negative-quartic Duffing and Kerr models describe low excitations. Their
spectra are unbounded below as the level count grows, and more levels do not
recover the full Josephson cosine. An `EigenbasisDevice` spectrum alone
supplies no omitted charge or flux operator.

### 3.3 Collapse operators

Sources: [`quchip/devices/base.py`](https://github.com/quchip/quchip/blob/main/quchip/devices/base.py),
[`quchip/dynamics/steady_state.py`](https://github.com/quchip/quchip/blob/main/quchip/dynamics/steady_state.py)

The Markov master equation uses the [Lindblad dissipator][lindblad]:

```text
d rho/dt = -i[H_angular, rho] + sum_k gamma_k D[A_k]rho
D[A]rho = A rho A† - (A†A rho + rho A†A)/2
```

`H_angular` is in rad/ns and each `gamma_k` is in 1/ns. Devices, drives,
couplings and ports define `CollapseChannel` records, which keep the local
operator separate from its non-negative rate. The engine projects and embeds
the operator and keeps the rate unchanged. Conversion to backend operators
applies `sqrt(rate)` exactly once.

The standard ladder model uses the following dissipators.

- `T1` sets the relaxation rate `1/T1` through the device's
  `lowering_operator()` (the device's own `a` by default).
- `T2` adds pure dephasing through `sqrt(2*gamma_phi) * n`, with
  `gamma_phi = 1/T2 - 1/(2*T1)` when `T1` is set and `1/T2` otherwise.
  The `m,n` coherence dephases at `(m-n)^2 gamma_phi`. With only the `T1`
  and `T2` channels, the 0–1 coherence decays at `1/T2`.
- Setting `thermal_occupation=nbar` gives downward and upward rates of
  `nbar+1` and `nbar` times the base rate, respectively. Without `T1`, the
  base rate is `1/ns` if you set an occupation. Even `thermal_occupation=0`
  then adds `0.5/ns` to the decay rate of the 0–1 coherence.

Custom devices choose these operators through `lowering_operator()`,
`raising_operator()` and `number_operator()`, or define channels directly.
The lifetime meanings above assume a unit 0–1 lowering element and dephasing
eigenvalues one apart, and other normalizations change them.

Charge-basis transmons and fluxonium default instead to one channel per energy
transition (`collapse_model="fermi_golden"`). For levels `l<u` and the
physical operator `O` of the coupling channel, the base rate is

```text
Gamma_lu = |<l|O|u>|² / (|<0|O|1>|² T1).
```

`coupling_channel="charge"` selects physical charge, and fluxonium also
accepts `"flux"`, which selects phase. A relaxation time requires an explicit
channel. A transition is kept when its concrete rate ratio
`|<l|O|u>|² / |<0|O|1>|²` reaches `collapse_rate_threshold`, default `1e-8`.
Traced ratios keep every transition, and a dark 0-to-1 element raises.
Tracing only `T1` leaves the spectral ratios concrete, so the threshold
still applies. Set it to zero to retain all transitions in this case.
Thermal occupation `nbar` multiplies downward rates by `nbar+1` and upward
rates by `nbar`. Without `T1`, this model adds no relaxation. The optional
`"ladder"` model instead permits thermal channels with base rate `1/ns`.
Dephasing uses energy-level indices, not physical charge. One occupation
across unequal transitions does not describe a single Gibbs temperature.

Noise parameters are ordinary tracked attributes. You can set them, or clear
them with `None`, at construction or later, and later writes get the
constructor's validation. Each solve rebuilds the collapse operators from the
current values.

Loss that several devices share comes from a coupling's `CollapseChannel`,
for example one jump `a + b` for collective decay, or from ports on one
feedline. One shared channel does not encode a general correlation matrix. `Exact()`
retains Hamiltonian terms but does not derive global dressed dissipators, and
local dissipation can fail in ultrastrong coupling ([Beaudoin et al.][beaudoin]).
A lowering loss channel need not annihilate the dressed ground state `|G>`
when counter-rotating bands dress it, at any coupling strength. A resonator
loss `κ` then takes population out of a chip in `|G>` at the rate
`κ (<a†a> - |<a>|²)`, with both averages in `|G>`, and every other loss
channel adds its own rate. The stationary population of `|G>` depends on the
sum of these rates and on how the populated states return to `|G>`, so a
small sum alone does not keep the chip in `|G>`. For a fluxonium with
`E_C = 1`, `E_J = 4` and `E_L = 1` GHz at half flux, coupled capacitively
with `g = 0.05` GHz to a 5 GHz resonator with `κ = 0.01` 1/ns, the rate is
`4.447e-8` 1/ns on an 81-point phase grid with five fluxonium levels and
four resonator levels. With no relaxation channel on the fluxonium, the
stationary population in `|G>` is 0.52092. At `g = 0.025` GHz the rate
falls by a factor of four and the population is 0.52062.

Under `Exact()`, use `check_cold=True` in `chip.steadystate()`,
`chip.steadystate_batch()` or the stationary Liouvillian route of
`VNA.sweep()` to warn when `p_G = Tr(P_G rho_0) < 0.99`. The default skips
this diagnostic, including the ground energy check on the conserving
vacuum route. The uniqueness test and the choice of solver are independent
of this flag. Here `P_G` projects onto
the entire ground eigenspace of the static lab Hamiltonian in the retained
space. The reference `rho_0` is the normalized stationary state with coherent
inputs off and device and input bath occupations set to zero. It keeps the
defined loss, dephasing and any engineered gain. For a driven or warm chip
the check uses a separate reference. Pump amplitudes and probe frequencies
share it at each chip and bath parameter point.

The check subtracts a common energy before diagonalization. On the
Liouvillian route, the ground space includes gaps up to `D ε (E_max − E_min)`,
where ε is machine precision. For unequal diagonal energies the check also
allows two floating-point spacings at the largest diagonal magnitude for
round-off in the conversion to angular units and back. A physical splitting
within that uncertainty can remain unresolved.

Equal diagonal energies share a conversion error that cancels. If an
isolated block with a common diagonal contains all candidate ground levels,
quchip can diagonalize that block alone and use the full bandwidth criterion
without the conversion allowance. For nearly degenerate levels, this
protects the eigenvectors from round-off due to higher levels. A gap within
the conversion allowance or below `√ε (E_max − E_min)` prompts the block
check. The square-root scale only tests for sensitivity of the eigenvectors.
On the conserving vacuum route the check subtracts each term's vacuum
energy in GHz before conversion.

The one-percent threshold applies to population. It gives no error bound on
reflection or any other observable. The warning leaves the calculated state
and fields unchanged. Compare with `RWA()` where the discarded terms are
off resonance. In a conserving model with lowering channels, the vacuum
is stationary but need not be the dressed ground state. The check does not
run under `RWA()` or on a traced state.

A known nonunique reference gives no population warning. If the solver
skipped the rank check, the warning says so. Both backends check the
Liouvillian nullity through Hilbert dimension 16 by default. For a larger
retained dimension `D`, pass `options={"diagnostic_max_dimension": D}` to
request the dense singular values of the `D² × D²` Liouvillian.

### 3.3.1 Accessible ports

Sources: [`quchip/chip/ports.py`](https://github.com/quchip/quchip/blob/main/quchip/chip/ports.py),
[`quchip/control/field.py`](https://github.com/quchip/quchip/blob/main/quchip/control/field.py),
[`quchip/observables.py`](https://github.com/quchip/quchip/blob/main/quchip/observables.py),
[`quchip/dynamics/input_output.py`](https://github.com/quchip/quchip/blob/main/quchip/dynamics/input_output.py),
[`quchip/dynamics/vna.py`](https://github.com/quchip/quchip/blob/main/quchip/dynamics/vna.py)

A `Port` is an accessible Markovian channel. It owns a dimensionless operator
`A_p`, an external rate `kappa_p`, and a reference-plane phase `phi_p`:

```text
L_p = exp(i phi_p) sqrt(kappa_p) A_p
b_out,p = b_in,p + L_p
```

This is the [Gardiner–Collett input-output boundary][input-output], with the
coupling phase chosen so that `b_out=b_in+L`, and the dissipator uses `L_p`.
For a single resonator, `external_quality_factor` gives
`kappa_p = 2π * freq / Q_external`. Internal resonator loss and each port are
separate collapse channels, so `kappa_total` is their sum.

With `operator=None`, a port uses the lowering operator that the device
defines in its native coordinates. The frame phase follows the signed band
`column − row` in energy order. Reversing two energy levels changes a
lowering port's frame frequency from `f` to `−f`. When the energy eigenstates
mix the native levels, the operator can carry several phases. In that case
use `frame="lab"` (§4).

An earlier operator projection can move a port to another device. Both
the input tone and the output field use the signed bands of the retained
operator. For example, swapping `|00⟩` and `|11⟩` on two two-level devices
changes the lowering operator on a into the raising operator on b.
Its weight vector is `(0, −1)`, so the port carrier is `−f_frame,b`.
Starting in `|0⟩ₐ (|0⟩ᵦ + |1⟩ᵦ)/√2` with no drive or other loss, the
lab field is `√κ exp[(2π i f_b − κ/2)t]/2` at zero port phase. For
`f_b = 2 GHz` and `κ = 0.25/ns` it is `+0.2461241093 i` at 0.125 ns.
The phase cancels from the dissipator but remains in this amplitude.

The carrier of a port is independent of the initial state's excitation
sector. An isolated port under an excitation cutoff uses `P L P`, with
both endpoints inside the cutoff on the full support of the operator.
For a pair that generates a Hamiltonian
the product is `P L₂† L₁ P`. Its intermediate state can lie outside the
cutoff, so the carrier check uses both local operators before projection.
For example, two raising ports can couple `|01⟩` and `|10⟩` through `|11⟩`
even when the solver keeps only the one-excitation sector.

The phase check includes every nonzero component of an explicit port.
For example, `a + 1e-11 a†` used to pass as a pure lowering port. The two
terms rotate in opposite directions, so a nonzero rotating frame cannot
hold their sum fixed. Use `frame="lab"`. A small entry can have a finite
effect. For a real ε, the jump `I + i ε a` at rate γ contributes an angular
Hamiltonian `−γ ε (a + a†)/2` as well as damping at rate `γ ε²`.
The Hamiltonian band threshold in §4.4 does not apply to this check.

A scalar identity carries zero frequency in any basis. A matrix proportional
to the local Hamiltonian also has zero frequency. For these matrices and
transitions between two isolated eigenstates, quchip can verify a single
phase by reconstructing every native entry exactly. For matrices with
extra roundoff bands, use `frame="lab"`.

A scheduled `input` on an external plane uses the envelope, phase, carrier and
start-time grammar of a classical drive, with

```text
beta_i(t) = A(t) exp(i theta) exp(-i 2π f t),
|beta_i|^2 = incident photon flux in photons/ns.
```

quchip applies no implicit conjugation or factor of one half. For a general
resolved boundary, the field that arrives at each coupling channel is

```text
c_j(t) = sum_i S_ji beta_i(t),
H_input(t) = i sum_j (c_j^* L_j - c_j L_j†).
```

For one port, this reduces to the angular Hamiltonian
`H_input = i (beta_p^* L_p - beta_p L_p†)`. quchip obtains this canonical
solver form by composing the coherent source `W_beta = (I, beta, 0)` with the
resolved SLH model, then gauging the displaced collapse operators back to the
input-free `L`. The collapse channels therefore stay unchanged: a coherent
field never adds a second damping channel.

`ResolvedSLH` stays input-free, and classical `ControlEquipment` transforms do
not accept field inputs. Field attenuation, phase, crosstalk and
reference-plane delay belong to `PortNetwork` sections.

quchip rebuilds transient output observables from the same solve-bound model:

```text
<b_out,j> = c_j + <L_j>,
<X_theta,j> = Re[exp(-i theta) <b_out,j>],
<b_out,j† b_out,j>
  = |c_j|^2 + 2 Re[c_j^* <L_j>] + <L_j† L_j>.
```

`result.output(plane)` returns the complex amplitude and the normally ordered
photon flux, and any quadrature is a post-solve projection of the amplitude.
Reference sections shift the incident `beta` on an exposure's inbound leg and
the whole boundary trace on its outbound leg. The field is zero until the
simulation's initial boundary data can arrive. The result also keeps both
moments at the Markov boundary, before the outbound shift.

### 3.3.2 Field networks

Sources: [`quchip/chip/port_network.py`](https://github.com/quchip/quchip/blob/main/quchip/chip/port_network.py),
[`quchip/engine/network.py`](https://github.com/quchip/quchip/blob/main/quchip/engine/network.py),
[`quchip/engine/ir.py`](https://github.com/quchip/quchip/blob/main/quchip/engine/ir.py)

A `PortNetwork` composes accessible ports and instantaneous scalar scattering
before the engine converts the resolved SLH model to backend operators. Series, concatenation and
feedback follow the rules of §3.3.3. An included block is a plain copy of
template components and connections under a label prefix and adds no physics
of its own.

A boundary phase shift `u = exp(i θ)` after a single port multiplies
both `S` and `L` by `u`, even when θ is small and the exposure keeps
the port label. The drive through `S†L` is unchanged and the outgoing
field rotates by θ. The routing tolerance in §4.4 applies to gains near
zero. Only a gain exactly equal to one leaves the original coupling intact.

For two equal-rate ports on one device,
`network.cascade(near, network.phase_shift("phi", phase=phi), far)` gives an
effective channel coefficient with magnitude squared `2γ(1 + cos φ)` and adds
`+γ sin φ · a†a` to `H`. Here `γ` is angular, in rad/ns, so the Lamb shift is
`+γ sin φ / 2π` GHz. With the propagation phase `φ = 2π f τ = ωτ`, `f` in GHz
and `τ` in ns, this matches the `Δ = γ sin φ` convention of
[Kockum et al.][kockum].

A concrete element of a generated Hamiltonian counts as cancellation residue
when it is below `64 n ε` times the summed magnitude of the port products that
form it. Here `n` is the matrix dimension and `ε` the double-precision epsilon.
quchip drops a generated term only when all of its elements are residue, such
as the Lamb shift at `φ = π`. Each element has its own threshold, so a small
rate keeps its term next to the cancelled term of a large rate. The rule also
drops a genuine shift below the threshold, such as `γ sin φ` at `φ = 1e-15`. A
traced evaluation keeps every term.

`port.side` and `component.port(k)` each select one physical connector and pair
the input and output terminals of that side. `network.link(...)` cables
consecutive sides in both directions, and each cable compiles to two directed
terminal connections. An ideal circulator routes `1 -> 2 -> 3 -> 1`, and an
isolator is a circulator whose third side is a hidden vacuum load. Compilation
works per terminal, so permutation components do not create false cycles.

quchip groups core terminals into strongly connected components and reduces
each connection cycle with the feedback rule of §3.3.3. This gives the
loop-corrected `S`, `L`, structural reachability, and the generated series and
feedback Hamiltonian. Reference sections cannot be in a loop. A concrete
singular `I - M` raises. Traced JAX scattering cannot detect the singularity,
and the solve returns non-finite values at that point.

Concrete scattering must be unitary, and an explicit unitary dilation
represents loss. A two-sided reciprocal attenuator with power transmission
`eta` from side 1 to side 2 has amplitude transmission `sqrt(eta)` in both
directions. It couples each direction to one of two hidden vacuum channels with
amplitude `sqrt(1-eta)`. A beam splitter is instead a directional
two-input/two-output device: `eta` is the power from input k to output k, and
its scattering matrix is
`[[sqrt(eta), sqrt(1-eta)], [-sqrt(1-eta), sqrt(eta)]]`. Beam splitters and
90-degree hybrids have no physical sides. Connect their input and output
terminals directly or with `network.cascade(...)`.

Network exposures define the order of the external channels, and their adjacent
reference sections move the incident and reported reference planes. The
compiler removes these sections from each leg before it forms the
instantaneous `S`, `L` and `H`. A section on a reflection line acts once
inbound and once outbound, unless it is a one-pass section. A reference section
that is not adjacent to an exposure raises.

`network.delay(...)` is a reference-plane shift, not retardation. It changes
fields at exposure planes but adds no memory to the dynamical SLH core, which
is Markovian throughout. Enter the propagation phase between giant-atom
coupling points with `network.phase_shift(...)` as above. Retarded feedback,
linewidth-scale variation of `γ(ω)` or of the phase across a resonance, and
the non-Markovian giant-atom regime are out of scope.

Static composition of several quantum ports requires a common rotating-frame
frequency. Different local carriers would make both the collective `L` and
`Im(L2† S2 L1)` explicitly time dependent. quchip has no time-dependent
collapse channels, so it rejects such a network and directs the model to the
lab frame or a common frame. The carrier frequencies must agree exactly.
Even a difference of 10⁻¹² GHz accumulates half a cycle in 5 × 10¹¹ ns.
Under tracing, use the same traced frequency on both ports.

`network.filter(...)` adds a two-sided passive reference section with complex
transfer `H(f)`. Its `transfer(frequency, **parameters)` callable takes scalar
or array frequencies in ordinary GHz and stays outside the Markovian `S`, `L`
and `H`. quchip tracks each keyword parameter at
`network.component.<label>.<name>`. Continuous-wave calculations, including
VNA, small-signal response, spectra and stationary pumps, apply `H(f)` exactly
on each leg. In particular, `output_spectrum` scales the fluctuation spectrum
at offset `nu` by

```text
|H(f_c + nu)|^2.
```

Transient filtering uses a narrowband carrier approximation, not a
time-domain convolution:

```text
beta_boundary(t) = H(f_carrier) beta_plane(t),
b_out,plane(t) = H(f_c) b_out,boundary(t),
Phi_plane(t) = |H(f_c)|^2 Phi_boundary(t).
```

Here `f_carrier` is the scheduled input carrier and `f_c` is the channel's
rotating-frame carrier. A lab-frame outbound channel has no such carrier, so a
request for its filtered output raises before the solve. Filter sections are
passive, so a concrete evaluation with `|H| > 1` raises. For gain, use
`network.amplifier(...)`.

`network.mode_reflection(...)` adds a two-sided passive reference section whose
squared per-pass transfer `H(f)` is the reflection `S_r(f)` of a damped linear
mode (§10.4). A reflection plane therefore gets `S_r(f)`, and a field that
crosses one leg, such as emission from the devices behind it, gets `H(f)`. `H`
is the continuous square root with a nonnegative real part at
`reference_freq`. At that frequency, `H` reproduces to first order the emission
phase `1 - i kappa_e / (2 Delta)` of a device detuned by `Delta` from the mode.

`network.mode_transmission(...)` adds a one-pass passive reference section.
From side 1 to side 2 it multiplies the field by the full `S_r(f)`, without a
square root. Reverse propagation is transparent, so the section acts on one
leg only. Zero external coupling gives unit transfer, including at resonance.
Its parameters are `freq` in GHz and `external_rate` and `internal_rate` in
1/ns, and its internal-loss bath is vacuum. Both mode sections track their
parameters like `network.filter(...)` and serialize.

`network.amplifier(...)` adds a phase-preserving reference section on the
output line, with power gain `G` and input-referred symmetrized added noise
`n_add` in quanta. It amplifies side 1 to side 2 by `sqrt(G)` and is
transparent in reverse. Its exposure must lie beyond side 2 on the outbound
leg. quchip raises if the forward direction would amplify an incident field
into the chip, or if an outbound plane is on side 1. `gain` and `added_noise`
are sweepable, differentiable parameters under `network.component.<label>`,
and amplifier sections serialize.

The [phase-preserving amplifier floor][caves] and output-line noise recursion are

```text
n_add >= (1 - 1/G)/2,
N <- |H(f)|^2 N,
N <- G N + G n_add + (G - 1)/2.
```

The filter line assumes a vacuum loss bath, and an occupied matched absorber
adds `(1-|H|²)nbar`. The amplifier line uses input-referred symmetrized
`n_add`. At the quantum limit its added term equals `G - 1`. Two amplifiers in
series obey the input-referred Friis relation `n_total = n1 + n2/G1`.

Continuous-wave means and small-signal entries, including VNA, get a factor
`sqrt(G)`, so `|S|` can exceed one. `output_spectrum` reports the amplified
signal density, the accumulated added-noise density `N` and their sum
separately. Its signal fluxes scale by `G` but exclude amplifier noise, which
needs a detection bandwidth to become a flux. Transient `result.output(plane)`
scales amplitude by `sqrt(G)` and photon flux by `G`, with no added-noise
term. Normalized `g1` and `g2` through an amplifier raise, so request them at a
plane before the amplifier.

### 3.3.3 Composition rules

Source: [`quchip/engine/slh.py`](https://github.com/quchip/quchip/blob/main/quchip/engine/slh.py)

For resolved triples `G1 = (S1, L1, H1)` and `G2 = (S2, L2, H2)`,
the [Gough–James series and concatenation rules][series-product] and
[zero-delay feedback rule][feedback] are

```text
G1 ▷ G2 = (S2 S1, L2 + S2 L1,
           H1 + H2 + (L2† S2 L1 - h.c.) / 2i),
G1 ⊞ G2 = (diag(S1, S2), (L1, L2), H1 + H2),
g = (1 - S_xy)^-1,
S_tilde = S_x̄ȳ + S_x̄y g S_xȳ,
L_tilde = L_x̄ + S_x̄y g L_x,
H_tilde = H + ((sum_j L_j† S_jy) g L_x - h.c.) / 2i.
```

`G1 ▷ G2` feeds the output of `G1` into `G2`, and `(X - h.c.) / 2i` is written
`Im(X)` elsewhere in this document. `quchip.engine` exposes these rules as
`series_product`, `concatenate` and `feedback_reduce` on the input-free
`ResolvedSLH` that `chip.resolve().slh` returns. Operands must share one
Hilbert space, and joined or closed legs need empty reference runs. A concrete
loop with `1 - S_xy = 0` is singular and raises. If channel keys collide,
concatenation requires `prefixes=`. Feedback from `x` to a different `y` gives
the merged channel the key `x->y`. Hamiltonian corrections from these
operations are static terms of network origin. A nonzero correction stays
at any rate. For `L₁ = L₂ = √γ a` and `S₂ = i`, the series product adds
`γ n` in rad/ns. Closing a single port with `S = i` adds `γ n/2`. At
`t = 1/γ` the phase advances by 1 and 1/2 rad per excitation, respectively.

### 3.4 Device local spaces and solver bases

Sources: [`quchip/devices/spaces.py`](https://github.com/quchip/quchip/blob/main/quchip/devices/spaces.py), [`quchip/declarative/basis.py`](https://github.com/quchip/quchip/blob/main/quchip/declarative/basis.py)

Each device defines its Hamiltonian and named operators in a `LocalSpace`,
whose built-in realizations are `FockSpace`, `ChargeSpace`, `PhaseGridSpace`
and `CustomSpace`. This coordinate space is independent of the
solver-basis policy.

`Chip(..., basis="native")` keeps each device's own coordinate basis and
dimension. `basis="eigen"` diagonalizes each device's exact local Hamiltonian,
as the device defines it. In that basis the Hamiltonian of the device is the
diagonal matrix of its retained eigenvalues. Its other Hamiltonian terms,
coupling and drive operators, states, observables and collapse operators are
projected into the retained local energy subspace. A device can override the chip-wide policy with its own `basis` and
select the retained energy dimension with `projection_levels`.

A multi-device operator that is a sum of scalar-weighted single-device products
projects factor by factor:

```text
V†(A ⊗ B)V = (V_a† A V_a) ⊗ (V_b† B V_b).
```

Products on one device multiply before projection, because the truncated
projector `V_a V_a†` is not the identity in the device's own space. The engine
takes the cheaper of the factored and dense routes, uses the dense route for
opaque multi-device operators, and checks available memory first. These checks
cover concrete forward calculations, not reverse-mode storage.

Resolution records each fixed transformation from the device's own basis to
the solver basis in
`EngineResult.bases`. Local energy ordering differs from whole-chip dressing:
`Chip.dress()` diagonalizes the coupled static chip for analysis, whereas
local-basis resolution defines the tensor factors that the engine and backends
use.

`check_truncation(result)` reports the largest sampled population of each
component's boundary projector. Use `states="all"` or
`with_truncation(problem)` for the full output grid. With only a final state
and no sampled traces, the check covers only that state. The projector is the
native boundary defined by the device, mapped into the solver basis. Under energy
projection it also holds the highest retained energy state. Frame-band
reconstruction returns the physical boundary population in every frame and for
every readout reference. These traces stay separate from user observables and
saved states.

Fock ladders check their highest Fock state, and charge and phase grids check
both edges. An intrinsically finite model defines no native cutoff through
`truncation_boundary() -> None`, and quchip reports unknown custom cutoffs as
unavailable. Boundary population is a heuristic, not a bound on the truncation
error, and sampling can miss intermediate excursions. For convergence,
increase the relevant cutoff and compare observables.

### 3.5 Transitions

`device.transition(lower, upper)` returns the Hermitian transition operator
`|lower><upper| + |upper><lower|` in the device's own coordinates.
`device.transition_frequency(lower, upper)` returns the isolated energy gap in
GHz. The level indices follow the energy order of the device's static local
Hamiltonian.

`chip.transition_frequency(target, lower, upper, when=...)` uses the static lab
Hamiltonian that `chip.approximation` retains. It assigns dressed eigenstates
to the two bare product labels and returns their energy difference before
frame subtraction or drive approximation. Unspecified spectators are in level
zero. `when` sets spectator occupations and cannot include `target`.
`chip.freq(target, when=...)` is the concise 0-to-1 form. For a higher
transition, give the levels:

```python
f01 = chip.freq(qubit)
f12 = chip.transition_frequency(qubit, 1, 2)
fr_when_excited = chip.freq(readout, when={qubit: 1})
```

Local basis projection and dressed transition assignment are separate. Basis
projection selects the solver's tensor factors, and dressed assignment labels
eigenstates of the coupled static chip.

## 4. Frames

### 4.1 What frame selection means

Source: [`quchip/engine/frames.py`](https://github.com/quchip/quchip/blob/main/quchip/engine/frames.py)

The public frame spec is one of `None` (the chip default: no frame), `"lab"`,
`"rotating"`, `"auto"`, a shared float, or a per-device dict. The engine
resolves the spec into an integration-frame frequency `f_frame,i` in ordinary
GHz for each device. It is a different quantity from the device's reference
frequency `f_ref,i` (§4.5), which sets the readout reference. The two are equal
under `"rotating"`.

A chip without a frame keeps its static calculations in the lab frame:
`chip.resolve()`, `chip.hamiltonian()`, dressed analysis, and steady states.
Its time-domain solves use `"rotating"` and warn with that choice. The
rotating frame does not fit every chip. Some operators have bands with
different phases in it, for example the jump that an eliminated bus carries
onto two transmons (§10.4), a collective decay of two detuned devices, and a
port network that composes ports at different frequencies. A solve on such a
chip uses the frame that `"auto"` plans (§4.4), and the warning gives its
frequencies and the reason. That frame gives one carrier to the ports on a
network cascade and usually one frequency to devices that share an exchange coupling, so it
fits an operator whose devices are tied in this way. When it does not fit
either, the solve uses the lab frame. Both keep every band of the operator.
The planned frame is usually the faster and more accurate one. Take two
readout resonators on one hanger feedline, driven for 150 ns and solved for
200 ns. With the planned frame, the solve took 0.11 s, and the population
error at QuTiP's default tolerances was 5.0e-8. In the lab frame, it took
2.8 s, and the error was 2.9e-6. A batch checks every point and solves all
points in the first of the rotating, planned, and lab frames that fits each
of them. In the planned frame, each point gets its own plan, as with
`"auto"`. A solve with `dissipation=False` leaves the collapse channels out,
so they do not need to fit its frame. On a chip with a collective decay
channel, such a solve and `subspace_propagator()` use the rotating frame. Ports still need
to fit, because drives through a port and the Hamiltonian that a cascade
generates (§3.3.2) stay in a solve without dissipation.

Even a jump on one device can have several phases. For a two-level system
in energy order, the two entries of `X = a + a†` rotate in opposite
directions. Replacing its rotating jump with a constant `X` changes the
master equation. At `H/h = 0.467 n` GHz with rate `0.53` per ns in a
`0.318` GHz frame, this changes an entry of the lab channel by 0.316 over
the interval from 0.137 to 0.913 ns. An explicit incompatible frame raises
`IncompatibleFrameError`. Use `frame="lab"` to keep both phases.

For local channels outside the port network, quchip checks the retained
bands on each device. A single band contributes a constant dissipator.
Several jumps together can also give a constant dissipator, for example
`D[X] + D[Y] = 2 D[a] + 2 D[a†]`. To check this, write `L_j = c_j I + B_j`
where `tr B_j = 0`. The coefficients of the entries of `B_j` in different
bands must be orthogonal under the weights `γ_j` of the jumps. The identity
parts also contribute the commutator of the density matrix with a shift,

```text
[Σ_j γ_j (conj(c_j) B_j − c_j B_j†) / 2, ρ].
```

The shift must be diagonal. The check forms each pair of matrix entries
before weighting their product by the rate. It uses exact zeros, so
roundoff in a change of basis can rule out a frame. Channels defined
directly between isolated energy levels already have known bands, as do
the identity and a dephaser equal to the fixed local Hamiltonian.
For a rank-one jump `L = |i><j|` supplied in native coordinates, quchip
can also verify the two endpoints before rotating. On a fully retained,
resolved spectrum it checks that `H L` and `L H` are each proportional
to `L` using exact products of the supplied entries. A single transition
frequency alone need not fix the index change `j − i`.

For `L = H/h` with traced eigenvectors, an explicit rotating frame requires
resolved gaps between the retained levels. At a tie the derivative of
`L` can couple two coherences with different phases. Use `frame="lab"`
for a sweep through a tie. The signed terms in a sum allow another proof.
If each of `A` and `B` has one
phase, then `D[A+B] + D[A−B] = 2 D[A] + 2 D[B]` is stationary, even for a
traced coefficient in `B`. With traced parameters
the proof has to hold as the operator, basis or rate varies. For example,
varying just the rate of the `X` jump breaks the cancellation with `Y`,
even when evaluating the derivative at equal rates. Use the lab frame
whenever the phases cannot be established under tracing.

The rotating frame also needs a dressed `0 -> 1` frequency for each device.
Identical coupled devices, such as a resonant pair, have no reliable label
assignment for it (§9), so the chip has no device frequency to rotate at. A
solve on such a chip raises and asks for a frame: `"auto"` gives
exchange-coupled devices one frequency, and `"lab"` needs no reference. A
`reference_freq` on each of these devices also gives the rotating frame its
frequencies. A frame set on the chip, or passed as `frame=` to
`build_problem()`, applies without a warning.

The default was `"lab"` before. A lab-frame solve must resolve the phase of
each device at its transition frequency. Take a transmon with `T1` and a
five-level resonator, 15 states in total, driven by a 20 ns pulse and solved
for 100 ns with automatic sampling. In the lab frame, the solve saved 124,057
density matrices and took 2.8 s and 1.76 GB of peak memory. In the rotating
frame, it saved 9,100 in 0.43 s and 0.33 GB. At QuTiP's default tolerances,
the final `P1` error was 1.0e-4 in the lab frame and 3.5e-6 in the rotating
frame. Under `Exact()`, the counter-rotating bands stay time dependent in the
rotating frame, and that solve is also the more accurate one. Expectation
values do not depend on the frame (§8), but stored states and
measurement records do (§4.2 and §16).

### 4.2 What transform the engine is using

The engine assumes the rotating-frame unitary

```text
U(t) = exp(-i 2π t Σ_i f_frame,i * n_i)
```

The solver Hamiltonian is then

```text
H_rot = U† H_lab U - 2π Σ_i f_frame,i * n_i
```

so the assembler subtracts `f_frame,i * n_i` from `H0`.

Each result records its integration frame as `result.frame`, a
`ResolvedFrame` with the frequencies `f_frame,i`. `state()`, `state_at()`,
`dm_at()` and `reduced_state()` take `frame="lab"`, which applies `U(t)` to
the stored state. A ket target of `overlap()`, `amplitude_array()`,
`final_overlap_magnitudes()` and `final_amplitudes()` is a fixed vector of the
integration frame, so a target such as `|+>` is written in that frame. With
`frame="lab"`, the ket is a fixed lab-frame vector instead, such as a dressed
state from `chip.state()`. A label target such as `{"q0": 0, "q1": 1}` is the
dressed eigenstate `|d_k>` of label `k` (§9), which turns with its label:

```text
target_k(t) = U(t)† |d_k> exp(-i 2π t Σ_i f_frame,i k_i)
```

An idle dressed state then reads 1 in every frame. Its amplitude turns at
`Σ_i f_frame,i k_i - E_k`, the detuning of the label's frame energy from its
dressed energy `E_k`. A bare product `|k>` is a frame eigenstate, so
`U(t)† |k> exp(-i 2π t Σ_i f_frame,i k_i) = |k>`, and the ket target
`chip.bare_state(...)` gives the bare overlap in every frame.
`QuantumSequence.subspace_propagator()` collects these label amplitudes into a
propagator and converts it to the dressed or lab frame (§9.4).

A label `initial_state`, or an omitted one, starts on its label target,
`psi_solve(t0) = target_k(t0)` at `t0 = tlist[0]`, so its label amplitude
starts at 1 (§9). A ket `initial_state` is an integration-frame vector at
`t0` and is not moved, so a rotating-frame start at `t0 != 0` need not equal
the lab-frame vector that `chip.state()` returns. On a chip without a frame,
the ket is a vector of the frame that the warning names. When a batch solves a
point in another frame than the point's own solve would use, it maps the ket
into the batch frame at `t0`, so the point starts in the same physical state.

### 4.3 What `"rotating"` means in practice

`"rotating"` gives each device its own reference frequency `f_ref,i`: an
explicit `device.reference_freq` when set, and otherwise the chip's dressed
`0 -> 1` transition of that device. It then sets `f_frame,i = f_ref,i`. A
time-domain solve on a chip without a frame uses this frame (§4.1).

### 4.4 What `"auto"` chooses

`"auto"` is opt-in. A chip without a frame solves in `"rotating"`, which keeps
the meaning above, and uses the `"auto"` plan only when the rotating frame does
not fit it (§4.1). `Chip.resolve(frame="auto", approximation=...)` uses the
requested approximation. With `Exact()` and no tones, it follows exchange
constraints and device references, and counter-rotating bands do not force
the lab frame. Use `frame="lab"` to keep the static lab Hamiltonian.

The frame planner chooses the frame frequency `f_frame,d` of each device
(§4.1). A retained coupling band with energy-index weights `k = column - row`
is static when

```text
Σ_d k_d f_frame,d = 0
```

A band of a scheduled drive or port coupling at frequency `f` is static when

```text
Σ_d k_d f_frame,d = f
```

Assembly adds the integer weights of devices that share a frame frequency
before it multiplies by that frequency. A band whose weights cancel among such
devices is therefore exactly static. Drive bands with equal carriers share one
term, so no floating-point residue of about 1e-14 GHz separates them.

For example, a two-photon cavity pump at 10.2 GHz sets
`2 f_frame,cavity = 10.2 GHz` and pins the cavity frame to 5.1 GHz. Network
cascades equate the signed carriers of the connected ports. Two ports with
weights +1 and −1 on devices A and B require `f_frame,A = −f_frame,B`.
Dispersive and cross-Kerr terms have a zero
charge vector, so they do not constrain the frame.

Drive constraints come from the signals that the control equipment delivers
after gain, attenuation, delay and crosstalk. Each nonzero carrier band
constrains every retained operator band of its destination drive. A crosstalk
destination gets its own tone, and gain changes its weight. A zero-frequency
carrier band adds no constraint. A coherent field `beta` that enters a network
exposure drives `i(c* L - c L†)` with `c = S beta` on each channel it reaches.
The operator band's instantaneous amplitude is `|c| |L_band| / 2π` in ordinary
GHz: the frame record stores `|S| |L_band| / 2π`, and the weight integrates
`|beta|²`.

For scheduled calculations, the planner keeps the consistent subset of tones
and zero-total-weight coupling constraints with the largest integrated
strength. A scheduled tone band has weight `|h_band|² ∫|envelope|² dt`, with
each signal integrated over its own nonzero extent inside the outer weighting
window. That window is `[tlist[0], tlist[-1]]` when you build a problem, and
`[0, last pulse end]` otherwise. A short pulse deep in a long solve keeps its
full energy, but the window clips any part outside it. A static coupling band
has weight `|h_band|² T`, with `T` the window's length, so an unknown traced
window makes these weights unknown. A merged constraint with any unknown
contribution has an unknown weight. Equal or unknown weights fall back to the
order of definition. The other bands stay time-dependent, and
`resolved.resolved_frame.plan.residuals` records each one's source, devices,
oscillation frequency and weight.

The planner fixes free frequencies from `reference_freq` in the order in which
the devices are defined. An undriven cluster with exchange coupling therefore
rotates together at one member's reference frequency, and an isolated mode
keeps its own. Coupling bands whose integer weights sum to a nonzero value
come after these reference pins. They remain residuals unless the chosen frame
already makes them static, whatever their integrated strength. This rule
applies only to coupling bands, and multiphoton tones keep their tone
priority. Frame planning removes no Hamiltonian terms.

`chip.describe()` and `sequence.describe()` show the selected frequencies,
accepted tones, pins and residuals. Traced JAX tone frequencies pass through
the plan without conversion to Python scalars.

The planner reads the bands of each operator. For an operator with traced
values, it uses the candidate bands that the stored entries of the operator
and its defined excitation changes allow, and never a traced value (§13). A
dense traced matrix with neither restriction supplies every candidate band.
An operator with numbers is still pruned by its values inside a traced call.
A call with numbers also applies tests on values, which a traced call
cannot apply to a traced value. Where such a test decides, the two calls can
differ in the frame, in the terms of the model or in the lab-frame
Hamiltonian. The known cases are:

- With numbers, the entries of a matrix are its values that are not zero. A
  dense traced matrix from a callback or from `EffectiveTerms` supplies
  every candidate band when neither its stored entries nor defined
  excitation changes restrict it, as `bk.from_array(z * M)` does in the
  example below with a coupling coefficient of 0.03 GHz.
  `z * bk.from_array(M)` keeps the entries of `M`, and
  `bk.compact_operator()` keeps the entries that it receives. For two
  two-level resonators at 5 and 6 GHz with these reference frequencies,
  `Exact()`, `M = 1 ⊗ X` and `z` = 0.03 GHz, the call with numbers and the
  traced `z * bk.from_array(M)` plan the frames (5, 6) GHz with 2
  time-dependent terms. The traced `bk.from_array(z * M)` plans (5, 5) GHz
  with 6 terms, of which four are zero.
- With numbers, a Hamiltonian band whose Frobenius norm is at or below 1e-12 of the norm
  of its operator is no band. A traced operator keeps every band of its
  structure, also one whose value is zero while its derivative is not. For a
  static coupling under `RWA()`, the call with numbers drops the band, so
  the two lab-frame generators differ by the band if `RWA()` keeps it, and
  are equal if `RWA()` rejects it. Under `Exact()` the call with numbers
  leaves the entries of the band in the static term and gives them no frame
  phase. For the pruned band `B` in GHz, in the product basis of the local
  energy levels, the rebuilt lab-frame generator of the traced call minus
  the one of the call with numbers is then
  `ΔK_rc = 2π B_rc (1 - exp(iφ))`, with
  `φ = 2π t Σ_d f_d (n_{c,d} - n_{r,d})`. Here `f_d` is the frame frequency
  of device `d` in the call with numbers, and `n_{r,d}` and `n_{c,d}` are
  its levels in the row `r` and in the column `c`. The bound 1e-12 is on
  the norm of the band, relative to the norm of its operator. The difference
  can reach twice the angular matrix element `2π B_rc`, and it is zero for
  a model that is assembled with `frame="lab"`. A coupling band that the
  call with numbers prunes can constrain the plan of the traced call with
  `frame="auto"`, if the traced call keeps the band and its charge vector
  is not zero. Take one coupling
  operator with a unit `|11⟩⟨11|` term and an exchange of `g` = 5e-13 GHz
  between two two-level resonators at 5 and 6 GHz. Under `RWA()` the
  generator element between `|01⟩` and `|10⟩` is 0 with numbers and
  `2π g` = 3.14e-12 rad/ns in the traced call. With `g (|00⟩⟨11| + h.c.)`
  in place of the exchange, the element between `|00⟩` and `|11⟩` is 0 in
  both calls. Under `Exact()` with `frame="auto"`, the element of the
  lab-frame generator that is rebuilt at 0.5 ns is `-2π g` with numbers and
  `2π g` in the traced call, for both operators. For the exchange under
  `Exact()`, the call with numbers plans the frames (5, 6) GHz and the
  traced call plans (5, 5) GHz. A band of a drive operator
  below the bound is dropped by the call with numbers under both
  approximations. A two-level device with a square drive of amplitude 1,
  of the operator `n + g X` with `g` = 5e-13 and a carrier of 0 GHz, has
  the lab-frame element between `|0⟩` and `|1⟩` equal to 0 with numbers
  and to `2π g` in the call with a traced `g`, during the pulse.
- With numbers, the planner compares the weights of its constraints. A
  weight of the plan is unknown in the traced call: the weight of a
  scheduled tone when its amplitude, its envelope, its time, the amplitude of
  its operator band or the gain of a port network to the port that it feeds
  is traced, and the weight of a static coupling band whose value or window
  is traced. A weight that is a number is used as in the call with numbers.
  Constraints of unknown weight keep the order of definition. One
  two-level resonator with two 40 ns square tones in order, at 5.2 and
  5.0 GHz with amplitudes 0.01 and 0.05, has the frame 5.0 GHz with numbers,
  from the stronger tone, and 5.2 GHz when both amplitudes are traced.
- With numbers, the planner compares frequencies by their values. It
  compares traced frequencies as symbols and never by their values. With
  numbers a tone at 0 GHz is no constraint, and two constraints on the same
  devices and charges with equal frequencies merge and add their weights.
  Constraints on other devices or charges stay apart: two independent
  devices that are driven at 5 GHz keep two constraints. When the chosen
  frame satisfies the constraint of a tone exactly, only the matched
  sideband of the tone loses its carrier phase: a real square `ChargeDrive`
  at the 5 GHz of its resonator under `Exact()` keeps a component at 10 GHz
  in the integration frame. A traced carrier of 0 GHz stays a
  constraint, and two traced frequencies are equal only when they are one
  value of the program. One
  5.1 GHz resonator with one 40 ns square tone of amplitude 0.02 at 0 GHz
  has the frame 5.1 GHz with numbers and 0 GHz when the carrier is traced,
  where the tone has the known weight 0.032. With three tones at 5.2, 5.0
  and 5.0 GHz of amplitudes 0.03, 0.025 and 0.025, the two equal tones add
  to the weight 0.1 and set the frame 5.0 GHz with numbers, and traced
  carriers give 5.2 GHz from the weight 0.072.
- With numbers, the compiler of a port network uses
  `numpy.allclose(gain, 0)`, with the absolute tolerance 1e-8, to select
  the pairs of the cascade and the active sources of a channel, to assign
  the carrier of a channel, to mark the connections of an explicit boundary
  scattering matrix, and to keep the source coefficients of a feedback
  loop. A traced gain always passes as not zero. The test does not cut the
  numerical scattering matrix `S`, which still carries a smaller gain. Take
  two two-level resonators with the reference frequencies 5 and 6 GHz and
  lowering ports of rate 1, cascaded through one arm of a beam splitter with the power
  transmission `η` = 1e-18. With numbers the gain `√η` = 1e-9 counts as
  zero, the pair is not in the cascade, there is no cascade constraint, and
  the frames are (5, 6) GHz. When only `η` is traced, the cascade
  constraint stays and the frames are (5, 5) GHz. The lab-frame generator
  element with the row `|01⟩` and the column `|10⟩` is 0 with numbers and
  `-5e-10 i` rad/ns in the traced call. With one lowering port of rate 1
  after the same arm and a coherent input of amplitude 1 at a carrier of
  0 GHz, the scattering element is 1e-9 and the lab-frame element with the
  row `|0⟩` and the column `|1⟩` is `+1e-9 i` rad/ns in both calls. Now
  put the splitter after one lowering port of rate 1 on a 5 GHz resonator,
  and drive the free input of the splitter with the amplitude 1 at a carrier
  of 0 GHz. Both calls plan the frame 5 GHz, have the same `S` and have no
  cascade Hamiltonian. The call with numbers gives the weak output channel
  no carrier, and the traced call gives it 5 GHz. The lab-frame element
  with the row `|0⟩` and the column `|1⟩` that is rebuilt at 0.1 ns is
  `-2e-9 i` rad/ns with numbers and 0 in the traced call.
- The Hamiltonian that a port network generates is one static term, which
  the planner does not split into bands. With numbers the term is left out
  when each of its elements is at or below the round-off threshold of the
  products of the cascade that form it. A traced call keeps the term when a
  traced value enters these products, also when the value of the term is
  zero. Two identical cascaded lowering ports on one resonator give no
  network term with numbers, and one term of zeros when one rate is traced.
  A traced value that enters none of these products leaves the test as it
  is: with a phase shifter after the second port whose phase of 1 rad is
  traced, both calls have no network term. The threshold can also remove a
  real shift. Two lowering ports of rate 1 on one two-level resonator with
  a phase of 1e-14 rad between them give a network part of the element at
  `|1⟩⟨1|` of 0 with numbers, and of `+1e-14` rad/ns when the phase or a
  rate is traced.

In the cases of the dense traced matrix, the weights and the frequencies, the
lab-frame Hamiltonian is the same, and the frame, the stored states of the
integration frame and the terms of `chip.resolve()` can differ (§4.1). The
pruning of a band by its values, the omission of a cascade contribution,
and a change in the coupling or in the carrier of a driven channel can
change the rebuilt lab-frame Hamiltonian. A pruned band has a norm at or
below 1e-12 of the norm of its operator. A network term of zeros adds a
term and changes no Hamiltonian.

Stationary analyses such as VNA sweeps and steady states use a strict order:
mandatory cascade constraints first, then exchange coupling bands with nonzero
charge vectors that sum to zero, and tones last. A conflicting tone raises the
port form of the distinct-stationary-tone error if an accepted tone already
addresses the same devices, and the exchange-connected form otherwise. Only
non-exchange coupling bands, such as counter-rotating bands retained under
`Exact()`, can stay time-dependent, and they raise the dynamic-Hamiltonian-terms
error.

### 4.5 `reference_freq`: the readout and LO reference

Source: [`quchip/devices/base.py`](https://github.com/quchip/quchip/blob/main/quchip/devices/base.py)

`device.reference_freq` returns the override as defined, in GHz, or `None`. Each
new chip calculation resolves `None` to that chip's dressed transition and
captures the value in its frame record. An explicit value fixes the frame and
readout reference across model changes. When `f_ref` is off the dressed
transition `f_01`, the demodulated `0 -> 1` coherence of an idle device turns
as `exp(-i 2π Δ t)` with `Δ = f_01 - f_ref`. This is idle Ramsey precession.
The integration frame subtracts `f_frame n` from the Hamiltonian (§4.2), and
demodulation removes the rest, `f_ref - f_frame` (§8). Under `"rotating"` the
Hamiltonian takes all of `f_ref`, and under `"lab"` the demodulation does.

The reference is a frame and readout reference only and does not detune
drives. The drive carrier is a separate choice, so a real LO error must also
set the drive frequency. The value is in ordinary GHz, tracked (a change
invalidates engine caches), and JAX-traceable, differentiable and sweepable.

## 5. Frame tracking in the engine

Source: [`quchip/engine/assembly.py`](https://github.com/quchip/quchip/blob/main/quchip/engine/assembly.py)

The engine does not rotate whole expressions symbolically. It tracks phases
band by band, and this band decomposition is the frame-tracking mechanism.

### 5.1 Single-device operators

The engine decomposes a local operator into bands with weight

```text
w = col - row
```

In the chosen frame, that band gets phase

```text
exp(-i 2π w * f_frame * t)
```

With this phase, the engine knows which part of `a + a†`, `i(a† - a)`, or an
observable still rotates.

### 5.2 Two-device couplings

The engine decomposes a two-body operator into bands labeled
`(delta_a, delta_b)`. Each value is `column - row` in that device's isolated
energy basis, opposite to the level change. Lowering has positive weight, so
`ab` has band `(1, 1)`. That band gets phase

```text
exp(-i 2π (delta_a * f_frame,a + delta_b * f_frame,b) * t)
```

If that effective frequency is zero, the band stays static in `H0`. Otherwise,
it becomes an explicit time-dependent term.

### 5.3 Model time dependence and scheduled control

`DeviceModel.time_terms()` and `CouplingModel.time_terms()` return
`TimeDependentTerm` values for physics that exists without a scheduled pulse.
Each term pairs a local operator with a `TimeCoefficient`, and the engine
projects, band-decomposes and frames it like other Hamiltonian terms. Local
eigenbasis projection uses the device's own static Hamiltonian at the solve's
operating point, and these terms are projected into that fixed basis. quchip
does not construct an instantaneous moving basis.

Scheduled control stays drive-owned. Its finite-duration envelope and carrier
produce a drive modulation only after `QuantumSequence.schedule()`.
`Envelope.value(local_time)` defines the local complex I/Q shape, and
scheduling owns the pulse start, carrier and global phase. You can therefore
place and phase-rotate one shape without changing its physics definition.

A pulse scheduled without `freq` takes its carrier from the line's drive class.
A class that sets `carrier_harmonic = k` gets the carrier
`k · chip.freq(device)`, where `chip.freq(device)` is the dressed `0 -> 1`
frequency of the line's device with the other devices in level zero (§3.5). In
the rotating frame at `chip.freq(device)`, this carrier makes the drive's
weight-`k` bands static. With an explicit `reference_freq`, the selected
weight-`k` partner turns as `exp(2πi k (chip.freq(device) - reference_freq) t)`
instead, and its Hermitian partner with the opposite sign. `ChargeDrive`,
`PhaseDrive` and the extension guide's `ChargePhaseDrive` set `k = 1`. `TwoPhotonDrive` sets `k = 2`, the zero-detuning
Kerr-cat pump of the static model, without pump-induced Stark shifts. quchip
warns with the chosen carrier once per line in each sequence. Drives without a
defined or inherited `carrier_harmonic`, such as flux and coupling drives, and
coherent inputs keep a baseband pulse. `freq=None` gives a baseband pulse on
every line: the envelope without carrier modulation, through the drive's
own I/Q mapping. `freq=0.0` is a carrier at zero frequency. It follows its
frame: on a charge line its carrier phase `p`, from `phase=` and `vz()`,
scales a real envelope by `cos p`, and `RWA()` keeps both of its partners
(§6.2). The automatic carrier is evaluated when the pulse is scheduled. It
follows traced parameters only when the scheduling runs inside the
differentiated function, and rebinding a sequence keeps it.

Each carrier pulse follows the phase reference of one device, its frame.
`QuantumSequence.vz(device, θ)` emits no pulse but adds θ to the phase of every
later carrier pulse in that device's frame, on any line ([McKay et
al.][mckay]). For a transverse pulse at a positive carrier under `RWA()`,
`pulse(φ + θ) = R_z(θ) pulse(φ) R_z(−θ)` with `R_z(θ) = exp(−iθZ/2)`, so
`vz(θ)` acts on the qubit as `exp(+iθZ/2) = R_z(−θ)`, and the later pulses
track the rotated frame. A gate `R_z(θ)` is `vz(−θ)`. A negative carrier
conjugates the envelope phase (§6.2) and reverses the sign. The frame defaults to the device that the pulse's line drives. A
cross-resonance tone runs on the control's line at the target's frequency, and its
phase sets the axis of the target's conditional rotation, so the pulse names
the target as its frame with `frame=`. Baseband pulses have no carrier and
follow no frame.

A pulse whose frame is its line's target takes kθ instead of θ, where k is the
drive's `carrier_harmonic`. With `U = exp(iθ n)` on the target, the co-rotating
term `ε exp(iφ) a†^k + h.c.` goes to the same term with phase `φ + kθ`, so a
`TwoPhotonDrive` pump after `vz(cavity, θ)` takes 2θ. This equivalence holds
for the co-rotating Hamiltonian under `RWA()`. Under `Exact()` the
counter-rotating partner does not transform the same way, and transmon
operators with higher excitation-number bands also break it. Drives without a
defined `carrier_harmonic`, coherent inputs, and pulses in another device's
frame keep the θ shift. Such a pulse can need more, for example a two-photon
pump made by doubling another device's reference. Add the missing phase
explicitly.

A pulse's `detuning` δ offsets its carrier from `freq`, referenced to the pulse
start `t0`. The delivered complex signal, whose real part drives the line
(§6.2), is

```text
x(t) = E(t - t0) exp(iφ) exp(-2πi f t) exp(-2πi δ (t - t0))
```

`freq` stays the frame frequency, so the pulse is the same in that frame at
every start time. A carrier at `freq = f + δ` is a fixed oscillator instead:
relative to the frame at `f`, its phase at the pulse start is `φ - 2πδ t0`, so
its rotation axis turns when the pulse moves. Scheduling owns the offset, as it
owns the carrier, so every envelope supports it.

## 6. Approximation strategies

Sources: [`quchip/approximations.py`](https://github.com/quchip/quchip/blob/main/quchip/approximations.py), [`quchip/engine/approximations.py`](https://github.com/quchip/quchip/blob/main/quchip/engine/approximations.py)

The chip owns one explicit approximation strategy. `Exact()` keeps every term
of the finite-dimensional Hamiltonian as defined. `RWA()` applies the engine's
first-order structural rotating-wave reduction to static interactions and
scheduled drives. Devices, couplings and drives have no RWA policy of their
own.

A chip that sets no approximation uses `RWA()`, which applies its index rule
to every device. On a `Fluxonium`, and on an `EigenbasisDevice`, whose
spectrum is arbitrary, the energy-level index need not count excitations, so
the rule can discard near-resonant exchange. A chip with one of these devices
that sets no approximation warns with an `AccuracyWarning` when it has a
coupling or effective terms, and an explicit `approximation` removes the
warning. `RWA()` keeps every operator band of a single-device drive and does
not filter the operator of a port, so a drive line on a device or a port
network alone does not bring the warning. Copies of the chip do not warn.

`Chip.unresolved_hamiltonian()` keeps the static interaction as defined. Engine
assembly band-decomposes each interaction and applies the strategy, and
`Chip.hamiltonian()` is rebuilt from the same canonical terms, so inspection
and simulation share one decision path. A retained band with zero frame
frequency stays in `H0`, and every other retained band is an explicit
time-dependent term. Under `RWA()`, rejected bands become advisory
`DroppedTerm` records.

Default `RWA()` counts energy-level indices, not energy: it keeps the bands
whose weights sum to zero. For uneven spectra such as fluxonium, this can
discard near-resonant transitions. Use `Exact()` or an explicit
`RWA(keep_bands=...)` selection to retain them. On a `ChargeBasisTransmon`
some charge elements between levels that are not neighbours, such as
`0 <-> 3`, are small in the transmon regime and are not zero (Koch et al.,
Eqs. 3.4-3.5), and `RWA()` drops their bands in a coupling to a mode through
`a + a†` or `i(a† - a)`. At zero offset charge the elements between levels of
equal parity, such as `0 <-> 2`, are zero. For `E_J/E_C = 50`, `|<0|n|3>|` is
3.6% of `|<0|n|1>|`. A resonator that is swept through the `0 -> 3`
transition then has an avoided crossing of about `2 |g <0|n|3>|` under
`Exact()` and a level crossing under `RWA()`, and the dropped-band warning
reports the discarded band. Use `Exact()` when a coupled mode is near such a
transition or when `E_J/E_C` is small. `keep_bands` replaces the
default selection. Each tuple follows the operator's support order and uses
energy-index weights `column-row`, with positive weight for lowering. Every
tuple must include its negated partner, so the retained Hamiltonian keeps its
adjoint pairs, and invalid selections raise.

A rotating-wave approximation needs the discarded oscillations to dominate the
relevant matrix elements and the pulse bandwidth. The structural mask gives no
universal error bound. Compare with `Exact()` and converge the finite model
when those scales are not well separated.

For a static interaction, each dropped record selects the entry with the
largest `|V|²/ΔE`, using `ΔE = |E_col - E_row|` from the resolved isolated
spectra. Its `amplitude` is `|V|` and its `frequency` is that entry's `ΔE`,
both in GHz and independent of the frame. A nonzero resonant entry has zero
detuning and an infinite perturbative scale, and zero entries contribute no
shift. The separate `frame_frequency` records the absolute carrier in the
chosen frame. General time-dependent terms report only that carrier, since
their coefficients can supply other frequencies and amplitudes.

On concrete evaluations, the comparison skips bands whose Frobenius norm
is at most `1e-12` of the interaction norm. Among the remaining bands,
`RWA()` warns once per interaction about a nonzero discarded resonant entry or a discarded
entrywise scale above the largest retained off-diagonal scale. The comparison
uses zero if no retained off-diagonal band contributes. The warning names
the largest discarded band and its adjoint. An explicit coupling term that
vanishes at the band tolerance has its own warning. A retained effective
term can still couple the same devices (§10.5). A resolved snapshot,
or the cached static model of chip analysis, reports the warnings of its own
approximation once. The comparison is a heuristic, not an error bound: it omits
interference, accumulated shifts, populations and pulse spectra. Traced values
skip the check, and the diagnostic fields stay traceable, with piecewise
derivatives where the maximizing entry changes.

### 6.1 Static operator bands

For `Capacitive` between two Fock devices (§2.2):

- `a†b + ab†` has total excitation weight zero and stays under `RWA()`
- `ab` and `a†b†` have total weights `+2` and `-2`, and `RWA()` removes both

`RWA()` rebuilds the retained bands of the complete form as defined in the
engine. A coupling supplies no alternative RWA operator or retention hook. The
mask depends only on integer band offsets, so it stays concrete when operator
parameters are JAX tracers.

The engine decides static or dynamic for each band, not for each coupling. In
a shared frame, with several devices detuned to a common reference, a
coupling's counter-rotating band can have a nonzero carrier while its
co-rotating band is frame-static. The engine evaluates each band's carrier
independently, so a shared frame never suppresses the counter-rotating band's
true rotation. With `Exact()`, the engine drops no band, and every non-static
band stays at its own frame frequency.

### 6.2 Driven operator bands

For a single-tone drive channel with complex envelope `s(t)`, the engine forms
the real lab-frame field

```text
Re[s(t) * exp(-i 2π f_drive t)]
```

and combines it with the operator bands. `Exact()` keeps both co-rotating and
counter-rotating pieces. `RWA()` keeps the conventional partner for each
excitation band and drops its counter-rotating partner. The kept partner is
the signal band whose frequency has the sign of the excitation change, for
either sign of `f_drive`. Since `cos(-ωt + φ) = cos(ωt - φ)`, a carrier at
`-f` drives the same transition as `+f` with the conjugate phase. A traced
carrier keeps the same partner through a 0/1 weight on both bands.

A signal band at exactly zero frequency has no counter-rotating partner: both
halves of `Re s(t)` are equally resonant. `RWA()` keeps both, so a pulse whose
carrier is zero (`freq=0.0` with no detuning, or `freq + detuning = 0`) gets
the complete real field `Re s(t)` on each retained excitation band, the same
drive term as `Exact()`. Static bands and operator bands that `RWA()` removes
stay removed. On a line that drives with `Re s(t)`, such as `ChargeDrive` or
`TwoPhotonDrive`, an envelope `A(t) + iB(t)` with carrier phase `p` gives the
real waveform `A cos p − B sin p`. The phase `p` adds `phase=`, the
accumulated `vz()` and, for `freq + detuning = 0`, the term `2π δ t₀` of a
detuning `δ` at the pulse start `t₀`. A real envelope at `p = 0` gives the
`freq=None` pulse, and at `p = π/2` the pulse does not drive. A phase change
at zero frequency changes the waveform and is not a Z rotation. Lines with
another I/Q mapping, such as `ChargePhaseDrive`, keep their own map. The rule
is the same for concrete and traced frequencies and in batches.

A carrier near zero but not zero keeps one partner, so under `RWA()` the
Hamiltonian jumps at `f_drive = 0`. On a 50 MHz mode, a Gaussian pulse of
20 ns and amplitude 0.02 gives `P1 = 0.276` at `freq=0.0` and `0.085` at
`freq=1e-6`. At exactly zero, a JAX derivative with respect to the carrier
holds the selection fixed. The derivative of the RWA Hamiltonian itself is
not defined there. The dropped partner is detuned from its transition by
about the transition frequency, so the RWA holds only when that detuning is
much larger than the drive's matrix elements and bandwidth. When it is not,
use `Exact()`, whose result is continuous through zero.

`ChargePhaseDrive` (in the extension guide) maps `I` to the charge operator
and `Q` to the phase operator, `H = I Q_c − Q P`, where `s = I + iQ` is the
delivered analytic signal, envelope and carrier together. With the Fock
operators `Q_c = i(a† - a)` and `P = a + a†` this is `i(s a† - s* a)`: a positive
carrier drives the resonant sideband at twice the rate of `ChargeDrive`, with
the same phase convention, and the drive has no counter-rotating term. In
general an upward transition `l -> u` couples to `s` with the weight
`(<u|Q_c|l> + i<u|P|l>)/2` and to `s*` with `(<u|Q_c|l> − i<u|P|l>)/2`. For
`H = 4E_C n² + V(φ)` and `P = φ`, the commutator `[H, φ] = −8iE_C n` gives
`<u|n|l> = +i (E_u − E_l)/(8E_C) <u|φ|l>`, so with `[φ, n] = +i` the resonant
weight is the larger one on every upward transition. The other sideband
cancels only where `<u|Q_c|l> = +i <u|P|l>`. Charge-basis transmons and
fluxonia couple both sidebands with their own weights, and flux-tunable
transmons generally do too.

Weight-zero bands keep the complete real signal, including DC and oscillating
longitudinal modulation, with no raising and lowering split. On every band,
`freq=0` and a carrier-free signal (`freq=None`) agree when they deliver the
same real envelope: no detuning and no carrier phase.

`FluxDrive` uses the target's `flux_coupling_operator()`. Duffing and
flux-tunable transmons use the energy-level index. Fluxonium uses phase, which
generally has both diagonal and transverse energy-basis components, and the
transverse components follow the sideband selection above. Arbitrary
nonlinear signal programs keep their waveform as defined when the engine cannot
infer a first-order carrier partner.

### 6.2.1 Rotation angle of a resonant pulse

Sources: [`quchip/control/envelopes.py`](https://github.com/quchip/quchip/blob/main/quchip/control/envelopes.py), [`quchip/analysis/chip_analysis.py`](https://github.com/quchip/quchip/blob/main/quchip/analysis/chip_analysis.py)

Take a dressed transition `i -> f` with the drive matrix element
`m = <f~|D|i~>` of §9.1, and a carrier at the transition frequency. In the
frame of the transition, `RWA()` keeps

```text
H~/h = (s(t) m σ+ + s(t)* m* σ-) / 2,    σ+ = |f~><i~|
```

where `s(t)` is the complex envelope, with the phase of `schedule()`. When the
phase of `s` stays constant, the pulse rotates the transition by

```text
θ = 2π |m| |∫ s dt|
```

about the axis `(cos α, sin α, 0)`, with `α = arg(s m)` and `|i~>` at `+z`. On
the `0 -> 1` transition of an isolated Duffing transmon, the charge drive has
`m = i`, so a real π pulse gives `−iY` and an envelope phase of `π/2` gives
`iX`. Dressing changes `m` slightly, and other transitions have other
elements, such as `m = i√2` for `1 -> 2`. The phase of `m` depends on the
device kind. On an isolated `ChargeBasisTransmon`, whose charge operator and
eigenvectors are real, `m` is real, and a real π pulse of positive amplitude
gives `−i sgn(m) X`. When the phase changes during the pulse, as for DRAG with a nonzero `beta`, time ordering first contributes at
second Magnus order, and the area alone then does not set the gate. Detuning,
leakage to other levels and the counter-rotating terms of `Exact()` also change
the rotation.

`Envelope.area()` returns `∫_0^τ E(t) dt` at the envelope's amplitude `A`.
The built-in envelopes use closed forms:

| Envelope | Area |
|---|---|
| `Square` | `A τ` |
| `LinearRamp` | `A (τ - τ_r/2)` |
| `Gaussian` | `A σ √(2π) erf(N_σ/√2)`, with `σ = τ/(2 N_σ)` |
| `GaussianDRAG` | the `Gaussian` area, because the derivative quadrature integrates to zero |
| `GaussianEdge`, `SquareWithGaussianEdges` | `A (τ - 2τ_e) + A σ √(2π) erf(√2 N_σ)`, with `σ = τ_e/(2 N_σ)` |

Other envelopes use 16-point Gauss-Legendre quadrature between consecutive
sampling times, with `0` and `τ` added. The quadrature is traceable, and its
accuracy depends on how well the sampling times resolve the envelope.

`Chip.rotation_amplitude(transition, line, envelope, angle=π)` returns
`A = θ / (2π |Σ_l m_l H_l(f)| |a|)`, where `a` is the area at unit amplitude,
`m_l` the dressed matrix element of line `l`, and `H_l(f)` the transfer of the
signal chain from the scheduled line to line `l` at the dressed transition
frequency `f`. A line without transforms has `H = 1` on itself alone. With
`s_l = H_l s` and `s ∝ exp(-2πi f t)`, the resonant raising term of
`Σ_l Re(s_l) D_l` is `(A/2) Σ_l H_l m_l`, without a conjugate on `H_l`. The
method finds `H` by passing the tone `exp(-2πi f t)` through the chain: a gain
`g` gives `g`, a delay `Δt` gives `exp(2πi f Δt)`, and crosstalk adds
`β exp(iθ) exp(2πi f Δt)` on the victim line. Every transform that acts on
the tone must set `linear_time_invariant`, else the method raises.
Differential delays between interfering paths, or dispersive filtering, can
make the effective drive phase vary during the pulse, so the seed is rougher
there. The result is a starting point for a calibration.

### 6.3 Exact excitation spaces in pulse solves

Source: [`quchip/engine/pulse_space.py`](https://github.com/quchip/quchip/blob/main/quchip/engine/pulse_space.py)

Deterministic pulse solves use an exact excitation space when the initial
support and the complete generator prove it invariant. The planner closes that
support under every retained Hamiltonian term, delivered drive, jump and
no-jump product, and it checks the local algebra as defined before global
embedding. Scalar zeros and small numerical entries do not prove
conservation. For a Lindblad model, invariance requires `Q L_k P = 0` and
`Q (-i H - sum_k L_k† L_k / 2) P = 0`, where `Q = I - P`. The implementation
conservatively checks Hamiltonian, jump and no-jump support separately.

Unknown support selects the full product route, with a memory check before
assembly. A ket traced by `jax.jit` has unknown support. `chip.bare_state()`
stays a constant when it depends on no traced value, but a level of a device
that solves in its native basis follows that device's traced parameters. A
label or `chip.compact_state(...)` keeps its support in every case. Dense
compact operators that cannot fit in memory also select the full route. A
batch proves one space from the initial states of all its points, or it uses
the full route. The calculation never introduces an excitation cutoff on its
own (§6.4 describes an explicit cutoff).

Downward jumps can add the vacuum to an initially one-excitation space, and
coherences between those sectors stay quantum amplitudes or density-matrix
entries. Complete collective channels stay summed before their dissipators are
formed. Occupied input fields add raising support, and an explicit zero
thermal occupation keeps that support for rebinding.

Cascaded ports add the Hamiltonian that they generate (§3.3.2) as `P H_gen P`.
quchip forms the product of each port pair on the joint support of the two
ports and then gathers it onto the space. A product of ports already restricted
to the space would drop each intermediate state outside it. For example, two
cascaded resonators without dissipation keep only the one-excitation sector,
and their exchange passes through the vacuum.

`RWA()` alone does not make a pulse eligible. A transverse microwave drive
changes the excitation number, even at zero envelope amplitude. Exchange and
longitudinal flux modulation can preserve a small space, and so can an
`Exact()` model with conserving interactions. Counter-rotating pair terms can
keep parity, usually a much larger space. Stochastic trajectory solvers keep
their full product route. Native solvers require nonscalar spaces, so a
one-state closure adds another physical sector and closes the generator again.

`result.stats["excitation_reduction"]` records the dimension, totals, full
dimension, and the proof or fallback reason, and `result.dims` keeps the
physical local dimensions. Populations, measurements, reduced states and
channel calculations work on compact coordinates. Native `states`, `state()` and
`final_state` expand lazily and refuse allocations that cannot fit.
`chip.compact_state(...)`, which gives dressed labels or, with
`dressed=False`, bare products, and `result.compact_state(t=None)` give
reusable states without expansion. Their maps capture the local energy bases,
so replay requires the same bases. Explicit inputs keep the integration-frame
convention of §4.2, with no hidden phase transformation.

### 6.4 Excitation cutoffs

Sources: [`quchip/cutoff.py`](https://github.com/quchip/quchip/blob/main/quchip/cutoff.py), [`quchip/engine/sectors.py`](https://github.com/quchip/quchip/blob/main/quchip/engine/sectors.py),
[`quchip/engine/pulse_space.py`](https://github.com/quchip/quchip/blob/main/quchip/engine/pulse_space.py)

An approximation selects Hamiltonian terms, and a space policy selects the
product energy labels that a calculation keeps. `ExcitationCutoff(max_total=K)`
keeps every label whose levels sum to `N = sum_i n_i <= K`. It counts levels,
not energy, so it is not an energy window. Set it with `Chip(..., space=...)`
or `chip.with_space(...)`, and remove it with `chip.with_space(None)`. Clones,
parameter rebinding, serialization and fitted chips keep the policy, and
quchip never selects or changes a chip's policy itself. Without a policy, the
stationary VNA workflows can truncate their own solve and warn (§6.5).

With the projector `P` on the retained labels, the truncated model is

```text
H_K(t) = P H(t) P,    L_K = P L P,
d rho/dt = -i [H_K(t), rho] + sum_k D[L_K,k] rho.
```

The cutoff removes labels and changes no matrix element between retained
labels, so the counter-rotating elements of `Exact()` between retained sectors
stay. A network-generated Hamiltonian (§3.3.2) enters as `P H_gen P`. The
engine forms each port pair's `(L_d† c L_u - h.c.) / 2i` on the pair's joint
support before it projects. Two raising ports therefore keep their exchange
`|01> <-> |10>` at `K = 1`, although it passes through `|11>`. For lowering
ports, `P H_gen P` equals the composition of the projected ports. The
dissipators use the projected jumps, so the truncated model preserves the
trace. A label at `N = K` has no thermal excitation jump, because the
projection removes the jump together with its no-jump term.

The static changes of `N` decide which retained totals mix. quchip connects
the totals `0..K` by these steps without leaving `[0, K]`, and each connected
class is one block of `P H_0 P`. `Exact()` capacitive pairs change `N` by `0`
and `±2`, so they give the parity classes `{0, 2}` and `{1, 3}` at `K = 3`.
Unknown changes give one class.

For a cascade the changes come from both ports after all earlier operator
projections. If the upstream port has weight `u` and the downstream port
weight `d`, the generated Hamiltonian carries `±(u − d)`. For example, the
swap in §3.3.1 gives a raising port on b. Cascading it into a lowering port
on c couples `|000>` to `|011>`, so `K = 2` keeps both totals in one block.
For two-level devices at 5, 5.5 and 7 GHz and rates 0.25 and 0.14/ns,
the matrix element has magnitude `J = sqrt(0.25 × 0.14)/(4π)` GHz.
The vacuum energy drops by `(sqrt(12.5² + 4 J²) − 12.5)/2` GHz and the
b transition rises from 5.5 to 5.5000177312 GHz. At `K = 1` the pair
cannot be created. Two raising ports instead give exchange at either cutoff.

Labeled static calculations diagonalize the classes that hold their labels (§9),
and a label with `N > K` raises. `Chip.dress()` and the methods built on it
raise, because their results index the full product space. `chip.resolve()`
and `chip.hamiltonian()` act on the retained labels, in the order of
`resolve().excitation_space`. `fit_a_dress(evaluator="full")` fits the
truncated model, and `max_hilbert_dim` bounds each class that a target
diagonalizes.

Deterministic `sesolve` and `mesolve` solves on QuTiP and dynamiqs evolve the
truncated model. The planner of §6.3 closes the initial support inside
`[0, K]`. Unknown support, and batch points that prove different spaces, use
every retained label. The budget couples all devices, including devices
without interactions, so a limited chip's solve is never partitioned and
`chip.partition()` raises.

A label `initial_state`, or an omitted one, starts from the eigenvector of
`P H_0 P` assigned to the label (§9). This state belongs to the approximate
model and changes with `K`. Supplied states must lie inside the cutoff. A
label or `CompactState` with `N > K` raises, and so does a native state with
more than `1e-20` of its weight on `N > K`. quchip treats a smaller residue as
basis-conversion round-off: the solve drops it and does not renormalize the
state.

`result.stats["excitation_reduction"]` adds `cutoff`, `cutoff_dimension` (the
number of retained labels) and `boundary`. The boundary holds the retained
totals from which one Hamiltonian term, drive, jump or no-jump product can
reach `N > K`. `quchip.check_truncation(result)` adds the key
`ExcitationCutoff(K)`. Its value is the largest sampled population in the
boundary totals, and a value above `threshold` warns. The projector onto these
totals is diagonal in the product labels, so no frame changes it, and the
check reads it from the diagonals of the saved states. Unknown changes make
this check unavailable, with a warning, and the per-device level checks
remain. The boundary population is a sampling heuristic, not an error bound:
it ignores coupling strengths and detunings, and it can miss excursions
between samples.

To check convergence, compare frequencies, populations, phases and gradients
at increasing `K`, and check the local level truncation separately with more
`levels` at a fixed `K`. Convergence in `K` need not be monotone. Take two
`Exact()` resonators at 5 and 6 GHz with three levels each and `g = 0.1` GHz.
The 5 GHz mode's first frequency is 4.990098, 4.991007 and 4.989186 GHz at
`K = 1, 2, 3`. At `K = 1`, no retained label pairs with the vacuum, so the
value equals the RWA value. An observable that reads labels up to total `N`
keeps one step of the largest static change `δ` from each label only for
`K >= N + δ`. This bound is a minimum for one-step coverage, not a convergence
criterion. A dispersive shift reads `N <= 2` with `δ = 2`. For the transmon
and resonator of the `ExcitationCutoff` docstring example, it is +2.261 MHz at
`K = 3` and -1.136 MHz at `K = 4`, against -1.137 MHz without a cutoff.

Under an active cutoff, workflows that need the full product space or a local
neighborhood raise, and each message names `chip.with_space(None)`. They are
`VNA.sweep()`, `VNA.resonances()`, stochastic trajectory solvers,
`eliminate()`, `eliminate_spectators()`, `active_patch()`,
`fit_a_dress(evaluator="local")` and `chip.partition()`. `steadystate()`, `VNA.finite_power()`,
`VNA.measure()`, `VNA.output_spectrum()`, `VNA.g1()` and `VNA.g2()` solve the
truncated model (§6.5). A cutoff with `K >= sum_i (d_i - 1)` keeps every label,
so it is inactive and changes no calculation. The classes and spaces depend
only on structural excitation changes, so they stay fixed under JAX tracing.
Traced class blocks use differentiable eigensolves, with the derivative
conditions of §9.

### 6.5 Stationary states on excitation sectors

Sources: [`quchip/dynamics/sector_stationary.py`](https://github.com/quchip/quchip/blob/main/quchip/dynamics/sector_stationary.py),
[`quchip/dynamics/_sector_stationary.py`](https://github.com/quchip/quchip/blob/main/quchip/dynamics/_sector_stationary.py),
[`quchip/dynamics/measurement.py`](https://github.com/quchip/quchip/blob/main/quchip/dynamics/measurement.py),
[`quchip/dynamics/vna.py`](https://github.com/quchip/quchip/blob/main/quchip/dynamics/vna.py)

`steadystate()`, `VNA.finite_power()`, `VNA.measure()`,
`VNA.output_spectrum()`, `VNA.g1()` and `VNA.g2()` solve one stationary state
at each grid point (§8.1, §8.2). For the vacuum of a chip that conserves
the total excitation `N`, the linear response to a weak probe needs only
`N = 0` and `N = 1`. A finite probe or pump couples adjacent sectors and can
reach higher `N`. The sector route projects the model onto `N <= K` (§6.4).
Under the conditions below, only the drive connects the retained space to
higher sectors, through the step from `N = K` to `N = K + 1`.

This sector route applies when the static model conserves `N`, every port
lowers `N` by one, and every other channel lowers `N` by one or conserves it.
The inputs must be vacuum apart from coherent tones at one frequency, and the
chip must have no thermal device occupation, output network or retained mode
response. In `finite_power()` and `measure()`, a pump must have the probe
frequency. All values must be concrete. Other chips, and calls under JAX
tracing, use the stationary engine, which solves the compact model under an
explicit cutoff and the full product space otherwise.

In the frame of the tones, `H' = 2π (H - E_0 - f N)`. Port `k` receives the
coefficient `c_k = sum_i S_k,i beta_i h_i(f)` from the inputs `i`, with each
amplitude `beta_i` in the physics convention (§8.1) and `h_i` its inbound
transfer. With lowering channels `L_k` and conserving channels `C_m`, the
generator is

```text
G(X) = A X + X A† + sum_k L_k X L_k† + sum_m C_m X C_m† + [W - W†, X],
A = -i H' - (1/2) sum_k L_k† L_k - (1/2) sum_m C_m† C_m,   W = sum_k conj(c_k) L_k.
```

The solver stores the blocks `X_NM` with `N, M <= K` and never forms the
product space. It replaces the vacuum equation by `Tr X = 1` and writes
`X = |0><0| + Δ`, so the residual is relative to the probe's correction
instead of the vacuum population. The error of `Δ` still grows with the
condition number of the generator, which is large when a state relaxes slowly.
For the dark pair below at `K = 2`, the relative error of `Δ` is `3e-11` at
`|beta| = 0.1` and `1e-7` at `|beta| = 3e-5`. A preconditioned restarted
GMRES solves for `Δ`, and a solve whose relative residual stays above `1e-8`
raises.

If the lowering channels empty every state of each sector `N >= 1`, the
stationary state is unique. Each state then has a lowering jump, so the support
of every stationary state holds the vacuum, and two stationary states with
orthogonal supports cannot exist. This holds for any Hamiltonian, probe and
conserving channels. The solver compares the smallest eigenvalue of
`sum_k L_k† L_k` in each sector with `δ`, which is `1e-6` of the largest decay
rate. Above 1024 labels, it uses a lower bound of that eigenvalue: the larger
of the Gershgorin bound and the smallest diagonal entry of the single-device
channels. Without a drive the vacuum is stationary, so when this test passes,
`steadystate()` solves nothing and returns the vacuum on the labels with
`N <= 1`. The frame map `U(t)` keeps `|0><0|`, so the vacuum is also the
stationary state of a frame in which the resolved Hamiltonian is not static,
where the backend's solve raises. When the test fails, `steadystate()` solves
the backend's stationary Liouvillian. On the sector route, the `steady_state`
of an `output_spectrum()`, `g1()` or `g2()` result reports `nullity=1` when the
test passes and `None` when it fails.

When a sector fails this test, a dark state is possible, and the solver starts
again from a fixed generic full-rank state. The equations do not fix the
weight on a second stationary state, so the two starts usually end with
different weights on it. If the two corrections `Δ` differ by more than `1e-6`
of the first, both solves continue to a relative residual of `1e-15`. If they
still differ, the call raises, because the truncated model has more than one
stationary state or one that the solve cannot resolve. Agreement is evidence
of one stationary state, not a proof: a model can give both starts the same
limit, e.g. when a start such as the maximally mixed state shares a symmetry
of the model. Two resonant qubits on one channel `σ_1 + 2 σ_2` have the dark
state `2|10> - |01>`. The probe reaches it only through `|11>`, so `K = 1`
raises and `K = 2` has one stationary state. At `K = 2`, the dark state empties
at a rate of order `|beta|^2`, and the call raises at `|beta| = 1e-5`. With a
decay of `1e-6 / ns` on each qubit, `|beta| = 1e-6` gives the state of a dense
solve to `2e-10`.

The noise spectra solve `(G + i 2π f) Y = B` with `Tr Y = 0` on the same
blocks, with the sign of `stationary_resolvent()` (§8.2). Because
`R_f(B†) = R_{-f}(B)†`, each output also solves at the negative of every
offset, and the symmetric default grid of `measure()` reuses its own points.
Mode amplitudes and photon numbers evaluate the devices' own `a` and `n` on the
retained labels. Every mode is solved in the probe frame, so
`mode_frequencies` holds the probe frequency, as on the harmonic route, and a
channel that couples modes at different frequencies is static.

`output_spectrum()` sends these spectra through the outbound reference of its
port, as `measure()` does. Its fluxes read the output field
`b = h(f) (b_bg I + L)`, where `b_bg = sum_i S_k,i beta_i h_i(f)` is the
coherent field that the inputs carry to the port and `h` is the outbound
transfer. `g1()` and `g2()` evolve `b_in rho` and `b_in rho b_in†` under
`G`, without the trace constraint, and read `b_out†` and `b_out† b_out`. As on
the product space, they raise for an amplifier or a thermal field.

Under `chip.with_space(ExcitationCutoff(max_total=K))`, `K` is the chip's, and
the call does not check it. Without a cutoff, with `options=None` and more than
64 product states, the methods choose `K`: they start at `K = 2`, solve the
whole grid, and solve it again at `K + 1`. At every grid point, they compare:

- in `finite_power()` and `measure()`, the output means, mode amplitudes and photon numbers, and in `measure()` also the noise spectra at every offset when `N <= K + 1` has at most 1024 labels;
- in `output_spectrum()`, its spectra at every offset and its fluxes;
- in `g1()` and `g2()`, the raw correlations at every delay and the two intensities.

`steadystate()` needs no `K`, because the vacuum is exact. For two values `a`
and `b` of one quantity, the change is `|a - b| / (max(|a|, |b|) + 1e-3 m)`,
where `m` is the largest value of that quantity on the grid. The floor gives an
absolute tolerance of `1e-9 m`. In `finite_power()` and `measure()`, one value
holds all ports at one grid point. There `|.|` is the Euclidean norm, or the
Frobenius norm of the IQ matrix at one noise offset. This joint criterion does
not check a port whose values are much smaller than the others' to its own
size. If any change is above `1e-6`, `K` increases by one. The result is the
solve at `K + 1`, the larger cutoff of the passing pair, which is already
solved. In `measure()`, when the noise spectra were not compared, it is the
solve at `K`, which has them. `measure()` with noise first runs the ladder on
the means and mode values alone, which are cheap, and starts the full ladder
at the smaller cutoff of the first pair whose means agree. A full pass needs
the means to pass, so this start keeps the same first passing pair for
converged solves. One warning per call
gives the kept cutoff and the result of the check. If `K + 1` does not fit in
memory, the check does not run, the result is the solve at `K`, and the
warning says so. If `K` reaches the largest total,
the solve is exact and the call does not warn. `options={}` solves the
backend's stationary Liouvillian, on the full product space when there is no
cutoff.

The check measures the change from `K` to `K + 1`. Neither this change nor
the weight on `N = K` bounds the error. Take a resonator `a` with port decay
`0.05 / ns` and a jump `a³ b†³` at the same rate into a slow mode `b`. At
`K = 2`, the weight on `N = 2` is `5e-4` and the jump vanishes on every
retained state. In the full space the probe can reach `|3,0>`, and the jump
moves population to `|0,3>` within `N = 3`. Population accumulates in `b`
and shifts `a` through their cross-Kerr coupling. The resonant ratio changes
from `-0.997` at `K = 2` to `-0.814` in the full space. The automatic route
passes at the pair `K = 4, 5` and keeps `K = 5`, at `2e-10 |beta|` from the
full solve.

Diagnostics report `excitation_cutoff`, `cutoff_choice` (`"explicit"` or
`"automatic"`), `retained_dimension`, the weight on each total, and the
residuals and state errors of the solves. An automatic choice adds
`cutoff_check`. Under an explicit
cutoff, the stationary engine reports `excitation_cutoff` and
`retained_dimension` with its own diagnostics. Every result also records its
route (§6.6).

### 6.6 Solve routes

Sources: [`quchip/dynamics/routes.py`](https://github.com/quchip/quchip/blob/main/quchip/dynamics/routes.py),
[`quchip/engine/routes.py`](https://github.com/quchip/quchip/blob/main/quchip/engine/routes.py)

One planner chooses how each stationary calculation solves. `VNA.resonances()`
returns the `SolveRoute` in `result.route`. For `VNA.sweep()`,
`VNA.finite_power()` and `VNA.measure()`, read `result.diagnostics[i]` at
grid point `i`. The other calls return one `result.diagnostics` mapping.
Each mapping holds the route under `"route"` and its name under `"solver"`.
The route gives the `reason` for the choice, the `dimension` of the solve and
its array library (`arrays`, `"numpy"` or `"jax"`). Its `peak_bytes`, the
estimated peak memory, is calculated on request.

| Route | Solves | Workflows |
|---|---|---|
| `linear_response` | mode equations of a passive harmonic chip | `VNA.sweep()`, `VNA.measure()`, `VNA.resonances()` |
| `vacuum_response` | vacuum and one-excitation states under a weak probe | `VNA.sweep()`, `VNA.resonances()` |
| `conditional_response` | adjacent-sector coherences of a frozen dressed reference | `VNA.sweep(when=...)` |
| `sector_stationary` | labels with `N <= K` (§6.5) | `steadystate()` and the stationary VNA workflows |
| `stationary_resolvent` | backend's stationary Liouvillian on the product space or on the labels of a cutoff | every stationary workflow |

The sector route solves with SciPy on the host for both backends. On dynamiqs,
it therefore does not use JAX arrays, and its reason says so. Traced values
use the backend's Liouvillian. Static dressed calculations diagonalize the sector
of their label when the static model conserves `N` or the chip has an
excitation cutoff, and the full static model otherwise. `chip.describe()`
reports this choice.

## 7. Counter-rotating terms

A counter-rotating band changes the excitation in the same direction as the
frame or carrier rotation, so the two phases add instead of cancelling. In full
capacitive coupling, `ab` and `a†b†` are counter-rotating. In a single-tone
drive, the fast partner of the real field is counter-rotating relative to the
chosen transition band. In the rotating frame of two detuned modes with
frequencies `f_a` and `f_b`, exchange terms rotate at about `|f_a - f_b|` and
counter-rotating terms at about `f_a + f_b`.

The RWA usually drops these terms because they are much faster and average
out. Choose `RWA()` to remove structural first-order counter-rotating bands, or
`Exact()` to keep every term explicitly (§6).

## 8. Observables and demodulation

Sources: [`quchip/engine/observables.py`](https://github.com/quchip/quchip/blob/main/quchip/engine/observables.py), [`quchip/dynamics/observables.py`](https://github.com/quchip/quchip/blob/main/quchip/dynamics/observables.py)

The engine decomposes dict-form `e_ops` into the same excitation bands as the
frame logic. After the solve, it recombines them with the per-device
demodulation frequencies `ResolvedFrame.demod_freqs = f_ref - f_frame`.
`result.expect` reports each device observable in its `reference_freq`
frame. A band of weight `w` acquires the phase
`exp(+i 2π w (f_ref - f_frame) t)`. For an observable on two devices, the
two phases multiply. A lowering band of weight one therefore shifts the
`0 -> 1` and `1 -> 2` frequencies to `f_01 - f_ref` and `f_12 - f_ref`.
The `0 -> 2` component shifts to `f_02 - 2 f_ref`. Populations have weight
zero and are frame-invariant.

In the `"rotating"` frame (§4.1), the integration frame is the reference
frame, so demodulation is a no-op and
`result.expect` equals `Tr(O·rho)` on the states that `result.states`
returns. In the `"lab"` frame, demodulation removes the full reference
frequency. The raw band sum, the observable in the integration frame, stays
available on each `ObservableTrace` as `.raw`.

### 8.1 Stationary solves and scattering

S-parameters follow the engineering `e^{+jωt}` convention, where `j = i`.
`VNA.sweep()`, `finite_power()` and `measure()` conjugate the complete physics
response at the instrument boundary, including network propagation. VNA probe
and pump amplitudes use this convention, and the engine conjugates them on
entry. Internal Hamiltonians, network definitions, mode observables and the
engine equations below keep `e^{-iωt}`. A one-port resonator therefore reports
`1 - κe/(κ/2 + j 2π(f-f0))`, and a positive cable delay adds
`exp(-j 2π f τ)` for each traversal.

`Chip.steadystate()` seeks a unique state with `L(rho_ss) = 0` and
`Tr(rho_ss) = 1`. The backend solve requires a static resolved generator.
When the sector route proves that the undriven vacuum is unique (§6.5), it
can return that state even in a frame with time-dependent terms. Periodic
(Floquet) stationary states are unsupported.

`VNA.sweep()` returns the complete scattering matrix between the selected
planes. With fixed pumps, it adds continuous-wave port terms in their
stationary tone frames and, at each frequency, solves one pumped operating
point with one shifted-Liouvillian factorization for all input columns. The
passive-linear route uses one multi-right-hand-side mode-space solve.
Small-signal scattering differentiates the output mean around the fixed-tone
state,

```text
S_ji(f) = d <b_out,j> / d beta_in,i  at beta_probe -> 0.
```

Around a phase-sensitive operating point, the full response is
`delta <b_out> = S delta beta + T conj(delta beta)`.
`result.conjugate_matrix` stores `T` with the same `[..., output, input]`
layout as `result.matrix`, and `result.t(output, input)` selects one entry.
The stationary route gets `S` and `T` from the same shifted-Liouvillian
factorization. The passive-linear route reports zero for `T`.

For a pump-free model that is static in the lab frame, the general route solves
the lab-frame stationary state once per chip parameter point. It keeps the
chip's approximation, including counter-rotating terms under `Exact()`. For
the input operator `K_i = sum_k conj(S_ki) L_k`, its normal response satisfies

```text
(L + i 2π f) X_i = [K_i†, rho_ss],    Tr(X_i) = 0.
```

The output adds the system term `Tr(L_j X_i)` to the direct term from the
resolved scalar `S`. Reference-plane transfers and output mixing use the
physical probe frequency `f`. The conjugate input oscillates at `-f`, so it
does not enter the same-carrier `T` at nonzero `f`. At DC, both input
quadratures share one carrier, and `T` keeps their conjugate response.
Fixed-pump calculations keep their stationary-frame `S` and `T`. This
weak-probe route does not give a periodic finite-power stationary state.

`VNA.finite_power()` instead adds a probe of amplitude `beta` at one selected
input. It solves the stationary Liouvillian in the probe frame at each grid
point and reports the mean field at every selected plane,

```text
<b_out,j> = H_out,j(f) [sum_i S_ji beta_boundary,i + <L_j>].
```

This path uses the same reference-plane and hidden-channel bookkeeping as the
small-signal response, without a mode-space shortcut, and every selected plane
must resolve at the probe frequency. Let `delta <b_out,j>` be the change
from the zero-probe mean. At fixed probe phase `φ`, its ratio to `beta` tends
to `S_ji + T_ji exp(-2iφ)` as `beta -> 0`. Thus the raw ratio
`<b_out,j>/beta` tends to `S_ji` when the zero-probe mean and `T_ji` both
vanish. At finite `beta` the ratio describes a stationary mean field and
cannot capture sweep-rate hysteresis or metastable branches. On a chip
that conserves the total excitation, the solve can keep only the labels
with `N <= K` (§6.5).

For a pump-free passive-linear model, the same expressions as defined also admit
the mode-space form

```text
d a/dt = A a + B b_in,          b_out = C a + S b_in,
A = -i Omega - C† C / 2,  B = -C† S.
```

The engine takes this route only when the retained Hamiltonian is static,
quadratic and number conserving, and every collapse operator is linear in the
mode lowering operators. It applies the Hamiltonian `2π` at the assembly
boundary, also to the series-product Hamiltonian that the `PortNetwork`
generates. It computes the transfer factor `exp(+i 2π f τ)` of each inbound and
outbound reference leg at each frequency. The selected backend evaluates the
undecorated Markov response

```text
S_out,in(f) = S_out,in + C_out (-i 2π f I - A)^(-1) B_in,
```

and the engine then applies the inbound and outbound factors.

`VNA.sweep()` extends this form to pump-free models that conserve the total
energy-level index `N` but are not harmonic, e.g. Duffing transmons, pure
dephasing, or reduced chips with retained terms. The resolved static
Hamiltonian must conserve `N`, as the sector engine proves (§9). This includes
ordinary `RWA()` models and structurally conserving `Exact()` models. Every
port must lower `N` by one, so a cascade-generated term `Im(L2† S2 L1)`, as on
a shared feedline, also conserves `N`. Every other channel must lower `N` by
one or conserve it, and every input must be vacuum. The vacuum is then
stationary, and to first order in the probe the coherences `|1_j><0|` stay in
the one-excitation block. The engine projects the lab-frame model onto the
vacuum `|0>` and the states `|1_j>` that raise one device to its first excited
level:

```text
Omega = H_1 - <0|H|0> I,     C_k = <0|L_k|1>,     c_k = <0|L_k|0>,
A = -i Omega - sum_k (L_k† L_k)_1 / 2 + sum_k [c_k^* (L_k)_1 - |c_k|^2 / 2],
```

where `X_1 = <1|X|1>` is the one-excitation block. A lowering channel has
`(L† L)_1 = C† C` and `c = (L)_1 = 0`, which gives the harmonic `A` again. The
mode-space formula then gives the infinitesimal response exactly within the
vacuum and one-excitation blocks of the model as defined, and its size is the number of
devices. Ordinary Fock anharmonicity and cross-Kerr terms vanish in these
blocks, once the required states exist. Charge and phase discretizations can
change the blocks and still require convergence. The engine builds both blocks
from the local operators of the terms and channels, as for the sectors of §9,
without embedding them into the full product space. VNA diagnostics name the
route `"vacuum_response"`. At finite probe amplitude, `VNA.measure()` can
use the harmonic mode equations for a passive linear chip. Even for that
chip, `VNA.finite_power()` solves the stationary equations in the retained
Hilbert space.

Nonlinear models outside these conditions, and pumped, active, dynamic or
opaque operator models, keep the stationary-Liouvillian route. The selection is
structural and independent of the value of a traced parameter. Active local
terms also keep the general route, because a weight-only RWA does not show
whether a local parametric term is off resonance in the frame in which it is defined.

`VNA.sweep()` covers small-signal scattering and `VNA.finite_power()`
stationary finite-power mean fields. Ring-up, ring-down, wave packets and other
time-resolved fields require a scheduled external-plane input in a
`QuantumSequence`. Fixed finite pumps stay valid VNA operating-point fields.

Uniqueness checks and residuals run with the solve. Condition numbers and
positivity checks run only when you read them, and a skipped rank or condition
diagnostic is `None`, not a successful check.

#### Poles of the weak-probe response

`VNA(chip).resonances()` diagonalizes the drift `A` of either weak-probe route
and returns one record per eigenvalue `λ_p`. The pole has the lab-frame
frequency `f_p = −Im λ_p / 2π` and the response linewidth `κ_p = −2 Re λ_p` in
1/ns, the full width at half maximum of `|r_p / (f − z_p)|^2` in angular units.
Near an isolated pole, where the other poles add little and the transfers vary
slowly, it is the width of `|S − T D|^2`, with `T` the transfer of the entry.
The linewidth includes every loss and dephasing term of `A`, so it can exceed
the decay rate of a population. For the same reason, `f_p` can differ from the
closed dressed frequency of `chip.freq()`. The linewidths sum to
`−2 Re tr A = tr(C† C) − 2 Im tr H`, which includes the internal loss of poles
that `eliminate()` retained.

A diagonalizable drift `A = sum_p λ_p v_p u_p†`, with right and left
eigenvectors normalized by `u_p† v_q = delta_pq`, expands the response in
simple poles. In the convention of `VNA.sweep()`,

```text
S_ji(f) = conj(T_out,j(f) T_in,i(f)) [D_ji + sum_p r_p,ji / (f − z_p)],
z_p = conj(i λ_p / 2π) = f_p + i κ_p / 4π,
r_p = conj((i/2π) (C v_p)(u_p† B)),     B = −C† S_d,     D = conj(S_d),
```

where `T_in` and `T_out` are the transfers of the reference planes, such as a
cable delay. `result.scattering(frequencies)` evaluates this sum and equals
`VNA.sweep()`. The residue from input i to output j is the product of
`c_j v_p` and `u_p† b_i`, with `c_j` row j of `C` and `b_i` column i of `B`.
A pole is dark when no selected output sees it or no selected input excites
it: `|c_j v_p| <= 1e-10 |c_j| |v_p|` for every j, or
`|u_p† b_i| <= 1e-10 |u_p| |b_i|` for every i. Its residues are then
numerically negligible, and it stays an eigenvalue of the drift. Each port is
compared with its own scale, so a weak port does not make a pole dark. The
composition of a pole is the squared magnitude of its normalized right
eigenvector in the mode basis, and `dominant` names its largest entry. The
composition describes the eigenvector, not an occupation probability. At a
repeated pole, the residues and compositions of the copies depend on the
chosen eigenvectors. Only the sum of their residues is defined, and it can
cancel in an entry.

Near an exceptional point, two poles merge and their eigenvectors become
parallel, so the residues grow and cancel. `resonances()` raises when two
poles are ill-conditioned and too close to resolve reliably: both condition
numbers `s_p = |u_p| |v_p|` exceed 10, and the separation is below
`100 ε |A_0|_F (s_p + s_q)`, where `ε` is the machine precision and
`A_0 = A − i (Im tr A / n) I` is the drift without its mean frequency. The
test finds poles that the eigensolve cannot resolve, but it does not prove that
the drift is defective. The eigensolve keeps the damping of `A`, so adding the
mean frequency back does not cancel digits of a narrow linewidth. Frequencies
and linewidths are differentiable under JAX. The composition and the residues
need eigenvector derivatives, which JAX does not define for a general matrix,
so they are computed only when read, and a derivative of them raises.

#### Conditional weak-probe response

`VNA.sweep(frequencies, when={q: 1})` selects the dressed eigenstate assigned
to that bare label, with unspecified devices in level zero. It accepts zero or
one total excitation and requires an unambiguous reference. It uses the same
conservation, channel and vacuum-input checks as the vacuum route. Fixed pumps
and downstream output networks are unsupported.

Let `rho_r = |r><r|` and `K_i = sum_k conj(S_ki) L_k`. The engine freezes
`rho_r` in the probe source and solves the frequency-domain equations

```text
(-i omega - L) X_i = -[K_i†, rho_r],
S_ji(omega) = S_ji + Tr(L_j X_i).
```

These equations use the internal physics convention, and the VNA boundary
applies the reference-plane transfers and the engineering conversion. The
reference has a definite excitation number and the channels preserve this
covariance, so the result has no phase-conjugating response.

For a one-excitation reference, the source occupies `(N_ket,N_bra) = (2,1)`
and `(1,0)`, and the second block includes stimulated emission. Hamiltonian
and number-conserving channels act within each block, and lowering jumps
recycle coherence from `(2,1)` to `(1,0)`, so both blocks form a closed
response space. All internal and external loss channels contribute before
projection, including off-diagonal damping between close modes, and
number-conserving channels keep their recycling terms. The sector engine
supplies the complete blocks without building full product-space operators.
Transmon and resonator level cutoffs must keep the EF and two-photon states
that the question needs.

This is the exact resolvent of the specified source within the model as defined.
It is an exact stationary susceptibility only when `L(rho_r) = 0`. Otherwise,
`approximation="frozen_reference"` records that the reference population does
not evolve in the source, while decay and recycling remain in the response
generator. The approximation does not give an acquisition-time average after
state preparation, a postselected trajectory or IQ shot noise. Reference
evolution must be slow over the relevant response memory time.

Diagnostics report the reference overlap, sector dimensions, coherence count,
relative solve residual, and the rates

```text
reference_escape_rate = sum_k (<L_k† L_k>_r - |<L_k>_r|^2),
reference_stationarity_residual = ||L(rho_r)||_F.
```

Both rates are in `1/ns`. Their ratio to a response linewidth is a scale
estimate, not a bound on the error of a reflection fit. Nearly dark modes can
have longer memory times, and relative errors near a reflection zero are
ill-conditioned. An explicit ground reference uses the vacuum response exactly.

Backends solve the adjacent-sector blocks in descending excitation order,
directly up to 256 coherences per block and iteratively, with checked
residuals, above that. `block_condition_number` is `None` unless every block
uses the direct solve. JAX derivatives hold within a fixed, unambiguous
reference assignment and require converged response solves.

### 8.2 Captured noisy VNA measurements

`VNA.measure(frequencies, amplitudes, input=..., outputs=...)` prepares one
stationary operating point for each probe and sweep coordinate and captures
means and normally ordered IQ cross-spectra. Receiver integration,
calibration and Gaussian draws act on these captured arrays and never call a
stationary solver or consult a later mutable chip. `measurement.parameters`
records the numerical model parameters in flattened sweep order, and
`noise_frequencies` records the stored offset grid. The finite-power ratio is
the output mean divided by the probe amplitude, not the small-signal
derivative around a separate pump.

At capture, the instrument conversion sends `I -> I`, `Q -> -Q` on both
covariance axes. Spectral covariances are also complex conjugated, and they
keep the physical sideband labels `f_carrier + offset`. Receiver transfer
functions, calibration and sampled IQ fields use the engineering convention.
`VNA.g1()` uses the same field convention, including cross-port phases.
Intensity correlations and scalar noise power are invariant under the
conversion.

For eligible passive harmonic models, `measure()` uses the same compact
mode-space conversion and backend response solver as `sweep()`. With response
matrix `T(f)` and input occupations `n`, the normal output spectrum at the
Markov boundary is `T(f) diag(n) T(f)†`. Subtracting `S diag(n) S†` gives the
device-generated excess to the shared downstream propagation, which adds the
direct sources once. The result is the exact stationary Gaussian field
solution, including thermal fluctuations, without a Fock-space truncation. All
modes must decay. Concrete acquisitions check stability, and traced paths
keep the usual host-validation limit.

Thermal collapse channels of devices, nonlinear or active terms, fixed pump
configurations, branched output graphs and explicit solver options keep the
operator-space acquisition, and `options={}` requests that general route for
cross-checks. On a large chip that conserves the total excitation, the
operator-space acquisition solves on excitation sectors (§6.5), and
`options={}` requests the full product space.

Measurements also capture internal Fock-mode observables. `mode_amplitude(r)`
returns `<a_r>` in the stationary frame that `mode_frequency(r)` reports, and
`photon_number(r)` returns `<a_r† a_r>`. Both follow the measurement sweep axes
and keep the full input wiring as defined. The compact backend solves
`A N + N A† + B diag(n) B† = 0` for the centered normal covariance
`N_ij = <delta a_j† delta a_i>`, then adds its diagonal to the coherent
occupation `|<a_r>|²`. This covariance is independent of the output spectral
grid. The general path evaluates the devices' own `a` and `n` operators in the
resolved basis against the solved reduced density matrix, so it keeps
nonlinear and active physics and the truncation as defined. Receiver processing
does not change internal occupation.

An attenuator, isolator load or `network.termination()` can set
`thermal_occupation=n`, a finite, non-negative mean thermal population in
quanta, and vacuum stays the default. Amplifiers require input-referred
symmetrized `added_noise` in quanta, subject to the phase-preserving quantum
floor. Both noise values are constant across the modeled band, including
frequency sweeps, and quchip does not infer a temperature or reference
frequency. Attenuators accept `loss_db` in place of `eta`, and amplifiers
accept `gain_db` in place of linear power gain.

For a full unitary scattering matrix `S`, input j couples through
`K_j = (S† L)_j`. In addition to the vacuum `sum_i D[L_i]`, its thermal
population adds `n_j D[K_j] + n_j D[K_j†]`. Thermal input is therefore part of
the stationary and transient quantum dynamics, not a second independent
device bath. SLH composition keeps the surviving input's state and rejects an
independent thermal occupation set on an input that is connected away. Arbitrary
passive nonideal components use `network.component()` with unitary scattering
and explicit dissipative terminals connected to defined loads. Insertion loss
and isolation numbers alone do not define this matrix.

Normal output spectra include the direct term `S diag(n) S†` and the
input-system interference in the regression source
`B_i = (L_i-<L_i>) rho + sum_k (S diag(n) S†)_ik [L_k,rho]`, which follows
normally ordered input-output correlations ([Gardiner and
Collett][input-output]). This interference prevents double counting of
fluorescence on top of an incident thermal field at equilibrium. Real IQ
sources built from `B` keep normal, anomalous and cross-output second
moments. `output_spectrum()` selects the scalar normal spectrum from the same
calculation as `measure()`.

The internal Fourier convention is
`integral exp(+i 2π offset τ) <δb†(0) δb(τ)> dτ`, so a mode above the carrier
peaks at positive offset. The equivalent engineering spectrum uses
`exp(-j 2π offset τ)` and the conjugated field correlation, on the same
physical frequency axis.

Physical source budgets separate directly propagated fields from
`device.correlations`, which includes nonlinear response and interference and
so is not necessarily positive or independently sampleable. A matched
absorptive filter sets `thermal_occupation` and emits `(1-|H(f)|²)n` in
each direction. A scalar `H(f)` without a `thermal_occupation` setting does not imply an
absorptive thermal model.

Colored emission can propagate to external outputs, but quchip rejects colored
noise that feeds a quantum coupling, because a colored reservoir needs an
explicit dynamical model. Source color follows propagation order, so a vacuum
filter before occupied attenuators does not color their emission. Source
backaction follows `S†L`, so fields mixed only after the device can carry
filtered thermal noise without heating the device.

`measurement.noise_spectrum(output)` recovers the normally ordered scalar
spectrum from the captured IQ matrix. It keeps the upper and lower sideband
asymmetry and excludes the coherent carrier and the final receiver vacuum.
`unit="W/Hz"` multiplies by `h f_absolute`, and `unit="dBm/Hz"` reports the
power ratio to 1 mW/Hz. Power conversions require positive absolute sideband
frequencies. Receiver source budgets stay integrated IQ covariances in
photons/ns, whose trace is the complex-field variance, not a spectral power
density.

Acyclic output networks can put an amplifier before a splitter or between
passive components. The compiler keeps a unitary Markovian boundary and
captures a separate directed field map with source cross-spectra. These
sections cannot feed quantum couplings or instantaneous feedback loops.
Amplifiers keep the output-line convention of §3.3.2, and `added_noise` never
implies reverse HEMT emission. An exposed reference section keeps its separate
inbound and outbound traversals. Branched reference networks support
stationary fields only: transient output observables and direct SLH
composition reject them, so compose their `PortNetwork` before you resolve it.
Their VNA response uses the general stationary solver.

`IQReceiver(integration_time=T)` applies a normalized boxcar with frequency
weight `sinc(offset*T)²`. For `b=I+iQ`, ideal heterodyne detection adds one
complex vacuum quantum at the final plane, or `1/2` on each IQ diagonal. For
the weight `w(t)=1/T` on `[0,T]`, `integral |w(t)|² dt=1/T`, so white normally
ordered noise `N` gives `Var(I)=Var(Q)=(N+1)/(2T)`. These IQ conventions follow
[Wiseman and Milburn][wiseman]. Joint outputs keep their complex cross-spectrum
and relative delays, and independent detector vacuum is added once for each
output. Calibration multiplies the mean and transforms both covariance axes.
Zero probe amplitude leaves field statistics defined and ratios undefined.

An optional receiver `transfer(offset)` is a digital complex amplitude
response that also scales the mean by its DC value. White noise through a
boxcar is integrated analytically, and colored terms and digital filters use
the captured grid. The receiver's quadrature and edge checks are local, so they
do not prove that a spectrum has no unsampled feature. Use a wider or finer
capture for wide bandwidths or short integration times. Concrete validation
runs outside JAX tracing, and deterministic integration and keyed
reparameterized draws stay differentiable on fixed shapes.

Gaussian samples reproduce the captured second moments. They do not supply
higher-order non-Gaussian photon statistics or continuous correlated records.
Normalized `g1` and `g2` for network thermal fields require a detection
bandwidth, and the unfiltered correlation API rejects them.

## 9. Dressing

Sources: [`quchip/chip/chip.py`](https://github.com/quchip/quchip/blob/main/quchip/chip/chip.py), [`quchip/analysis/chip_analysis.py`](https://github.com/quchip/quchip/blob/main/quchip/analysis/chip_analysis.py)

`Chip.dress()` diagonalizes the static lab-frame Hamiltonian that
`chip.approximation` keeps, assigns bare product states to dressed eigenstates
by overlap, and stores a `DressedResult` with:

- eigenvalues and the corresponding kernel kets, built on first use
- bare-to-dressed state assignments and the assigned eigenvalue for each bare label
- assignment overlaps and labels below the requested overlap threshold
- the dressed eigenvector matrix used by dressed-basis analysis

Every static calculation builds this Hamiltonian and diagonalizes it with
`quchip.algebra.ArrayAlgebra` on NumPy, SciPy and JAX, whatever the backend of
the chip, so it needs no solver library. On the full-space route, a matrix of
numbers goes to LAPACK's Hermitian solver through `scipy.linalg.eigh`, which
reads the lower triangle, and each eigenvector is scaled to unit BLAS norm. A
traced matrix goes to `jax.numpy.linalg.eigh`, which symmetrizes its input to
`(H + H†)/2`. For a Hermitian matrix the two agree to rounding in the
energies, and in the projector onto an eigenspace as far as its gap to the
neighbouring levels resolves it. For the Hermitian matrix with every entry 1
GHz plus `1e-14 i` GHz on diagonal entry `i = 0, 1, 2`, the two solvers
differ by 6.9e-3 in the operator norm of the projector onto the lowest state,
whose gap is `1e-14` GHz, and by 3.5e-16 for the projector onto the two low
levels together. The Hermiticity check of
`EffectiveTerms` accepts `|h_ij - conj(h_ji)| <= 1e-12 + 1e-12 |h_ji|`, so
its window grows with the entries, and a number and a traced value, or this
route and v0.5.0, can differ by the accepted asymmetry. For a two-level mode
at 5 GHz with opposite entries of 2 and `2 + 2e-12` GHz, the upper level of
the symmetrized matrix is 6.25e-13 GHz above that of the lower triangle. With
opposite entries of 200 and `200 + 1e-10` GHz, which the check also accepts,
it is 4.994e-11 GHz above. The chip caches one full-space eigensystem: the
eigenvalues, the eigenvector matrix and the labels. An eigensystem of numbers
serves every later call. A traced eigensystem is kept with the identity of
its trace and is reused only inside that trace. The JAX arrays that a
dynamiqs call reads from the cached numbers are kept only when they hold no
tracer. The sector route below builds only the excitation blocks that a
calculation needs and diagonalizes each one, with `numpy.linalg.eigh` for
numbers and `jax.numpy.linalg.eigh` for traced values.

The statics return the same types for a chip on every backend and on every
install. `Chip.freq(target)`, `Chip.energy()` and `Chip.dispersive_shift()`
return NumPy scalars for concrete inputs and JAX values under tracing.
`Chip.kerr_matrix().values` is always a JAX array. `Chip.dress()` requires
concrete assignments and returns a `DressedResult` with NumPy eigenvalues
and eigenvector matrix (§13). The kets of `Chip.dress()`, `Chip.state()`
and `Chip.bare_state()`, and the operators of a device and of
`Chip.observable()`, are kernel objects
(`quchip.algebra.ArrayOperator`), and no call of this section loads a solver
library. A solve converts a kernel object to the type of its solver where it
takes a state or an observable, and its results hold the types of the solver.
A reduction map (§10) returns kernel objects too.

The kernel applies no absolute tidy-up as QuTiP does. The band selection of
the approximation and the cancellation thresholds of a port network still
apply. QuTiP's sparse addition removes a stored entry below its
`auto_tidyup_atol` of `1e-14` in absolute value, so up to v0.5.0 a chip on
QuTiP dropped a static matrix element below `1e-14` GHz. Two identical
two-level resonators at 0.001 GHz with `g = 1e-15` GHz under `Exact()` had
both one-excitation energies at 0.001 GHz, each on one bare state. They are
now at `0.001 ± 1e-15` GHz, each an equal mixture of the two bare states.
Such an element matters whenever the detuning of the two levels is of its
own size, not only at an exact degeneracy: with the second resonator at
`0.001 + 2e-15` GHz, the two states mix by
`(1 - |D|/sqrt(D² + 4g²))/2 = 14.64%` in probability, where `D` is the
detuning. The reductions of §10 build on the kernel too, so the difference
reaches them. The exact elimination of the second resonator of that detuned
pair lifts the retained `|1>` to a state with 14.64% of its probability on
the removed resonator, where the reduction of a QuTiP chip gave zero up to
v0.5.0. `.matrix()` with no backend argument builds on the kernel too: for
that pair, `chip.unresolved_hamiltonian().matrix()` gives `<01|H|10>` =
`1e-15` GHz, where it gave zero. The same entry survives
`.matrix(backend=chip.backend)` and `.to_backend("qutip")`.

The static Hamiltonian holds the terms of the devices and the couplings, the
coherent part of retained `EffectiveTerms`, and the Hamiltonian that a
connection between ports generates (§3.3.2): a cascade of two ports or a
feedback loop of one port. The static model holds no collapse term. The build
forms the couplings `L_p` of the connected ports only to compute the
generated Hamiltonian. With the Hamiltonian as defined held fixed, only the
ports of those connections add a coherent term that depends on a rate. `T1`,
`T2`, the loss of a coupling and the rate of an unconnected port generate no
Hamiltonian term, so they can stay unbound. A custom device can use a loss
parameter in its own Hamiltonian. A static quantity then depends on it, and
the key of the statics cache holds it.

`Chip.dress()` is always intrinsic static lab-frame analysis and is not part of
the runtime frame transform. A resolved `EngineResult` also provides `dress()`,
which diagonalizes that snapshot's selected frame and approximation. If the
snapshot has dynamic Hamiltonian terms, `dress(at_time=...)` is required, and
it evaluates their signal programs at that instant. The result is an
instantaneous eigensystem, not Floquet or cycle-averaged analysis.

Each dressed eigenvector `|psi_j>` has a fixed phase, set by a rule that
differs from the local rule of §2.1. quchip multiplies it by `conj(a)/|a|`,
where `a = <b_k|psi_j>` is its amplitude on the bare product state `b_k`
assigned to it, so this amplitude is real and nonnegative. The one-to-one
assignment can give a vector a zero amplitude on its own label. When `|a|` is
not above the square root of the floating-point epsilon, the anchor is the
first amplitude within a relative `1e-6` of the vector's largest magnitude.
`Chip.state()`, the eigenstates and eigenvector matrix of `DressedResult`,
dressed-basis operators, drive matrix elements, sector eigenvectors and label
initial states use this convention. The convention is piecewise. Backend
agreement and derivatives need resolved eigenvalue gaps, a locally constant
assignment, and a stable anchor: an assigned amplitude that stays above the
floor, or a fallback amplitude that stays the unique near-largest one.

A phase cannot fix a rotation. Inside an exactly degenerate eigenspace, the
full-space statics keep the basis that LAPACK's Hermitian solver returns, with
the phases above, for a chip on every backend. quchip defines no canonical
basis there, so the vectors can depend on the LAPACK build, while the energies
and the projector onto the eigenspace do not. The sector statics below select
a basis inside each excitation block, which can differ from the full-space
basis. A traced call uses the JAX solver and can return another basis than
the same call with numbers.

The assignment can also tie between distinct eigenvalues. Two identical
three-level transmons (5.0 GHz, anharmonicity -0.25 GHz) with `g = 0.01` GHz
under `Exact()` have a symmetric and an antisymmetric state that overlap
equally with the bare states `(1, 2)` and `(2, 1)`, and rounding in the
eigenvectors decides which label each one receives, so the choice can differ
between LAPACK builds. In the run that this section quotes,
`energy({a: 1, b: 2})` is 14.730020534 GHz, and the other tied level is at
14.770020492 GHz. quchip guarantees only that the backends agree: one
eigensolver diagonalizes one matrix for every backend, so a chip on QuTiP and
a chip on dynamiqs return the same level, also at a tie. For two
eigensolvers, such as the full-space and the sector route, or numbers and
traced values, a stable assignment guarantees the same labels. The labeled
energy then agrees to the accuracy of the two eigensolvers when both
diagonalize the same Hermitian matrix, which the asymmetric example above
does not give. At a tie their labels can agree or differ. For a
phase-sensitive matrix element they also need a stable vector, which a
degenerate eigenspace does not give, and a stable phase anchor.

`Chip.freq()` evaluates dressed `0 -> 1` frequencies through a traceable
labeled eigensystem, and `DressedResult` does not store them. Frequencies,
states, Kerr shifts and drive matrix elements all use the chip's
approximation, so `RWA(keep_bands=...)` applies here too. Choose `Exact()` to
include counter-rotating bands and their Bloch–Siegert shifts.

When the static model conserves the total energy-level index `N`, labeled
calculations diagonalize only the excitation sectors of their labels, under the
conditions of the exact route in §10.3. The sector of `N` holds the product
states whose levels sum to `N`. Each term's local operator on its own support
fills the sector block, and two states couple only when they agree outside
that support. The engine assigns labels within each block with the overlap
rule of the full eigensystem. `Chip.energy()`, `Chip.freq()`,
`Chip.transition_frequency()`, `Chip.dispersive_shift()`,
`Chip.dressed_anharmonicity()`, `Chip.kerr_matrix()`,
`Chip.drive_matrix_elements()`, `Chip.state()`,
`Chip.effective_subspace_hamiltonian()` and `effective_hamiltonian()` take
this route. `Chip.state()` maps the sector eigenvector into the full product
space with the local energy eigenvectors. Use `Chip.compact_state()` to keep
the sector coordinates. Ground-conditioned first transitions and
single-excitation exchange need `N <= 1`, and ground-conditioned
anharmonicities, ZZ and dispersive shifts need `N <= 2`. Other conditioned
transitions use the sectors of their specified labels. Drive matrix elements
connect the initial and final sectors with the local operator's rectangular
block.

The sector assignment keeps each label in its own sector. It agrees with the
full-space assignment when the assigned overlaps are nonzero, the eigenvalue
gaps are resolved and the assignment has no tie. At a tie the two routes can
give one label to different eigenstates: for the identical transmons above
under `RWA()`, in the run that this section quotes,
`Chip.energy({a: 0, b: 2})` is 9.748410111 GHz, and `Chip.dress()` assigns
that label to the level at 9.750000000 GHz. Both energy calls of the tied
labels give the warning below, and the warning does not make the routes
agree. At an
exact degeneracy between sectors, the sector state is an eigenstate of both
`H` and `N`. Memory checks precede local
projection, sector enumeration and the full-space fallback. Traced blocks use
differentiable eigensolves, and derivatives require separated eigenvalues and a
locally stable assignment. These static calculations do not change pulse
simulation. `Chip.dress()`, `Chip.dressed_spectrum()` and dressed-basis
operators still diagonalize the complete chip, and other chips keep that route
for every calculation. Under an active `ExcitationCutoff` (§6.4), the same labeled
calculations and `Chip.state()` diagonalize the cutoff classes of their labels
instead, with the same assignment and phase rules.

A labeled value adds dressed energies with coefficients,
`Q = Σ_L c_L E_s(L)`, where `s(L)` is the eigenstate assigned to the bare
label `L` and a label that `Q` does not read has `c_L = 0`.
`Chip.static_zz()` reads `+1, -1, -1, +1` on `(1, 1)`, `(1, 0)`, `(0, 1)`
and `(0, 0)`, and `Chip.freq(a, when={b: 1})` reads `+1, -1` on `(1, 1)` and
`(0, 1)`. When two labels `L` and `M` exchange their eigenstates, `Q` changes
by `(c_L - c_M)(E_s(M) - E_s(L))`, so labels with equal coefficients can
exchange them without a change of `Q`. The outside weight of a read label is
`w_out(L) = 1 - Σ_k |<L|k>|²`, summed over the eigenstates `k` assigned to
the labels with the coefficient `c_L`: the bare weight of `|L>` in the
eigenstates that `Q` weights differently. `Chip.energy()`, `Chip.freq()`,
`Chip.transition_frequency()`, `Chip.dispersive_shift()` (and
`Chip.static_zz()`), `Chip.dressed_anharmonicity()` and `Chip.kerr_matrix()`
give an `AccuracyWarning` when a label that they read has `w_out > 0.1`. The
limit 0.1 is a convention. A label that mixes only with labels that `Q` does
not read has `w_out = 1 - overlap`, so the warning starts where the state
queries warn, at an overlap below 0.9. The warning names the label, its
outside weight and the label of the eigenstate that holds the largest single
outside weight, from the overlaps and the assignment of the calculation, full
space or sector, that gave the energy. The weight on the label's own state is
its stored assignment overlap, so the check and its shortcut for an overlap of
0.9 or more read the same number. `Chip.freq()` and `Chip.kerr_matrix()` give one
warning per call that names each entry with its own coefficients. The call
returns its value unchanged. A transition whose assignment is ambiguous
still raises first, and a traced overlap is not checked. For two three-level
transmons (anharmonicity -0.3 GHz, `g = 0.01` GHz, `RWA()`) at 5.0 and 4.70
GHz, `|11>` and `|20>` mix: `freq(a, when={b: 1})` returns 5.01463882 GHz
and names `(1, 1)` with `w_out = 0.494381` and the competing `(2, 0)`. At 5.0
and 5.0 GHz, `static_zz()` reads `(1, 0)` and `(0, 1)` with one coefficient,
so their equal mixture gives `w_out = 0`, and `(1, 1)` has 0.004386. It returns
`(sqrt(α² + 16 g²) - |α|)/2 = 1.3274595` MHz with no warning, `freq(a)`
raises, and `kerr_matrix()` names the self-Kerr entries and not the cross-Kerr
entry. The rule says when a value can depend on the labeling, and it can warn
where the value does not. At `g = 0` with the transmons at 5.0 and 4.70 GHz,
`|11>` and `|20>` are degenerate, and a basis rotated by 45 degrees inside
that pair gives `w_out = 0.5` on `(1, 1)` with the same ZZ for either label.
With `a` at 5.00 GHz coupled to `c` at 5.01 GHz (`g = 0.01` GHz) and `b` at
6.2 GHz uncoupled, `static_zz(a, b)` names two labels with `w_out = 0.276393`,
and the ZZ is zero for either assignment of the `a`, `c` pair.

A level label such as `{"q0": 1}` or `"eg"` names the dressed eigenstate
`|d_k>` assigned to label `k` wherever quchip takes one: in `Chip.state()`, as
the `initial_state` of a solve, as a target of `overlap()` and
`amplitude_array()` (§4.2), and in `Chip.superposition()` and
`Chip.compact_state()`. `Chip.bare_state()` gives the bare product state, and
its `(amplitude, label)` pairs give bare superpositions. Operators stay local:
`population(q, k)` is the projector on level `k` of device `q` and sums over
the states of the other devices. For a normalized dressed state whose label
has level `k` on device `q`, it reads at least the probability
`p_assigned` of the bare product state of the label and at most one:
`p_assigned <= P(level k on q) <= 1`. Both ends can be reached.

A label `initial_state`, or an omitted one, uses the eigenstate of the undriven
static lab-frame Hamiltonian that the solve's approximation keeps, with the
phase convention above. Under an excitation cutoff, it uses the eigenstate of
`P H_0 P`. The solve places it at `t0 = tlist[0]` as the label target of §4.2:

```text
psi_solve(t0) = U(t0)† |d_k> exp(-i 2π t0 Σ_i f_frame,i k_i)
```

An omitted state is the all-ground label, so it equals `{}`. The labels of an
uncoupled chip start in their bare products in every frame. An `initial_state`
label takes integer levels, and `Chip.bare_state(...)` gives a product of local
kets. When the solve uses the chip's approximation and cutoff, a label at
`t0 = 0` starts from the same vector as `chip.state()`. A ket such as
`chip.state()` or `chip.superposition()` is an integration-frame vector at `t0`
and is not moved. At `t0 != 0`, it can differ from its label by the frame
phases of its components. At an exact degeneracy, the label names whichever
eigenvector the eigensolver returns.

With ordinary couplings, the default RWA leaves the all-ground bare product
unchanged. When the static model of the solve's approximation conserves `N`,
the bare product is the only state with `N = 0`, and the solve then starts from it
with no static model or eigensystem. Other models first apply the static
Hamiltonian to the bare product and diagonalize only when it is not an
eigenstate. Retained bands, effective terms, or network Hamiltonian terms that
couple the vacuum can dress an RWA default. An excited label diagonalizes the
sector or cutoff class of its total when the model conserves `N` or has a
cutoff, and the full static model otherwise.

### 9.1 Dressed drive matrix elements

Sources: [`quchip/analysis/chip_analysis.py`](https://github.com/quchip/quchip/blob/main/quchip/analysis/chip_analysis.py), [`quchip/control/equipment.py`](https://github.com/quchip/quchip/blob/main/quchip/control/equipment.py)

For a drive line `j` with local Hamiltonian operator `D_j`, quchip defines the
dressed matrix element

```text
m_j^(fi) = <f~|D_j|i~>
```

with the final dressed state as the matrix row and the initial dressed state as
the column, so `Chip.drive_matrix_elements((initial, final))[j]` reads
`[final, initial]` from `U† D_j U`. The device shorthand
`chip.drive_matrix_elements(q)` selects the dressed transition from the
all-ground state to the state labeled by one excitation in `q`, and explicit
`(initial_mapping, final_mapping)` arguments select arbitrary transitions. The
dressed eigenvectors follow the phase convention of §9, so each has a real,
nonnegative overlap with its assigned bare state. This removes
backend-dependent eigenvector signs from comparisons between conditioned
transitions, e.g. the sum and difference for the weak-drive `IX` and `ZX`
coefficients.

On a reduced chip, the physical drive operator first passes through the same
retained coordinate maps as a scheduled pulse, so its support can grow across
surviving devices. The calculation still uses excitation sectors when the retained
Hamiltonian conserves total excitation number.

`drive_matrix_elements` evaluates the physical drive operators and does not
apply the signal chain. `ControlEquipment.crosstalk_matrix()` represents
the defined control-line mixing separately. In this matrix, column `j` is the
source line, row `l` is the victim line, and each entry has an amplitude, phase
and delay. You can combine the returned matrix elements with those line
phasors in a weak-drive effective-Hamiltonian model. At frequency `f`, a
path contributes `β exp(i(θ + 2π f Δt))` for the carrier `exp(−i 2π f t)`.
Repeated paths with the same delay add as phasors. The matrix has unit
diagonal and reads every source from one input snapshot. Extraction
therefore rejects a path back to its own source, different delays on one
pair and a path that reads a line changed by an earlier crosstalk stage.
It also rejects intervening transforms between active stages. A zero
path or an identity matrix leaves a later active stage in place when
writing the matrix back. Traced amplitudes count as active. A signal
chain can route a field through an intermediate name before delivering
it to another drive. Keep such paths in the original chain. An active
path outside the wired axes prevents extraction of a matrix.

The axes name distinct wired lines. A common phase lets the matrix keep
the signed sum of amplitudes, including its slope through zero. For
independent phases the sum takes the form `z = β exp(iθ)`. At cancellation
`β = 0` the phase is undefined. The differential reduces to
`dz = exp(iθ) dβ`, whereas two paths can vary in two independent
directions. The matrix reproduces the waveform there, but a gradient through
extraction and replacement can give NaN even for a smooth final observable.
For example, `z = (exp(ix) − 1)/4` gives `d|i + z|²/dx = 1/2` at zero.
Keep the separate paths in `tone_transfer()` or `chip.rotation_amplitude()`
to differentiate through a cancellation.

The two pieces stay
separate to distinguish the dressed quantum response from microwave-path
mixing. This projection follows the effective driven-Hamiltonian treatment of
[Magesan and Gambetta][magesan].

### 9.2 Weak-drive cross-resonance susceptibility

For a drive operator `D_c` on control `c`, define dressed raising elements
conditioned on the control state:

```text
m_z = <z_c, 1_t~|D_c|z_c, 0_t~>,    z in {0, 1}.
```

A scheduled real tone of peak amplitude `A` has resonant amplitude `A/2`
(§6.2). Define complex X/Y coefficients `C_I=IX+i IY` and `C_Z=ZX+i ZY`:

```text
H_eff/h = [Re(C_I) I⊗X + Im(C_I) I⊗Y
         + Re(C_Z) Z⊗X + Im(C_Z) Z⊗Y]/2
C_I/A = (m_0+m_1)/2
C_Z/A = (m_0-m_1)/2
```

`analyze_cr_susceptibility` returns these complex ratios as `IX_per_amplitude`
and `ZX_per_amplitude`, and also the unhalved `m_0` and `m_1`. Imaginary parts
describe Y quadratures, not non-Hermitian Hamiltonian terms, and a drive phase
rotates the common quadrature. For a constant resonant tone, the ideal
weak-drive ZX90 duration is `1/(4 |A C_Z/A|)` in ns.

The calculation runs no pulse, and it excludes strong-drive Stark shifts,
pulse-bandwidth leakage, and echo or cancellation calibration. The
effective-Hamiltonian treatment follows [Magesan and Gambetta][magesan] and
[Malekakhlagh et al.][malekakhlagh].

### 9.3 Dressed Kerr matrix

`Chip.kerr_matrix()` reads one labeled dressed spectrum and returns a symmetric
matrix in `chip.devices` order. A conserving chip supplies it from its sectors
with `N <= 2` (§9). For distinct devices,

```text
K[i,j] = E(1_i,1_j) - E(1_i) - E(1_j) + E(0),
```

the same full-pull convention as `Chip.dispersive_shift(i, j)` and the static-ZZ
coefficient for two qubits. On the diagonal,

```text
K[i,i] = E(2_i) - 2 E(1_i) + E(0),
```

which is `Chip.dressed_anharmonicity(i)`. A device with fewer than three
resolved levels has `NaN` on the diagonal, but its defined off-diagonal entries
stay available. Every entry comes from the complete dressed chip, not from the
defined parameters of a matching edge. For example, an isolated `KerrCavity` with
`H/h = f*n - K*n*(n-1)` has `K[i,i] = -2*K`.

### 9.4 Subspace propagators

Sources: [`quchip/results/propagator.py`](https://github.com/quchip/quchip/blob/main/quchip/results/propagator.py), [`quchip/control/sequence.py`](https://github.com/quchip/quchip/blob/main/quchip/control/sequence.py), [`quchip/dynamics/sequence.py`](https://github.com/quchip/quchip/blob/main/quchip/dynamics/sequence.py)

`QuantumSequence.subspace_propagator(devices, levels=(0, 1))` takes the labels
that give each selected device one of `levels` and every other device level 0.
One batch starts each label `j` in its dressed state at `t0 = tlist[0]` (§9)
and projects the final states at `T = tlist[-1]` on the label targets of §4.2:

```text
A_ij = <target_i(T)|psi_j(T)> = exp(i 2π T F_i) <d_i|U_lab(T, t0)|d_j> exp(-i 2π t0 F_j)
```

with `F_k = Σ_d f_frame,d k_d` and the integration-frame frequencies
`f_frame,d` of §4.1. Every other device starts and ends in level 0. A frame
gives label `k` the energy `E_k = E_0 + Σ_d f_d k_d`, and the record holds

```text
M_ij = exp(i 2π T E_i) <d_i|U_lab(T, t0)|d_j> exp(-i 2π t0 E_j)
```

The frames are:

- `"dressed"`, the default: `f_d = E(1_d) - E(0)` and `E_0 = E(0)`, from the
  static model with the approximation and excitation cutoff of the solve. An
  idle label with at most one excitation keeps amplitude 1, and an idle pair
  of qubits gives `diag(1, 1, 1, exp(-i 2π ζ (T - t0)))`, with the static ZZ
  `ζ` of §9.3.
- `"lab"`: `f_d = 0` and `E_0 = 0`.
- `"integration"`: `E_k = F_k`, so `M = A`, the amplitudes of
  `amplitude_array()`.

Energies from another approximation would add a phase that grows with time.
For example, the Bloch-Siegert shift of `Exact()` is absent from an `RWA()`
solve. The frame factors are phases, so `|M_ij|` and the leakage
`L_j = 1 - Σ_i |M_ij|²` do not depend on the frame. `fidelity(V)` returns the
average gate fidelity over pure states in the labels,

```text
F = (Tr(M† M) + |Tr(V† M)|²) / (d (d + 1))
```

for a unitary target `V` of dimension `d`. Leakage lowers `Tr(M† M)`, so it
lowers `F`. The solves leave out the defined collapse channels, and
`omitted_channels` names them, so `M` is the propagator of the Hamiltonian.
`dissipation=True` raises, and §9.5 gives the channel with them. On dynamiqs, the matrix and the fidelity are
differentiable in chip and pulse parameters (§13).

For closed systems with one Hamiltonian and several initial kets, dynamiqs
can integrate the columns of `Ψ` together, with `dΨ/dt = -i H(t) Ψ` and
`H` in rad/ns. For `Dopri8`, `Dopri5` and `Tsit5`, the adaptive controller
uses the largest of the individual scaled errors. For a trial step from
`Ψ` to `Ψ′` with embedded error estimate `δ`, this is

```text
e = max_j RMS_i(δ_ij / (atol + rtol max(|Ψ_ij|, |Ψ′_ij|)))
```

The RMS runs over basis states within a ket. Averaging over all `B` kets
would reduce the estimate for one evolving ket among stationary kets by
`√B`. The controller limits local error. It does not bound the accumulated
phase error or the error in a derivative.

### 9.5 Subspace channels

Sources: [`quchip/results/channel.py`](https://github.com/quchip/quchip/blob/main/quchip/results/channel.py), [`quchip/control/sequence.py`](https://github.com/quchip/quchip/blob/main/quchip/control/sequence.py), [`quchip/dynamics/sequence.py`](https://github.com/quchip/quchip/blob/main/quchip/dynamics/sequence.py)

`QuantumSequence.subspace_channel(devices, levels=(0, 1))` gives the gate
with the chip's collapse channels, ports included. The labels are those of
§9.4. For `d` labels, one batch of master-equation solves starts `d²` pure
states, all built in the frame and space of the dissipative solve: each
dressed label state `|i⟩`, and for each pair `i < j` the states
`|+⟩ = (|i⟩ + |j⟩)/√2` and `|+i⟩ = (|i⟩ + i|j⟩)/√2`. Linearity gives

```text
Λ(|i⟩⟨j|) = Λ(|+⟩⟨+|) + i Λ(|+i⟩⟨+i|) − (1 + i)/2 (Λ(|i⟩⟨i|) + Λ(|j⟩⟨j|)),    Λ(|j⟩⟨i|) = Λ(|i⟩⟨j|)†
```

The final density matrices are projected on the label targets of §4.2, and
the frame of §9.4 acts on both sides, with `Δ_k = E_k − F_k`:

```text
Λ[(i,j),(k,l)] = exp(i 2π T (Δ_i − Δ_j)) ⟨target_i|ρ_out(k,l)|target_j⟩ exp(−i 2π t0 (Δ_k − Δ_l))
```

The ground energy cancels. `superoperator[i + d j, k + d l]` holds this
entry, so it acts on column-stacked density matrices. Trajectory solvers
give conditioned states and raise. Unselected devices start in level 0, and
population that leaves the labels, such as an excited spectator or a level
above the labels, is lost from the record. `leakage[k]` is that loss for
input `k`. Population that moves between labels, such as the thermal
excitation of a selected qubit, stays in the channel as a computational
error. A channel solved at one start time is not moved to another by frame
conjugation. Under RWA, a delayed gate keeps its channel up to such a
conjugation only when the whole generator is covariant under the time
shift, and RWA does not guarantee that: several carriers, coupled devices or
thermal channels can break it.

The computational labels `C` are those with every level in `{0, 1}`, and
`d_C` is their number. Every number below uses the block `Λ_C` of the
channel on them (Wood and Gambetta, PRA 97, 032306 (2018)):

```text
average leakage    L = 1 − Tr[P_C Λ(P_C)]/d_C
seepage              = Tr[P_C Λ(P_L)]/d_L          (labels L with a level above 1, the C ← L block)
process fidelity   F_e = Tr(S_U† S_Λ_C)/d_C²,      S_U = conj(U) ⊗ U
infidelity         1 − F_avg = (d_C (1 − F_e) + L)/(d_C + 1)
```

The infidelity is the error in quchip's frame, with ideal preparation and
measurement in the dressed states. Leaked population counts as zero overlap,
and the block is not renormalized. Transitions into labeled leakage levels
count in `L`. A frame tilt of the gate counts as error here, for example
`Rz(a) U Rz(a)` for a quarter turn `U`, which at first order only tilts the
gate against preparation and measurement. For `U = I` the same error is a
genuine rotation `Rz(2a)`.

`eigenvalue_infidelity(U)` is a spectral score, not an operational
fidelity. It pairs the eigenvalues `λ` of `S_Λ_C` with the eigenvalues `μ`
of `S_U` by a minimum-weight matching of `|λ − μ|`, and returns
`d_C (1 − |Σ conj(μ) λ|/d_C²)/(d_C + 1)`, as pyGSTi's
`eigenvalue_avg_gate_infidelity`. A fixed change of basis within `C`,
applied to both the channel and the target, keeps it, so the quarter-turn
tilts above drop out at first order. A change of the record's frame that
differs at the start and the end is not such a change, and it can change
the score. Leakage is not added, but it lowers
the eigenvalues: a uniform loss `ℓ` gives `d_C ℓ/(d_C + 1)`. Report the
average leakage beside it. Randomized benchmarking need not agree with
either number: with coherent errors it can exceed both or see axis errors
between gates that neither number shows.

`error(U)` returns the map after the ideal gate, `E = Λ_C ∘ U†`, so that
`Λ_C = E ∘ U`. With levels 0 and 1 on each of `n` devices, the Pauli
transfer matrix uses unnormalized Pauli products `P`, first device most
significant (pyGSTi's `pp` basis):

```text
R[a, b] = Tr(P_a Λ(P_b))/2ⁿ,    f(P) = R[P, P],    p(P) = 4⁻ⁿ Σ_Q (−1)^⟨P,Q⟩ f(Q)
```

where `⟨P,Q⟩ = 1` when `P` and `Q` anticommute. The twirl
`4⁻ⁿ Σ_P S_P S_Λ S_P` keeps the diagonal of `R`, and `p(P)` are the Pauli
weights of the twirled map. On a leaky map they sum to `f(I…I) = 1 − L`.
For ideal Pauli layers and a cycle whose channel does not change from one
repetition to the next, the twirled error map is the Pauli channel that
randomized compiling and cycle benchmarking see.

For a qubit with `T1` and `T2`, the jump operators `√γ₁ a` and `√(2γ_φ) n`
with `γ₁ = 1/T1` and `γ_φ = 1/T2 − 1/(2 T1)` give, over an idle time `D`,

```text
p_X = p_Y = (1 − e^(−γ₁D))/4,    p_Z = (1 + e^(−γ₁D) − 2 e^(−(γ₁/2 + γ_φ)D))/4
```

To first order in the rates, a gate of duration `T` on `n` qubits that stay
in their computational levels has `1 − F_avg = d/(2(d + 1)) T Σ_q (γ₁,q + γ_φ,q)`
with `d = 2ⁿ`, relative to the closed evolution, whatever the gate (Abad et
al., PRL 129, 150504 (2022)).
Transient population of higher levels changes this at order `γ ∫ p₂ dt`.
On dynamiqs, the superoperator, the infidelity and the Pauli quantities are
differentiable in chip and pulse parameters (§13). The eigenvalue
infidelity uses NumPy.

## 10. Adiabatic elimination and the dispersive shift

Sources: [`quchip/transformations/`](https://github.com/quchip/quchip/tree/main/quchip/transformations), [`quchip/analysis/sw.py`](https://github.com/quchip/quchip/blob/main/quchip/analysis/sw.py)
`eliminate(chip, target, method="sw"|"exact")` reduces a model, and the target
type selects the reduction.

A device target removes a far-detuned mode. With `local=True`, its generator
reads a patch around the mode (§10.6). Both methods keep their complete
calculated Hamiltonian and each transformed channel from the removed mode and
couplings. `chip.effective_terms` carries the matrix correction beyond the
reported Lamb shifts and mediated exchange, including higher-level
corrections. Intrinsic survivor noise stays separate from inherited loss, and
a common bus channel stays collective. Scalar readout quantities such as
`chi`, `kappa` and the first-transition Purcell rate stay available in
`effective_params`.

A coupling target keeps both endpoints and removes the selected edge. Its
isolated pair sets a coordinate change that applies to the entire chip
Hamiltonian, including parallel and spectator interactions. The exact route is
a full unitary transformation, and SW keeps terms through second order in the
interactions. The retained correction includes per-level shifts, and the
defined endpoint parameters stay unchanged. Surviving component channels
follow a captured operator projection, but their rates stay component-owned.
Removed-component channels already use the retained coordinates. Surviving
controls follow the captured coordinate changes. Controls that target removed components, and retargeted ports,
require explicit conversion rules.

An effective-terms target keeps every device and edge. It diagonalizes the
selected `EffectiveTerms` exactly, together with the local Hamiltonians of the
devices they act on. Only `method="exact"` is implemented, because a
second-order expansion fails for a strong nonlinearity such as a junction
cosine. Dressed states take the bare label of largest overlap. The rotation
acts on the entire chip, so dressed calculations on the reduced chip return the
source spectrum at the chip's approximation (§10.5). `effective_params` reports
each device's `freq_after`, `lamb_shift`, `anharmonicity` and full-pull
`cross_kerr`.

Every retained contribution states its approximation in
`EffectiveTerms.notes`, including the notes of earlier contributions that it
absorbs, and `chip.physics_notes()` reports them under `effective:<label>`.

### 10.1 The χ convention and related quantities

quchip reports the full conditional resonator pull in GHz:

```text
chi_pull = f_r|1 - f_r|0
H_disp/h = (f_mid + chi_Z Z) n_r,    Z=|0><0|-|1><1|
chi_Z = -chi_pull/2,               chi_Z,angular = -pi*chi_pull
```

`eliminate(...).effective_params[q]["chi"]` reads the incoming dressed
spectrum. It uses `E(1,1)-E(1,0)-E(0,1)+E(0,0)`, as
`Chip.dispersive_shift(r,q)` does, with the eigensystem of the selected
Hamiltonian approximation and finite basis, and local elimination uses its
patch spectrum. Between two qubits, the same expression is the static-ZZ
coefficient, not a readout pull.

`fit_a_dress` uses this signed full `cross_kerr`, including its `chi` alias.
Bridge diagnostics report `chi=0`, because their mediated exchange is
represented separately. Gradients follow the labeled-spectrum conditions of
§13.

Second-order dispersive cross-checks use `Delta=f_q-f_r`:

```text
two-level:       chi_pull = 2 g²/Delta
Duffing:         chi_pull = 2 g² alpha/[Delta(Delta+alpha)]
```

Here, `g` is the resolved exchange matrix element, including the endpoint
charge normalization. For a transmon, compare the relevant couplings with both
`Delta` and `Delta+alpha` ([Koch et al.][koch], section III B, equations
3.9–3.12). The two-level estimate `n_crit=Delta²/(4g²)` is not a universal
multilevel bound, because multilevel limits depend on the occupied level
([Blais et al.][blais], section III.3).

`effective_params[q]["kappa"]` sums the removed mode's intrinsic downward
rates, in 1/ns. It includes `2π f_r/Q_internal` and thermal emission when
configured. A ladder channel contributes `(nbar+1)/T1`, or `nbar+1` without a
supplied `T1`. An external port is transformed separately and is absent from
this diagnostic. Do not use it as a total linewidth or detected loss without
checking the channels. For an untruncated harmonic thermal bath, the linewidth
equals the downward minus the upward rate: `T1=1000 ns` and `nbar=0.5` give a
downward rate of `0.0015/ns` but a linewidth of `0.001/ns`. An external-only
port gives a nonzero linewidth even when the intrinsic diagnostic is zero.
Truncated thermal spectra also require cutoff convergence.

### 10.2 The Schrieffer-Wolff route (`method="sw"`)

The eliminated mode's occupation partitions the chip's bare Hamiltonian,
`H = H0 + V`, in GHz before `2π` and under the selected approximation. `P` is
the mode in `|0>`, and `Q` everything else. The generator solves the Sylvester
condition on the cross blocks,

```text
S_ij = V_ij / (E_i − E_j)        (i, j straddling P/Q; E = diag H)
H_eff = P (H + (1/2)[S, V]) P
```

This is the second-order [Schrieffer–Wolff expansion][bravyi]. An exactly
degenerate cross pair with no matrix element contributes zero, with a finite
gradient. A zero gap with nonzero P/Q coupling is singular and raises, and
under tracing quchip also marks numerical outputs as invalid. The
working-precision threshold only selects diagnostic entries and never turns a
nonzero coupling into zero.

Survivor parameters come from indexing `H_eff`: `freq_after(s) = E(1_s) − E(0)`,
and the pair exchange is the `<1_a|H_eff|1_b>` element. Direct edges that the chip defines
stay unchanged. A separate mediated edge, named by
`effective_params["exchange"]["coupling"]`, carries the exchange element
`M_ab` of `H_eff − P H P` in the units of an edge defined between the
survivors:

```text
j_eff = Re(M_ab / u_ab),    u_ab = <1_a 0_b|H_edge|0_a 1_b> per unit edge strength
```

A capacitive edge has `u_ab = conj(<0|Q_a|1>) <0|Q_b|1>`, with `Q_s` the
survivor's charge operator in its energy basis. Duffing and resonator survivors
have `u_ab = 1`. A `ChargeBasisTransmon` has `|<0|n|1>| ≠ 1`, and a `Fluxonium`
has an imaginary `<0|n|1>`. A first-transition exchange edge has `u_ab = 1`. If
`u_ab = 0`, the edge has zero strength.

The complete retained correction carries all remaining matrix elements,
including any part of `M_ab` that the edge's real strength cannot carry.
Sequential shifts and detunings use the incoming Hamiltonian's diagonal,
including earlier retained corrections. With `J`, the bridge reduction records
the coupler-frequency derivative of the exchange in the same edge units. It is
the second-order derivative from the incoming Hamiltonian `H` in bare product
coordinates, with `E_i = H_ii` (earlier retained corrections included), summed
over the eliminated states `|m>` that hold `k_m >= 1` coupler quanta:

```text
dJ/domega_c = Re(S_ab / u_ab)
S_ab = (1/2) sum_m k_m <1_a|H|m><m|H|1_b> (1/(E_a - E_m)^2 + 1/(E_b - E_m)^2)
```

The diagnostic name `omega_c` denotes the ordinary coupler frequency in GHz.
The derivative moves each coupler level `k` by `k domega_c`, a common shift of
adjacent transition frequencies at fixed anharmonicities, and holds the matrix
elements and the endpoint energies `E_a` and `E_b` fixed. It is the
quasistatic derivative of the exchange, so it holds for a modulation frequency
small compared with the detunings (§11.2). When the incoming Hamiltonian
conserves the excitation number, as under `RWA()` with no earlier terms that
change it, only `|m> = |1_c>` contributes, which gives
`Re(L_a conj(L_b) / u_ab) (1/Delta_a^2 + 1/Delta_b^2) / 2` with the resolved leg
elements `L_s = <1_s|H|1_c>`. Capacitive legs give
`L_a conj(L_b) / u_ab = g_a g_b |<0|Q_c|1>|^2`, so a resonator or Duffing coupler
gives `(g_a*g_b/2)(1/Delta_a^2 + 1/Delta_b^2)`. Under `Exact()`,
counter-rotating paths such as `|1_a 1_b 1_c>` also contribute. Retained
pair-creation terms on the legs restore these paths under `RWA()` too: on three
two-level devices at 5, 5.3 and 6.5 GHz with legs of 0.06 GHz, they move the
value from 0.00205000 to 0.00207654. The value is
the second-order derivative also with `method="exact"`, where `j_eff` is exact,
so it is not the exact derivative of that `j_eff`. A path with a zero amplitude
product contributes zero, also at a zero denominator, and the other paths still
count: a three-level harmonic coupler at 2.5 GHz has `|2_c>` degenerate with a
5 GHz survivor at a zero path product under `RWA()`, and the `|1_c>` path
gives 0.00051759184 for a second survivor at 5.3 GHz and legs of 0.06 GHz. A
path with a nonzero product and a zero denominator
makes the derivative undefined: the value is NaN, and a note of the result says
so. This holds even when the edge has `u_ab = 0`. An earlier retained
interaction can supply a resonant path even if the charge operator cannot
drive the transition. With no such pole, `u_ab = 0` gives zero edge strength
and zero gain. At a degeneracy, varying a zero leg element while the other leg
is nonzero opens a resonant path. Both forward and reverse JAX differentiation
give NaN for this derivative, even when `u_ab = 0`. When both leg elements
vanish, the derivative is zero. This rule has two limits.
At a pole the NaN also reaches the derivatives in
the other parameters of the Hamiltonian, also where they are zero. Where both
leg elements vanish, the rule gives 0, which is right for a state that the
survivors do not couple to and not for one parameter that sets both legs. The
flux-drive retarget rule uses this weight (§11) and inherits its limits.

The virtual-state attribution of a retained element `(i, j)` lists the
contribution `(1/2) V_ik V_kj (1/(E_i−E_k) + 1/(E_j−E_k))` of each intermediate
state `|k>` of the eliminated block, with the same guarded denominator. Every
nonzero contribution is listed, so the contributions sum to the second-order
part `(H_eff − PHP)_ij` of the element. Each `|k>` is a bare product state of
the source chip, written as its occupation tuple in device order. For example,
`(1, 1, 1)` holds one excitation in each of two transmons and their bus, a
pathway that exists only with counter-rotating terms. The exchange of a
survivor pair lists its pathways under `pathways`, and
`EliminationResult.pathways(final, initial)` attributes any retained element,
including the diagonal shifts. A local reduction (§10.6) gives the same
attribution, and a device outside its patch keeps its level in every pathway.

### 10.3 The exact route (`method="exact"`)

The exact route computes the eigensystem of the Hamiltonian that
`chip.approximation` retains. `method="exact"` selects the reduction algorithm
and does not restore discarded bands. Parameters come from the labeled dressed
spectrum (`label_eigensystem`, §9), so kept-block energies are exact to all
orders in that Hamiltonian, as residual ZZ requires:

```text
zz(a, b) = E(1,1) − E(1,0) − E(0,1) + E(0,0)        (≡ Chip.dispersive_shift)
```

The complete retained Hamiltonian and its pair exchange come from the
symmetrically [Löwdin-orthonormalized][lowdin] subspace projection
`S^(−1/2) (W E W†) S^(−1/2)`, where `W` is the overlap block and `S = W W†`.
This [des Cloizeaux effective Hamiltonian][des-cloizeaux] has exactly the
labeled energies as its spectrum. It uses the
[canonical Schrieffer–Wolff (direct) rotation][bravyi] evaluated to all
orders, provided the kept/dressed overlap block `W` is nonsingular.
`method="sw"` truncates the corresponding effective Hamiltonian at second
order, so off-diagonal reads agree only through that order.

The engine checks conservation from the static operators in the isolated
energy bases. A filter that keeps only zero-total bands proves conservation
for ordinary interactions. Retained terms bypass that filter and need their
own proof, which explicit excitation changes, factored algebra or exact local
matrix support can supply, including under `Exact()`. Scalar coefficients do
not change structural support, even when a coefficient is zero, and no
numerical small-entry threshold proves conservation. Unknown support uses the
full route. Each port pair that generates a cascade Hamiltonian must lower the
index by one at both ports. Vacuum VNA separately checks all channels and input
occupations.

The exact reduction then diagonalizes each total-excitation sector separately.
The retained Hamiltonian and coordinate map have exact zeros between sectors,
so near-degenerate states in distinct sectors stay separate. Each transformed
jump keeps its excitation changes. For example, a lowering jump connects
`N = 1` to `N = 0`. Whole-model elimination still constructs the full space.
Under tracing, an operator without a defined structure, or its local energy
basis, can become unknown. The engine then requires a structural proof
to keep the sector route. `fit_a_dress()` checks `max_hilbert_dim` at each
target evaluation, including tracing and parameter rebinding, and raises if
the required sector or full-space matrix exceeds that limit. The fit does not
select a different approximation.

`method="exact"` validates the ground state, the single excitations of
touching survivors, and their pair excitations. Each diagnostic label needs a
distinct majority dressed eigenstate, with a largest weight `|<k|label>|^2` of
at least `0.5 + 1e-6`. The full retained overlap Gram matrix `S` must permit
stable orthonormalization: the residual `||S^(−1/2) S S^(−1/2) − I||` must be
finite and at most `1e-9`. These checks apply in eager, compiled and
gradient-only execution. When they fail, near-degenerate dressed states
straddle the bare labels, and quantities assigned to a single label are not
well defined. Shift the operating point or reconsider the retained subspace.
SW also requires small mixing and cannot resolve a coupled degeneracy by
itself.

The result reports the margins of these checks under
`validity["<mode>_labeling"]`, so a sweep can follow them toward a failure.
They are the largest weight, runner-up and margin of each diagnostic label, the
smallest margin, the smallest eigenvalue of `S`, and the residual with its
margin. A failed check, like the SW degeneracy check, raises
`EliminationError`, a `ValueError` that names the route, the check and the
labels or levels involved. Inside `jax.jit`, the checks run in a host callback,
and the error reaches the caller as a JAX runtime error with the same text.

### 10.4 Collapse transforms and validity metrics

#### Jump operators

The Hamiltonian's rotation carries the eliminated mode's jump operator into the
reduced frame:

```text
c_eff = B† c B
B_sw = exp(-S) P
c_eff,sw = P exp(S) c exp(-S) P = P (c + [S, c] + (1/2)[S, [S, c]] + ...) P
```

Here `S` is the anti-Hermitian SW generator of §10.2, so `B_sw† = P exp(S)`.
quchip applies the full exponential, not its first-order expansion. For the
exact route, `B = V_selected (S^(-1/2) W)†`, with the overlap matrix `S = W W†`
of §10.3. It uses the same selected eigenvectors and overlap matrix as the
retained Hamiltonian, and it is isometric and independent of arbitrary
eigenvector phases.

For intrinsic mode loss, the inherited (Purcell) diagnostic sums
`rate * |<0|L_eff|1_survivor>|^2` over the eliminated device's defined
channels. `kappa` similarly sums its isolated 1-to-0 rates, which for a unit
lowering channel gives `kappa * |amplitude|^2`. Both routes keep the complete
transformed jump matrix of the mode with its own rate, including separate
thermal emission and absorption channels. They never replace a collective jump
by independent T1 channels. `EffectiveTerms` are captured in the devices' own
coordinates and use the ordinary basis and frame compiler, without a second
band-removal approximation. A static collective jump requires one removable
global phase in the selected frame, so unequal band phases require a compatible
common frame or the lab frame. A solve with `dissipation=False` leaves the jump
out, so it skips this check.

Reducing an excitation-conserving model records each retained channel's total
level change in `EffectiveTerms.excitation_changes`. A projected surviving
operator keeps the change of the operator that the device defines. A port on a surviving mode
keeps the change of its target's operator, built at compile time, and a
transformed port operator carries the change of the port it replaces. Band
decomposition treats every other total change as a structural zero, so this
check gives the same answer for concrete values and under `jax.grad` or
`jax.jit`. An operator that crosses an earlier map without explicit level
changes uses the entries of its retained matrix.

A surviving operator outside the SW generator's proven support keeps the
device's own coordinates. The projection records those unchanged tensor factors,
and serialization keeps them. Operators within the generator's support keep
their complete induced components and require compatible frame phases. The
second-order term can matter even when the first-order term is zero. Take two
transmon qubits at 5.00 and 5.40 GHz, each with a finite T1, on a 6.40 GHz bus
with `g = 70 MHz`, and eliminate the bus. The T1 jump of the first qubit is
proportional to its lowering operator `c = a_1`, and `P [S, c] P` is zero. The
second-order term adds a part that lowers the second qubit. On the vacuum and
one-excitation states, the carried jump is about `0.99875 a_1 - 0.00175 a_2`.
Here `-0.00175 = -(1/2)(g/Δ_1)(g/Δ_2)`, with `Δ_i` the bare detuning of qubit
`i` from the bus. The transmon anharmonicity changes the higher elements: from
`|11>` to `|10>`, the part is `-0.00122`. The part is small, but the cross
terms of the dissipator, such as `a_1 rho a_2†`, are linear in it, and it also
makes the jump collective. Its two parts turn at different frequencies under
`"rotating"`, so the reduced chip refuses that frame. It runs under `"auto"`,
`"lab"` or a common frame.

#### Reflection sections

Consider an external default port on a mode defined as a harmonic Fock mode. The
complete `c_eff` matrix becomes that port's joint operator on every survivor,
in their own coordinates. The reduction keeps the port's rate, phase,
scalar scattering and existing reference sections. For a port alone on its
plane, it places a `network.mode_reflection(...)` section (§3.3.2) at the core
end, which keeps the eliminated mode's own reflection:

```text
S_r(f) = ((w kappa_i - w kappa_e)/2 - i Omega) / ((w kappa_e + w kappa_i)/2 - i Omega)
Omega = 2π (f - f_tilde)
f_tilde = E(1_tilde_m) - E(0_tilde)
w = |<0_tilde|a|1_tilde_m>|^2
```

Here, `a` is the mode's lowering operator in the full product energy basis,
and the section uses the dressed transition and the rates `w kappa_e` and
`w kappa_i`. Both routes use the static Hamiltonian that they reduce, under the
source chip's approximation. The exact route reuses its labeled eigenvalues and
eigenvectors for the transition and the weight, without another
diagonalization. The SW route computes complete second-order energies:

```text
eps(n) = h_nn + sum_{k != n} |h_kn|^2 / (h_nn - h_kk)
f_tilde = eps(1_m) - eps(0)
```

The sum includes every intermediate state, including couplings within `Q`, and
uses the guarded division of the SW generator, so a coupled degeneracy raises.
For the weight, SW uses the ground and mode-excitation columns of `exp(-S2)`.
The first-order generator `S2` includes only couplings that touch either
state, and the exponential makes the first-order states orthonormal without a
diagonalization.

`kappa_e` is the bare port rate. The mode's own channels supply `kappa_i`, its
internal damping of `<a>`, including mode loss that an earlier elimination
carried to several devices. The sum reads every channel whose support contains
the mode, in energy coordinates:

```text
kappa_i = sum_L -2 rate_L Re <0|D†[L](a)|1_mode>
```

Here, `a` acts as the identity on the other support devices. A channel that
commutes with `a` adds nothing. Lowering channels add their rate, raising
channels subtract it, and pure dephasing adds it. The section drops damping
from survivor and other channels, of order `(g/Delta)^2 gamma_s`, and its
internal-loss bath is vacuum. It keeps the bare frequency of the first
touching survivor as `reference_freq` to select the square-root branch.

A reflection sweep obeys `S_full(f) ≈ S_r(f) S_reduced(f)`. The exact route
leaves out the frequency dependence of the Purcell coupling, of order
`(g/Delta)^2 kappa_e/Delta`, including across the eliminated resonance. With
frequencies in GHz and rates in 1/ns, the scale is
`(g/Delta)^2 kappa_e/(2π |Delta|)`. SW also misses the energy shifts beyond
second order. The following estimates assume RWA couplings `g_i` to survivors
at detunings `Delta_i = f_mode - f_i`, with `|g_i|` much smaller than
`|Delta_i|`. With one survivor, the leading frequency error is the fourth-order
term `g^4/Delta^3`. Several survivors without a coupling loop also leave a
fourth-order error. A coupling `J` between two survivors that both couple to
the mode closes a loop and adds the third-order term
`2 g_1 g_2 J/(Delta_1 Delta_2)`. A frequency error `delta_f` changes the
complex scattering amplitude by up to `8π delta_f/(w kappa_e)` near the dip.

#### Shared feedlines

On a shared feedline, the reduction excludes network-generated Hamiltonian
terms from both its input and its retained correction, and the network
regenerates these terms from the transformed ports. Reducing them with the
chip Hamiltonian would shift kept resonances by treating only part of the
directional coupling. A `network.mode_transmission(...)` section keeps the
removed mode's full `S_r(f)` on one leg, with the dressed frequency and rates
above. It uses the outbound leg unless kept readout ports lie only downstream,
and then the inbound leg. Ports that an earlier reduction transformed do not
count as kept readout ports.

Either leg preserves the weak-probe response from the line input. Near the
frequencies of kept ports beyond the section, the emitted or received field has
a dispersive error of scale `kappa_e / (2π |f_k - f_R|)`. Here `kappa_e` is the
section's dressed external rate, and `f_k` and `f_R` are the target and
removed-mode frequencies before this reduction. Beyond means downstream for the
outbound leg and upstream for the inbound leg. Dressed shifts can raise the
correction above this scale, so it is not a certified error bound. The
section's `validity` entry reports `kappa_over_delta` with the smallest
absolute detuning among those kept ports, or zero when none lie beyond, and
sets `is_valid` when `kappa_over_delta < 0.1`. This is a dispersive diagnostic,
not an accuracy guarantee. Reflection sections add no such entry.

#### Monitoring through a removed mode

Native monitoring records the Markov coupling `L` of each selected channel and
applies no reference section, also at the carrier. A record of the line output
through the section, or of a hidden channel that acted on the removed mode,
therefore lacks the mode's response to the line field. For a weak input `beta`
at `f`, the single-pole response of the mode gives
`<L_e> = -kappa_e beta / D_r(f)` and
`<sqrt(kappa_i) a> = -sqrt(kappa_e kappa_i) beta / D_r(f)`, with
`D_r(f) = (kappa_e + kappa_i)/2 + i 2π(f_r - f)`. This response is exact when
the mode decouples from the survivors. Both means stay finite as the dressing
vanishes, while the reduced means vanish with it. A solve therefore rejects
diffusive monitoring of these channels with a nonzero efficiency, as for a
multiport response below. On a shared line, the rule also rejects the line
record of kept emitters on the same line. The isolated pole changes the mean
field that reaches its port by `kappa_e / |D_r(f)|` of that field. This is
`2 kappa_e / (kappa_e + kappa_i)` at `f_r`, and `kappa_over_delta` estimates it
away from `f_r`. It is a mean-field correction, not a bound on the error of a
record. `OutputField` traces through the section keep the narrowband carrier
approximation of §3.3.2.

#### Multiport modes

A harmonic mode with several default lowering ports can instead keep one
coupled response at the original port locations. Each port must lie on a
distinct directional line that the series check above accepts. For the pole's
local incident and outgoing fields, the internal convention gives

```text
v_j = sqrt(w kappa_j) exp(i phi_j)
d(f) = (sum_j |v_j|² + w kappa_i)/2 - i 2π(f - f_tilde)
F(f) = I - v v† / d(f)
```

This is the passive linear transfer formula of
[Gough, Gohm and Yanagisawa][gough-gohm]. The off-diagonal entries scatter
between directions. For equal rates and phases on a two-way hanger, the
transmission and reflection obey `t = 1 + rho`. The reported VNA convention
conjugates this internal transfer.

The vacuum weak-probe solve keeps one scalar amplitude per removed mode. It
composes that amplitude with the transformed survivor ports through the
network's channel maps and series-product Hamiltonian terms. It therefore keeps
the pole's position, subsequent scattering, port phases and unequal rates. This
representation adds no device or Hilbert-space state, and independent scalar
sections on the two lines cannot replace it. The pole data survive copying,
parameter rebinding and serialization.

In a conserving model, a one-port mode on a line shared with a multiport mode
also keeps its pole at the original port. This holds before and after the
multiport mode is eliminated. Moving a scalar section across that mode would
change which incident or outgoing direction receives its phase and attenuation,
so the original graph determines the response for either elimination order.
Other one-port reductions keep their reference sections, including
nonconserving models.

The reduced quantum model keeps both transformed emission channels, and its
Markov dynamics do not keep the pole amplitude. Dispersive error remains in
these channels and in the retained Hamiltonian: omitted directional couplings
to the removed mode leave shifts of order `|J_network|²/|Delta|`. The
weak-probe composition restores those network paths in the frequency solve.
It omits survivor damping of the pole and correlations with the discarded
internal-loss bath, and the second-order SW energy error above remains, so the
dissipative reduction is not exact.

A kept mode on the same line also loses its return path through the pole.
Write the vacuum one-excitation drift of the reduced chip as `A = -iH - C†C/2`,
with `D_j(f) = h_j + i 2π(f_j - f)`. Here `h_j = -Re A_jj` is the amplitude
damping and `2π f_j = -Im A_jj` the diagonal frequency, not in general a
normal-mode frequency. The omitted pole `p` has `D_p = d` from above and
changes `D_k` of a kept mode `k` by the self-energy `-A_kp A_pk / D_p(f)`. The
result's `validity` entry `"<mode>_response"` reports

```text
self_energy_over_width = max_k |A_kp A_pk| / (|D_p(f_k)| h_k)
```

over the devices that the other ports target, and sets `is_valid` when the
value is below 0.1. The entry excludes a device that reaches the line only
through the transformed ports, whose error is the dispersive error that
`g_over_delta` reports. A one-way path has `A_kp = 0` or `A_pk = 0` and gives
zero, but zero does not exclude indirect feedback through other kept modes or
earlier poles. For a two-way hanger with rate `kappa` at each of the four ports
and no internal loss, the value is
`w kappa / |w kappa + i 2π(f_tilde - f_k)|`, which approaches one for
degenerate modes. The entry evaluates the ratio at `f_k`. Between `f_k` and
`f_tilde`, `|D_p D_k|` has a smaller minimum, so the ratio is a resonance
diagnostic, not a bound over frequency. The entry is `None` when the reduced
chip has no vacuum one-excitation model, for example with thermal occupation.

The coupled pole supports a conserving model's vacuum `VNA.sweep()` only.
Pumped, finite-power, noisy, excited-reference and general stationary field
routes reject it. A time-domain solve also rejects a coherent input that
reaches the pole's ports and an `OutputField` whose channel carries emission
from those ports. It rejects diffusive monitoring with a nonzero efficiency of
such a channel. The same rule covers a hidden channel that acted on the removed
mode, such as its internal loss or a thermal channel. The field and the record would
contain only the adiabatic part of the removed mode, so they would miss the
pole near its frequency. For those observables, keep the boundary mode.

`EffectiveTerms.omitted_responses` records each carried channel that lacks a
removed mode's response, including a transformed port. The record stays with the channel through later reductions,
also when the port network no longer holds the pole or the section. Pure-state
SSE monitors every channel, so it rejects every chip with such a channel. A
traced efficiency counts as nonzero, also when its value is zero.

Other outputs, SME records of other channels, and unconditional solves keep
their formula. Their accuracy depends on the reduced dynamics, because the pole
can act back on kept emitters through a two-way line. A channel that reaches
the removed mode only through dressing, such as the relaxation of a coupled
survivor, also misses part of the pole, in proportion to that dressing. Small
population errors can hide larger phase errors.

#### Chained port reductions

A port that an earlier elimination transformed already acts on every survivor
and reaches a later eliminated mode only through that dressing. The later
reduction transforms it like an inherited channel and gives it no section, so
you can eliminate both readout modes of a chip in either order. Like an
inherited channel, it drops its direct scattering through the later mode, of
order `rate |<0|L|1>|^2 / Delta`. Rather than approximate or double-count
them, quchip rejects custom or collective boundary operators and projected
survivors. It also rejects a nonlinear eliminated boundary target and a plane
carrying fields that do not pass the port in series.

#### Validity metrics

The result's `notes` record that the projection is exact for the spectrum but
approximate for dissipation, because the discarded `Q`-block dynamics also
dephase and decay. For each eliminated coupling, `validity` reports
`g_over_delta` and `min_block_gap`. `g_over_delta` is the second-order
smallness `|<1_s|H|1_c>| / |Delta|`, the resolved exchange element over the
bare detuning of the incoming chip, and `is_valid` requires it below 0.1. Parallel couplings
between the same two devices each report their combined element.
`min_block_gap` is the smallest bare-energy gap that the Sylvester generator
crossed. A small gap with a nonzero matrix element is the failure mode of the
perturbative expansion, even when every `g/Delta` is small.

### 10.5 State and observable maps

Device elimination leaves the defined frequencies and local bases of
surviving devices unchanged, and the retained Hamiltonian correction owns their
shifts. `effective_params` reports the reduction's transition diagnostics. Use
`chip.freq(...)` for the coupled transitions of a reduced chip. To reduce
another operating point, rebind the source model and eliminate again.

The retained correction is the route's retained Hamiltonian minus the reduced
chip's assembled matrix, both under the chip's approximation. Dressed calculations
use that same approximation. Under `method="exact"`, a reduced chip therefore
reproduces the source's labeled energies, and `reduced.static_zz(a, b)` equals
`effective_params["exchange"]["zz"]`. Under `method="sw"`, the reduced dressed
spectrum is the second-order one, so compare its diagnostics through
`effective_params`. Retained effective terms are part of the cache key for
dressed analysis, so attaching them to an already resolved chip invalidates
its cached dressing.

`result.mapping` captures source and target labels, dimensions and
lab-frame solver coordinates, and its `embedding` maps retained coordinates
into the source space. `project_operator(operator)` returns `B† O B`,
`project_state(state)` returns `B† psi` or `B† rho B`, and
`lift_state(state)` performs the reverse embedding. These methods accept full
numerical matrices, kernel objects and solver objects, and return kernel
objects. Projection keeps the lost norm or trace, so discarded
population stays visible and no state is silently renormalized. Express
rotating-frame trajectory states in lab coordinates before you use this map.

Exact reduction uses the same Löwdin embedding as its Hamiltonian and
removed-component channels. SW uses `B = exp(-S) P`, with the first-order
generator that the reduction already uses. This map is isometric, but the
dynamics stay perturbative and the SW Hamiltonian stays truncated at second
order. Jump operators use the same exponentiated first-order coordinate map,
which keeps their interpretation common with states and observables but does
not make the reduced dynamics or dissipation exact. Maps capture numerical
coordinates independently of later source edits.

### 10.6 Local reduction (`local=True`)

`eliminate(chip, device, local=True)` reduces a device from a patch without
assembling the full product space. The core is the device and every device
that shares a coupling, an effective Hamiltonian or a port with it. The SW
generator changes levels only on the core, but its coefficients can depend on
other patch devices: its denominators use `E = diag H`, so they read each term
whose diagonal part depends on a core level. The patch therefore holds:

- the core,
- the far device of each coupling whose diagonal part depends on a core level, such as a `CrossKerr` edge,
- the full support of each effective Hamiltonian that touches the core and whose diagonal part depends on a core level,
- every device that the operators of the device's ports act on in retained coordinates.

The reduction excludes network-generated Hamiltonians (§10.4), so devices
linked to the core only through a feedline do not enter the patch. The
numerical sub-chip holds independent copies of its local ports, with their
operators and rates. The full chip keeps the field wiring and reference
sections and regenerates its network terms from the transformed ports. A
collective port keeps its full operator support during transport.

The far-device rule reads the structure of a coupling, not its values. It
splits the coupling into operator products and drops their scalar coefficients.
No parameter values can then cancel a product, as in `(x - y) n_a n_b`, and a
traced reduction reads the same patch as a concrete one. A product leaves its
far device out only when its diagonal is exactly equal at each level of the
core device. The test has no tolerance. A factor that moves between the
coefficient and the operator therefore does not change the patch, and round-off
from a device basis change can only add a device to it. A product whose
operator is a function of a parameter, and a coupling on a device with a traced
energy basis, count as level-dependent. A device without a neighbour has no
generator, so its patch holds the device alone. Its reduction leaves the
device's ground-state energy and projected channels, which are multiples of the
identity, and the new `EffectiveTerms` hold them on the first other device
without a map.

The patch Hamiltonian includes each effective Hamiltonian on one patch device.
It also includes each effective Hamiltonian that touches the core and acts only
on the core, the far devices and the level-dependent supports. The reduction
replaces these effective Hamiltonians. Every other effective Hamiltonian keeps
its matrix: it keeps the mode's level, and its diagonal part does not change
the denominators, so the second-order reduction leaves it unchanged.

With this patch, the full-chip generator is the patch generator times the
identity on the other devices. A coupling from the patch to other devices
keeps the mode's level, so it adds nothing to `P [S, V] P`. In exact
arithmetic, the retained Hamiltonian, transformed channels and captured map
therefore equal those of the full-chip reduction, up to the numerical omission
described below. These steps read the patch as a sub-chip, so their cost
follows the patch's product space and the supports of the channels that it
carries. Devices and couplings outside the patch stay unchanged. `chi` comes
from the patch spectrum, so it omits dressing by devices outside the patch.

The removed mode's scattering section needs its own set of intermediate states
(§10.4). Its pole and weight include interactions that preserve the mode's
occupation, even outside the generator patch. The local route assembles the
states that one kept interaction can connect to the vacuum or to the mode's
first excitation. All local Hamiltonian terms contribute their diagonal
energies on those states, including spectator shifts. State selection uses
local dimensions and proved excitation conservation, so it also keeps
zero-valued couplings under tracing. The calculation uses the full route's SW
energy and weight formulas without a full product-space matrix. For a
conserving model, remote interactions cannot excite the vacuum, so this set
stays local to the removed mode. Nonconserving interactions can add spectator
excitations, and the cost then follows their combined state count and each
term's local support.

The correction is split in the energy coordinates of the patch survivors. The
part on one survivor is the normalized partial trace onto it, minus the mean,
and the first survivor's part also holds the mean. Each part is an
`EffectiveTerms` on its own device, and the rest acts on all patch survivors. A
later patch reads a single-device part only when it holds that device. In a
concrete remainder, quchip omits an entry and its transpose partner when both
are at or below one floating-point spacing of the patch Hamiltonian's largest
entry. Round-off residues then do not expand later patches. The retained terms
record the Frobenius norm of the omitted matrix in GHz, which bounds the change
in each eigenvalue from this omission. Traced remainders are kept.

The reduction transforms the channels of the removed device and couplings. It
also carries every retained channel that acts on the patch through the new
map. Devices outside the patch keep their coordinates, so each channel keeps
its own support. Channels with the same support share one `EffectiveTerms`,
and the rates stay separate from the operators.

Each local reduction captures a map from its patch survivors into its patch
and stores it on the terms of those survivors. Each earlier map whose source
devices meet the patch becomes a parent of the new map, in the order they
apply. A map can mix the devices it acts on, so `Chip.partition()` keeps each
map chain and its devices in one part. An operator passes through each map
whose source devices it acts on, and its other devices keep their coordinates.
An operator that a map already holds in retained coordinates, such as a
transformed port, starts after that map. A chain of local reductions therefore
never forms a full-space matrix: transported operators grow along the maps,
and the patches do not. In a ring, the loss of an early step can spread over
every device that later patches link, so the order of the steps sets the cost
(§10.7). A full-chip reduction after local ones keeps their maps as parents in
the same way. `result.mapping` extends the patch map by the identity on the
other devices and forms that matrix only when you read it.

`local=True` implements `method="sw"` only. The exact route uses the
whole-chip eigensystem, resolved into excitation sectors when possible, and
its dressed states are not local. Coupling and effective-terms
targets do not accept `local=True`. `active_patch()` and
`QuantumSequence.active_patch()` forward `local`.

### 10.7 Order of a chain of eliminations

`eliminate()` removes one device per call. Each step keeps second order in its
own couplings, so the order of a chain sets two results: how far the operators
of kept devices spread along the captured maps (§10.6), and which fourth-order
terms the chain keeps.

Operator size. A local step moves each operator support that meets its patch
onto the patch survivors. Take a ring of six transmons with four levels and a
coupling resonator between neighbours. If every coupler goes first, an
operator on one transmon spreads over all six, which is 4,096 states. If each
arc goes from one end, the operator stays on the kept transmons and at most one
more device.

Dropped exchange shift. Take a spectator `v`, a kept device `k` and a spectator
`u` that couples to both. Through `u`, the two exchange with
`J ≈ (g_ku g_uv / 2)(1/Δ_ku + 1/Δ_vu)`. If `u` goes first, its step makes `J`
an explicit `k`–`v` coupling, the step of `v` folds it, and the chain keeps the
shift `J²/Δ_kv` of `k`. If `v` goes first, its step folds `v` against `u`
alone, and the chain drops this shift. The shift is fourth order in the
couplings. For legs of similar size, dispersive couplings to `u` and
`|J/Δ_kv| ≪ 1`, it can be much larger than the fourth-order terms that every
order drops. Unequal legs, cancellations and other resonances can remove this
difference. The `g_over_delta` check of each fold does not show this omission.

Near-degenerate spectators. Each step also adds exchange between its patch
survivors. If two spectators `a` and `b` are close in frequency, an explicit
`a`–`b` exchange can make the later fold of the pair poor. While `a` and `b`
still couple to the device between them, no step folds them against each
other.

`eliminate_spectators(chip, keep)` and `active_patch()` choose each step by
these rules:

1. A spectator `v` waits while a spectator neighbour `u` has a kept neighbour `k` with
   `|E_v - E_k| < |E_v - E_u| / 2`.
2. A spectator `v` waits while its step would give two spectator neighbours `a` and `b` a nonzero
   exchange `x_ab + x_av x_vb (1/(E_a - E_v) + 1/(E_b - E_v)) / 2` of magnitude `0.1 |E'_a - E'_b|` or
   more. `E'_a = E_a + |x_av|² / (E_a - E_v)` is the estimated transition of `a` after the step, which
   can bring the pair closer. `v` also waits when `E_a` or `E_b` equals `E_v`. The pair does not stop
   the step when `x_ab` is nonzero and `|x_ab|` alone already reaches `0.1 |E_a - E_b|`. This rule
   screens the predicted fold of the pair. It does not make every later fold valid.
3. Among the spectators that do not wait, a device whose neighbours are all kept goes last. Then the
   step with the smallest widest support of a kept device's operator goes first, then the smallest
   sum of these supports, the smallest patch and chip order.

`E` is the diagonal transition energy `E(1) - E(0)` of each device on the
current chip, including the shifts of earlier steps, as the SW denominators do.
`x` is the current single-excitation exchange element. Both are read at the
chip's approximation, as the fold reads them. They hold only the
number-conserving terms, so without the RWA the rules omit the
counter-rotating virtual paths. Neighbours share a coupling, an effective
Hamiltonian or a port.

A model of the patch rules of §10.6 gives the neighbours, patches and supports.
It starts on the source chip, and each step links its patch survivors. When a
patch holds an interaction whose diagonal depends on the level of a device, the
SW denominators of the step read that level. The correction can then couple it
on the diagonal with the levels of the devices next to the removed one. The
model therefore lets later patches that hold these devices hold all the
survivors. This conservative rule can make a patch larger than the local
route's, and a larger patch can change later choices. The model reads no
reduced coordinates, so `local=True` and `local=False` give the same order. If
every spectator waits, rule 3 chooses among all of them, and the result's notes
name the step and what the chain omits. The order is a cost-and-accuracy
heuristic for dispersive chips, and it does not bound the error. The divisor 2
and the limit 0.1 were set from tests on rings, and the limit equals the
`g_over_delta` limit of a fold.

For example, take a ring of eight transmons at `5.32 - 0.07 i` GHz with
coupling resonators at `f_c + 0.02 i` GHz, and keep `q2 q3 q5 q6`. The default
order keeps each operator of a kept transmon within 256 states. For `(g, f_c)`
= (0.03, 6.30), (0.075, 7.20) and (0.05, 6.00) GHz, its largest f01 error is
2.8, 22.8 and 56.9 kHz. Each arc walked from one end gives 7.4, 98.1 and 98.9
kHz. Both orders give the same ZZ error within 2%.

Omitted shifts. A device that stays on the chip can still link a removed
spectator `v` to a kept device `k`. This happens when every spectator waits,
when `order=` removes `v` first, and when the mediator is kept, as with the
coupler next to a driven transmon in `active_patch(hops=1)`. No order recovers
the shift then. Each SW step therefore estimates the shift that it omits from
each kept device,

```text
δf_k = |Σ_u J_kv^(u)|² / (E_k - E_v)
```

from the current elements, where the paths of all mediators `u` add before
squaring. `omitted_shifts` holds the sum over steps, and the notes give each
term. This term makes the reduced transition of `k` differ by about `-δf_k`.
Take a transmon at 5.00 GHz with a kept coupler at 7.00 GHz, a spectator at
5.04 GHz and `g = 0.05` GHz on both legs. The estimate is -39.9 kHz, and the
f01 error is +39.7 kHz. On the ring above, wherever the f01 of the default
order and another order differ by more than 5 kHz, the difference of their
estimates matches that difference within 10%.

The estimate needs dispersive legs and `|J/Δ_kv|` below the fold limit 0.1.
With `v` 5 MHz from `k` in the example (`|J/Δ_kv|` = 0.25), it is already 6%
too large. Near resonance, `k` and `v` hybridize, so the omitted effect is not
a dispersive shift. Outside this regime, and when two of the transitions are
degenerate, the estimate is `None`. It is also `None` when `k` and `v` exchange
directly, because it omits the interference of the direct and mediated paths.
The estimate gets no validity flag beyond this regime check, because `|J/Δ_kv|`
measures mixing, not an acceptable frequency error. It reads the
number-conserving elements, as the rules do, so on a chip without the RWA it
omits the counter-rotating virtual paths. An empty `omitted_shifts` means that
no step found such a path. `method="exact"` with `local=False` keeps these
shifts when it reduces the original chip, because it diagonalizes the whole
chip, so it reports no estimate. It cannot restore a shift that an earlier SW
step dropped.

Each local step adds a note with the widest operator support of any device and
warns when one dense copy of that operator needs 256 MiB or more. Pass `order=`
to set the steps yourself. The default order compares values, so it raises
when `jax.jit` or `jax.grad` traces device parameters. Pass `order=` with the
`eliminated_labels` of a call without tracing.

## 11. Parametric edge control

Sources: [`quchip/control/drive.py`](https://github.com/quchip/quchip/blob/main/quchip/control/drive.py) (`ParametricDrive`), [`quchip/declarative/models.py`](https://github.com/quchip/quchip/blob/main/quchip/declarative/models.py) (`parametric_interaction`), [`quchip/transformations/retarget.py`](https://github.com/quchip/quchip/blob/main/quchip/transformations/retarget.py)

### 11.1 The pump conventions

A `ParametricDrive` pumps a modulable coupling, including `TunableCapacitive`
and `CrossKerr`. The envelope supplies a real modulation `A(t)` of its
strength in GHz, in two forms:

```text
freq omitted (baseband):  delta_g(t) = Re s(t)
freq = nu_d (tone):       delta_g(t) = Re[s(t) · e^(−i·2π·nu_d·t)]
```

The coupling's `parametric_interaction` hook defines the operator. The engine
selects its bands with the chip's approximation and preserves the real pump
waveform, and each retained weight vector carries its operator-frame phase, as
in §5.2.

For weak resonant difference-frequency modulation, write
`A cos(2pi nu_d t)=A(exp(+i2pi nu_d t)+exp(-i2pi nu_d t))/2`. One partner
becomes resonant with exchange, with coefficient `A/2` times the endpoint
matrix elements, so unit Fock charge elements give `A/2` directly. The default
`RWA()` removes pair-creation bands even with a sum-frequency pump. Use
`Exact()` or an adjoint-closed explicit selection to keep those bands.
[Didier et al.][didier] treat frequency-modulated transmons. Their model gives
parametric-gate context, not the conventions of quchip's coupling hooks.

### 11.2 Retargeting stranded control (`transformations/retarget.py`)

`eliminate()` converts control lines whose target it removes when a rule exists
for the line. The built-in rule converts a line of the class `FluxDrive` on an
eliminated exchange-mediating mode into one baseband `ParametricDrive` per
emitted edge. A subclass of `FluxDrive` has no rule, since it can change the
signal or the operator of the line. It applies only when
the line meets three conditions. Its authored operator has one band, of charge
zero, so that the whole signal multiplies the whole operator under every
approximation. The approximation of the source chip keeps that band. After the
chip's earlier coordinate maps, the operator must equal `N + beta I` for
some real `beta`. Here `N` is the mode's level operator (`diag(0, 1, ..., d-1)`
in its energy basis) in the same solver coordinates. A map can include
other devices in the support. On each of them `N` has an identity factor.
A shift that depends on the state of a spectator fails this test.
The tolerance is 1e-12 of the Frobenius norm of the traceless part of
`N` on this support. The check first subtracts the real first diagonal
element, so a large identity offset cannot widen the tolerance.
The line shifts `E_k - E_0`
by `k` times its signal, the perturbation of the gain (§10.2). Duffing
transmons, resonators and `FluxTunableTransmon` have it. A `Fluxonium` line is
its phase operator, a `ChargeBasisTransmon` has no flux operator, an earlier
map can turn `N` transverse, and a native operator `diag(0, 1)` mixes the
energy levels of a device whose Hamiltonian is not diagonal. Such a line has no
rule, so `eliminate()` raises before the reduction and says to unwire the line
or keep the target. A line with charge bands has no rule either, also when an
earlier map turns it into `N`: at a nonzero carrier, the default `RWA()`
filters the carrier partners of the nonzero-charge bands of a single-device
drive before the map (at a carrier of zero both partners stay), and the rule
refuses such a line under `Exact()` too, which is stricter than the physics
needs. A traced operator or level operator
whose entries cannot be read has no rule. The first pair's
pump keeps the flux line's label, and further edges receive unit-amplitude
`Crosstalk` copies of the scheduled signal. Every pump carries its own
`Gain(dJ_ab/domega_c)` (§10.2).

The conversion is linear in coupler-frequency modulation and second order in
the dispersive coupling, also when elimination uses `method="exact"`. It
assumes modulation small compared with the detunings and holds the charge
matrix elements fixed, so it is not the exact derivative of an exactly reduced
edge. Where the weight is undefined, at a nonzero path product over a zero
detuning (NaN, §10.2), the conversion raises an `EliminationError`. A path
with a zero product at zero detuning contributes 0, and the other paths still
count, so the line converts with the gain of those paths. The conversion
checks a weight that is a number, and passes on NaN for an undefined traced
weight, as under `jax.jit`. The gain moves the
exchange of each emitted edge, so the conversion also raises an
`EliminationError` unless the operator that the reduced chip applies for a unit
pump signal, under its approximation and in its retained coordinates, has the
element `<1_a 0_b|B|0_a 1_b> = u_ab` that the gain was normalized by, to a
relative 1e-9. A gain that is a number and zero needs no check of the
element: with `g_a = 0`, a chip whose pump lacks the element converts with a
zero gain. Where the comparison is traced, as under `jax.jit`, a mismatch
gives the pump a gain of NaN, as an undefined traced gain does, and a traced
gain of zero stays zero. The conversion also raises when the label of a further pump already names a line of the source equipment or a line
that a transform of its signal chain names, since a signal on that label would
add to the pump. The survivors' second-order Lamb-shift modulation is omitted
and recorded.
[Yan et al.][yan] give tunable-coupler context.

The gain is the quasistatic derivative of the exchange, so the conversion holds
for a modulation frequency small compared with the detunings. For a pump at the
difference frequency of two survivors under `RWA()`, the leading matrix
element of the source model is the single-path element
`g_a g_b / (Delta_a Delta_b)` of the rotating exchange, against the gain
`(g_a g_b / 2)(1/Delta_a^2 + 1/Delta_b^2)`. Three two-level devices at 5, 5.3
and 6.5 GHz with legs of 0.006 GHz give the gain 2.05000e-5 and the dressed
drive matrix element 1.99984e-5, so the reduced chip drives that exchange 2.5%
too strongly. Under `Exact()`, the path through `|1_a 1_b 1_c>` also
contributes at second order, and the same chip gives the gain 2.07654e-5 and
the dressed element 2.02635e-5, again 2.5% apart. Both coefficients take the
same factor `A/2` for the resonant component of a real cosine of amplitude `A`
(§11.1).

The conversion reproduces one quantity: the real gain `Re(S_ab/u_ab)` of each
emitted edge (§10.2), the derivative of the single-excitation exchange between
two survivors along the operator of that edge, at the operating point and at
second order in the legs. Limits of the conversion:

- Other matrix elements are not converted: higher levels, conditional shifts
  and excited spectators. A three-level Duffing survivor (anharmonicity
  -0.25 GHz, legs 0.06 GHz, `Exact()`) has the `|11>`-`|20>` derivative
  0.00263737 in the source and 0.00293667 from the pump. The pair-creation
  element of an emitted capacitive edge under `Exact()` takes the exchange gain.
- An exchange derivative that is not along the operator of the emitted edge is
  lost: with exchange-leg elements 0.06i and 0.06 GHz, the source derivative
  is +0.00205i and the pump gain is 0.
- Lines are converted one by one, so a signal that reaches the coupler and a
  survivor is not converted as one input.
- A response outside the emitted edges, such as through a leg of the coupler
  that only `EffectiveTerms` supply, gets no pump.
- The gain is a number of the reduction. A later `with_params()`, another
  approximation at the solve, or a background modulation of the coupler does
  not update it: a pump built under `Exact()` keeps 0.00207654 when the
  reduced chip is solved under `RWA()`, where a reduction under `RWA()` gives
  0.00205.
- Mixing inside the retained or the eliminated block, such as a direct
  coupling of the two survivors or a coupling through a spectator, is held
  fixed, so mixing that is not small against the detunings is outside the
  second-order gain.
- Loss is not modulated: the collapse channels, the port response and the
  coherent Hamiltonian of a cascade of the reduced chip stay at the operating
  point.
- Replay flux pulses by an unambiguous source line label. A removed device
  name can raise on the reduced chip, as `vz` on it does, or resolve to a
  generated pump: with survivors a, b and d, a bus named `flux_a_d` and its
  line named `flux`, `schedule("flux_a_d")` drives all three exchanges on
  the source and only the generated a-d pump on the reduced chip.
- The quasistatic limit and the omitted Lamb-shift modulation are stated above.

### 11.3 Schedule portability

The retargeted line keeps its label, and `schedule()` resolves drive-line
labels in device → coupling → line order, so a schedule call that names a
source line by an unambiguous label runs on the full and reduced chips. A
call that names the removed device can raise on the reduced chip or resolve
to a generated pump (§11.2). An emitted edge whose label names a line of the
source equipment would shadow that line, so `eliminate()` raises an
`EliminationError` that says to rename the line.
[`tests/physics_sentinel/test_eliminate_portability.py`](https://github.com/quchip/quchip/blob/main/tests/physics_sentinel/test_eliminate_portability.py)
applies identical schedules to both models and compares them with tolerances
derived from the validity metrics (`g/Delta`, `delta_omega/Delta`).

## 12. Engine assumptions

The engine assumes four physics properties:

1. Each frame generator is the isolated energy-level index operator, expressed in the selected solver basis. It need not equal a device's physical number operator.
2. Single-device and two-device operators can be decomposed by excitation-change bands.
3. The `"rotating"` frame uses each device's explicit reference or the chip-resolved dressed transition.
4. Each drive builds a complete analytic signal with an optional carrier, then
   implements `hamiltonian(target, signal)`. Control equipment transforms that
   signal before the destination drive maps its physical I/Q quadratures to
   target-local operators. The engine owns frame and band selection.

The engine does not hardcode transmon-specific or resonator-specific formulas,
backend-native operator types, or device-specific noise models beyond asking
each device for its collapse operators. Devices, couplings and drives supply
the domain-specific physics, and the engine handles their shared frame and RWA
bookkeeping. The array kernel builds the operators for the statics (§9),
reductions (§10), resolved model (§2.3) and solves. Each backend converts
the model to the format its solver accepts.

Backends keep every carrier analytic. dynamiqs evaluates each envelope
exactly. QuTiP interpolates each windowed envelope linearly on samples, with
exact nodes at the window edges and at the envelope's own features. Linear
interpolation with step `h` is off by at most `h² max|f''| / 8`, so QuTiP
samples each window with `h = sqrt(8 rtol max|f| / max|f''|)`, with `rtol` the
solver's (default `1e-6`) and `max|f''|` estimated from second differences of
the samples. The rate is never below 40 points/ns. For a Gaussian,
`max|f''| / max|f| = 1/σ²`, so `h = σ sqrt(8 rtol)`. A window that would need
more than 2,000,000 samples uses the exact envelope as a Python callable
instead, and quchip warns. The same limit applies to the grid used to
estimate the curvature. At `rtol = 1e-12`, the step `σ sqrt(8 rtol)` gives
about 2.1 million samples for a Gaussian that spans ±3σ, and a flat 60 μs
window needs 2.4 million at the base rate. Under JAX tracing of the times, QuTiP
also uses the callable.

## 13. JAX traceability boundaries

Band decomposition, coefficient construction, observable recombination and
the backend-free Hamiltonian IR preserve JAX arrays. A traced dense matrix
keeps every candidate band unless its structure is stated. Sparse layouts
list their entries. A matrix contribution can state its total excitation
changes (`PhysicsExpr.from_matrix(..., excitation_changes=...)`), as reductions
of excitation-conserving models do.

Two operations require concrete Python values.

- `Chip.dress()` builds dictionaries from the assignment indices and raises
  when the assignment is traced.
- Human-facing serialization and diagnostics coerce values to Python scalars.

For traced parameters use `Chip.energy()`, `Chip.freq(target, when=...)`,
`Chip.dispersive_shift()`, `Chip.state()` or `Chip.kerr_matrix()`. They use
the array kernel of §9 on every backend and on chips without a backend.
`label_eigensystem` in `quchip/engine/dressing.py` assigns the bare labels
to dressed states. The assignment is discrete, and a labeled energy stays
differentiable away from label changes and degeneracies. A static quantity
has zero derivative with respect to a loss rate on which it does not depend.

Local eigenvector derivatives use first-order Hermitian perturbation theory.
The numerical connection suppresses gaps at or below `N eps (E_max-E_min)`,
where `N` is the dimension that the device defines and `eps` the eigenvalue dtype precision.
This energy-origin-independent threshold treats unresolved gaps as tied. It
cannot define a unique eigenvector derivative at a degeneracy, and resolved
small gaps keep their inverse-gap response, which can be large. Higher
derivatives require nondegenerate eigensystems and stable phase pivots.

For a retained block of unresolved levels the local Hamiltonian is diagonal,
but its first-order change includes the off-diagonal entries of `V† dH V`.
Here `V` contains the retained local energy vectors. For a resolved pair the
change of basis cancels those entries. A derivative of the retained subspace
requires a gap between retained and discarded levels.

In a rotating frame the entry in row `i`, column `j` of that first-order
change acquires the phase `exp(2πi (i−j) f t)` for reference frequency `f`
in GHz and time `t` in ns. For deterministic dynamiqs evolution quchip
transports this variation in either solver basis. The unperturbed local
Hamiltonian stays constant. For a constant generator `A` and perturbation
`B exp(i ω t)`, the propagator response from `t₀` to `t` is

```text
∫[t₀,t] exp(A(t−s)) B exp(A(s−t₀)) exp(i ω s) ds .
```

For `Expm` quchip computes this integral by differentiating a block
exponential. Its dimension is twice that of the generator, hence `2d`
for kets or `2d²` for density matrices of a `d`-dimensional system. The
derivative can exceed the available memory even when the solve fits.
For adaptive integration a stationary initial ket can hide rapid oscillations
of the variation from the error estimator. At a retained tie the derivative
uses the same method with an auxiliary, uncoupled oscillation. Its frequency
accounts for the frame, explicit carriers, Hamiltonian and collapse rates at
the solver stages. This can increase the step count. An arbitrary envelope
can still vary between stages. Check convergence for the derivative itself.
Fixed steps and low-rank solves carry the phase at their own integration
stages. These rules cover deterministic solves and propagators. A static
snapshot alone does not encode the time-dependent variation.

When the algebra that the device defines proves that a local Hamiltonian is diagonal, the
coordinate axes are its energy vectors. Plain evaluation sorts the diagonal
energies, and equal energies keep the order that the device defines. Concrete device values
keep this sort, also inside a trace. Under JAX tracing, quchip keeps the
order that the device defines, so the energy vectors stay concrete. Proofs that read them,
such as excitation sectors and frame checks, then work as in plain evaluation.
Execution raises if traced energies leave that order, or if a dropped
level falls below a kept level, because plain evaluation would then select or
label the levels differently. For example, a `DuffingTransmon` with enough
levels that its spectrum turns over raises this error. Use fewer levels, or
truncate the eigenbasis below the turnover. Other local Hamiltonians use the
differentiable eigensolve above.

Numerical outputs can remain differentiable while concrete input validation is
skipped under tracing, and a finite derivative alone does not establish
accuracy. Other engine paths avoid implicit conversion to host arrays.

`Chip.resolve()`, `Chip.hamiltonian()` and their sequence forms accept traced
values on every backend. With no `backend` argument, `.matrix()` of a fixed
expression at a fixed time returns a NumPy array inside `jax.jit`,
`jax.vmap` and `jax.grad`. For a driven expression, tracing the evaluation
time `t` instead gives a JAX matrix. A chip parameter works the same way.
For example, with a fixed frequency `f` the energy of the first excitation
of `H/h = f n` is a number, and tracing `f` gives a slope of one. Tracing
a solve requires dynamiqs.

Check the convergence of derivatives independently of the state. Adaptive
step selection can miss a rapidly oscillating derivative when the state
itself is stationary. For example, evolve the ground state of a two-level
system with `H/h = n + g X` in GHz. At `g = 0` the derivative with respect
to `g` of the imaginary part of the excited amplitude is `−sin(2πt)` per
GHz. At 1 and 3 ns it vanishes. In a dynamiqs calculation, Tsit5 gave
4.28151 and −107376, and Dopri8 gave 0.00461949 and 3944. For a constant
generator prefer `Expm`, which gave 2.23e−14 and 1.54e−9 here. Tightening
the tolerance on the state alone can leave a large derivative error.

## 14. Audit pointers

To audit a physics path, start here:

- units and assembly boundary: [`quchip/engine/assembly.py`](https://github.com/quchip/quchip/blob/main/quchip/engine/assembly.py)
- frame resolution: [`quchip/engine/frames.py`](https://github.com/quchip/quchip/blob/main/quchip/engine/frames.py)
- observable preparation and demodulation: [`quchip/engine/observables.py`](https://github.com/quchip/quchip/blob/main/quchip/engine/observables.py) and [`quchip/dynamics/observables.py`](https://github.com/quchip/quchip/blob/main/quchip/dynamics/observables.py)
- dressing and public Hamiltonian APIs: [`quchip/chip/chip.py`](https://github.com/quchip/quchip/blob/main/quchip/chip/chip.py)
- adiabatic elimination and χ/κ reporting: [`quchip/transformations/`](https://github.com/quchip/quchip/tree/main/quchip/transformations)
- Schrieffer-Wolff kernels and the exact reduction route: [`quchip/analysis/sw.py`](https://github.com/quchip/quchip/blob/main/quchip/analysis/sw.py)
- control-line retargeting across reductions: [`quchip/transformations/retarget.py`](https://github.com/quchip/quchip/blob/main/quchip/transformations/retarget.py)

Some constructions are specific to quchip, and these tests check their stated
models and analytic comparisons, without certifying an error bound for
arbitrary devices or operating points:

- finite-temperature interference and receiver normalization (§8.2): [field-noise tests](https://github.com/quchip/quchip/blob/main/tests/test_field_noise.py) and [receiver tests](https://github.com/quchip/quchip/blob/main/tests/test_linear_measurement.py)
- passive-section expansions and retained-order estimates (§10.4): [port-elimination tests](https://github.com/quchip/quchip/blob/main/tests/test_eliminate_port_network.py)
- local-reduction equivalence (§10.6), which follows by extending the patch generator with the outside identity: [local-reduction tests](https://github.com/quchip/quchip/blob/main/tests/test_local_elimination.py)

## 15. Measurement of saved states

`SimulationResult.measure(*devices, t=None, basis="energy")` projects a kept ket
or density matrix in the captured local isolated energy bases, and `t=None`
selects the final state. A custom basis supplies orthonormal columns in those
energy coordinates in the stored integration frame, and quchip applies no
automatic phase-frame conversion to it. `basis="solver"` selects the solver's
product basis. quchip computes the joint probabilities before marginalizing
the unmeasured devices. Independent partition components can be combined at
the probability level.

Shot sampling applies the Born rule without further evolution.
`assignment[recorded, physical]` is column-stochastic. `IQReadout` defines one
conditional complex Gaussian distribution per physical outcome, and its total
mixture covariance includes both the within-outcome covariance and the
covariance of the conditional means. These readout models do not change solver
selection, return collapsed states, or describe continuous quantum
trajectories.

`IQReadout.from_wiring(chip, output, ...)` resolves a detector without quantum
evolution, and `result.iq_readout()` uses the simulation's captured wiring
instead. Both propagate supplied conditional coherent fields through the
captured output reference sections and downstream mixing, with unspecified
boundary channels in vacuum. Supplied means, returned detector IQ and receiver
transfers use the engineering convention of VNA, while simulation field traces
keep the physics convention. Conjugate stationary `output(...).raw_amplitude`
values before you use them as boundary templates. Both paths include
downstream added noise and ideal heterodyne vacuum through the propagation and
integration that VNA uses. Boundary thermal noise, device correlations and
transient field correlations are outside this coherent-field readout model,
but calibrated conditional distributions can include those effects instead. A
calibrated full covariance must not receive the same apparatus noise a second
time. Input baths and port decay remain in the defined quantum dynamics,
whatever the readout model.

## 16. Continuous trajectory monitoring

Native jump and diffusive solvers evolve the captured Hamiltonian and defined
channels. `with_monitoring` selects physical SLH couplings with their defined
phases. At efficiency eta, QuTiP receives sqrt(eta) exp(-i phase) L and
sqrt(1-eta) L, whose dissipators sum to D[L]. dynamiqs receives L and eta through
its native SME interface. Pure SSE cannot omit unobserved loss.

Native measurement records describe the selected `L` in the integration frame,
without the coherent incident `beta` or downstream receiver noise. Each
labelled jump must carry one phase. Even at equal rates, a trajectory
that records `X` and `Y` separately needs the lab frame (§4). Native
weighted jump averages include deterministic no-click paths. Truncation checks
are explicit and cover the available samples, and final-only coverage is
identified separately.

`TrajectoryResult.records()` gives the diffusive currents of both backends in
one layout, with shape `(runs, channels, intervals)`. QuTiP heterodyne adds a
quadrature axis before the intervals. A channel with collapse operator `L`,
which includes the square root of its rate, efficiency `eta` and phase `phase`
records

```text
I = 2 Re<c> + xi,    c = sqrt(eta) exp(-i phase) L
```

in 1/sqrt(ns). The homodyne noise `xi` has variance `1/Δt`. QuTiP heterodyne
records `2 Re<c> + xi_X` and `2 Im<c> + xi_Y`, and each noise has variance
`2/Δt`. QuTiP samples the signal at the start or the end of each interval, or
takes the mean of both, as `store_measurement` selects. dynamiqs divides the
increment of the integrated record by `Δt`, so its signal is the mean over the
interval. `records().sampling` names the choice: `"start"`, `"end"`, `"middle"`
for the mean of both ends, or `"mean"` for the mean over the interval. Take a
decaying coherent field with `L = a`, `eta = 1` and `<a>(0) = 1`. On the
interval `[0, 1]` ns, the signal is 2 at the start and 1.21306 at the end. The
mean of both ends (`"middle"`) is 1.60653, not the midpoint value 1.55760, and
the mean over the interval (`"mean"`) is 1.57388.

`clicks()` gives the click times and channels of each run with its sampling
weight `w_r`. An ensemble mean is `Σ_r w_r x_r`, plus the no-click run with
`no_click_weight` when QuTiP `improved_sampling` or dynamiqs smart sampling
solves that run apart. `full` marks a run that filled its dynamiqs `nmaxclick`
buffer, whose evolution can stop early. `run_expect(key)` gives the
expectation of each run without weights. See
[the solver guide](docs/reference/backends-and-solvers.md) and
[Wiseman and Milburn, chapter 4][wiseman].


## 17. Gate sets and propagators

Sources: [`quchip/results/propagator.py`](https://github.com/quchip/quchip/blob/main/quchip/results/propagator.py), [`quchip/gateset/`](https://github.com/quchip/quchip/tree/main/quchip/gateset)

### 17.1 Propagators and the computational frame

`QuantumSequence.propagator()` returns the lab-frame propagator
`U(t1, t0)` on solver coordinates from one solve, also when the solve runs in
the rotating frame: `U_lab = R(t1) U_solver R(t0)^†` with
`R(t) = exp(-2πi t Σ_i f_frame,i n_i)`, with the integration-frame
frequencies `f_frame,i` of §4.1. In native coordinates the rotation of
device i is `V_i diag(exp(-2πi t f_frame,i n)) V_i^†`, where the columns of
`V_i` are its energy eigenstates. With collapse channels the same endpoint
rule applies to the superoperator on column-stacked density matrices,
with `R* ⊗ R` in place of `R`. For selected columns the solver receives
the lab inputs rotated into the integration frame at `t0`, and the output
rotates back to the lab at `t1`.

A compact space uses energy labels. When a gate or a layer of parallel
gates runs on the product space, each local energy ket is expressed in the
device's solver basis. The same map embeds compact states into the product
space. Its adjoint projects the result back into the compact space.

The gate set projects the propagator on the dressed computational states
`W_c` of `chip.state()` and removes each device's dressed precession,

```text
V = W_c^† e^{2πi F t1} U(t1, t0) e^{-2πi F t0} W_c,    F = Σ_i f_i ñ_i,
```

with `f_i = chip.freq(i)` and `ñ_i` the dressed level label. This is the
dressed frame of §9.4 without its ground-energy phase: `V` is the matrix of
`subspace_propagator(qubits)` times `exp(-2πi E(0) (t1 - t0))`, from one solve
instead of one solve per input. An idle interval leaves only the static ZZ
phases. The part of each output column outside `W_c` is the leakage of that
input. A chip that does not conserve the excitation number uses `chip.state()`
on the product space for `W_c`.

Circuit inputs and reference states have unit weight. A register density
matrix must be Hermitian, positive semidefinite and have trace one. A gate
target must be unitary, even when the measured block leaks. If the readout
selects only some qubits, the ideal output is conditioned on the unread
qubits returning to zero. With zero weight in that projection, supply an
explicit target. An amplitude within four double-precision machine
epsilons per ideal gate of zero counts as empty. For a density matrix
add four epsilons per row for the factorization, then square the bound
to obtain the weight threshold. To avoid
subtracting probabilities of order one to obtain a rare outcome, quchip
projects the columns of a factor `A` of `ρ = AA†` before taking their
outer products. Near cancellation the relative error of the retained
amplitudes still grows as their size decreases.

Input checks allow eight single-precision machine epsilons for single
precision. For double precision they allow `1e-10` for states, `1e-9` for
ideal circuit gates and `1e-8` for gate fidelity targets. After checking
the input, quchip restores unit norm for a ket. It removes the negative
part of a density matrix resolved above eigensolver roundoff, then
restores trace one. This retains small populations in unrelated levels.
One polar iteration reduces the gate's unitarity error to second order.
The measured output receives none of these corrections.

For a measured state `ρ` and reference `σ`, the state fidelity is the square
of the trace norm of `√σ √ρ`. It obeys `F(pρ, σ) = p F(ρ, σ)`, so the
measured output keeps its loss. Equivalently, with `ρ = AA†` and
`σ = BB†`, use the squared trace norm of `B†A`. To form the factors,
quchip scales out nonzero diagonal populations when the coherences
permit it. Eigenvalues at or below the largest scaled eigenvalue times
the dimension and double-precision machine epsilon count as zero. This
keeps small diagonal populations while suppressing roundoff in the
null space. A nearly singular coherent mixture can still lose rank at
this precision.

For a scaled matrix `C`, quchip differentiates `R² = C` at fixed scaling
by solving `R dR + dR R = dC` in the eigenbasis of `R`. The
denominators are sums of square roots, so repeated positive eigenvalues
cause no singularity. The derivative assumes fixed rank. It need not
exist where a population or a singular value first becomes nonzero.

### 17.2 Virtual Z and placement

`vz(q, θ)` shifts the phase of every later pulse in frame `q`. On a segment
whose Hamiltonian is covariant (below), this equals conjugation by
`exp(iθN)` with `N` the total excitation number. A circuit `RZ_q(λ)` is
`vz(q, -λ)` and costs no time. A circuit ends with the correction
`Π_q RZ_q(-F_q)`, where `F_q` sums the `vz` angles of frame `q`. This follows
[McKay et al.][mckay].

A gate solved once at start time 0 is reused at start time `τ` and frame offset
`θ` as

```text
U_τ = C U_0 C^†,    C = exp(i(θ - 2π f_c τ) N),
```

where `f_c` is the carrier `freq` of the gate's pulses. Detunings are referenced
to each pulse's start, so they do not enter `C`. For a linear, time-invariant
signal chain, the gate set converts each pulse alone to find the delivered
terms and their time windows. Delays and crosstalk move and copy these windows. The
gate splits into pieces where no delivered window is open, and a piece is
reused when:

- each static term conserves `N`, each collapse operator changes `N` by one
  fixed charge, and the chip has no time-dependent terms of its own;
- each transform of the signal chain sets `linear_time_invariant`, as the
  built-in delays, gains, and crosstalk do, so the delivered field of a piece
  is the sum of its pulses' fields and each moves with its pulse;
- the carrier pulses of the piece share one `freq` `f_c` and one frame;
- each delivered term of a pulse has one charge `q`. A term of a carrier
  pulse turns by `exp(iqθ)` when the pulse phase turns by `θ`. A term of a
  baseband pulse in a carrier piece has charge 0: `C` would turn a transverse
  baseband term that a time shift and a `vz` leave unchanged;
- the drive builds the pulse's signal with the shared `signal()`, and each
  term is built from the pulse envelope, carriers, and the standard signal
  algebra, with no coefficient of absolute time.

Under the second, third, and last conditions, a carrier pulse that starts `τ`
later gives the field of the same pulse with its phase turned by `-2π f_c τ`,
moved by `τ`. The phase condition therefore also covers the start time. The
gate set proves it on the structure of each delivered coefficient. It converts
each carrier pulse again with a stand-in for its phase. The stand-in has no
arithmetic, comparison, hash, conversion, or truth value, so the conversion can
only store it. It must reach each delivered tree only as the angle of a polar
scale, and the tree must equal the first conversion everywhere else. Such a
polar scale carries phase harmonic 1. A sum takes the union of its children's
harmonics, a product adds them, a conjugate negates them, a real or imaginary
part takes both signs, and an integer power adds them that many times. A term
passes when its only harmonic is its charge `q`, which holds for every phase,
amplitude, and envelope. A conversion that computes with the phase fails the
term, even when the result is the same field: `E(t) cos φ` written as a scale
factor fails, and `Re(e^{iφ} E(t))` is checked. A conversion that tests the
phase value also fails, for example one that changes the field only at `φ =
0`. It fails at every phase, before a placement reaches that value. The signal
bands of a term do not settle this. At zero delivered frequency, `f_c + δ =
0`, both sidebands of a pulse fall on one band, and a flux pulse then changes
its amplitude, not its phase, when the phase turns.

A chip without the RWA fails the first condition. A piece that fails is solved
again at each new placement, and the report states the reason. If a transform
does not declare linearity and time invariance, the gate set solves the entire
circuit together (§17.5). A drive that
overrides `signal()` fails the last condition, because the gate set cannot
follow how its field moves with the start time. A drive that only defines its
own `hamiltonian()` keeps reuse when its terms pass the phase check.

### 17.3 Calibration residual

A native gate has knobs (pulse fields with bounds and scales), an ideal
unitary `U`, and free virtual-Z qubits. The calibration block holds the gate's
qubits and, by default, the gate-set qubits that the gate's delivered pulses
act on (signal-chain crosstalk included) or that a coupling path reaches
without passing another gate-set qubit. The target is `U ⊗ I` on this joint
block, and each spectator gets a free virtual Z, so static ZZ and drive
crosstalk during the gate enter the objective. The fit minimizes `|r|²` over
the knobs, a phase `φ_q` per free qubit, and a global phase `γ`:

```text
M = (U ⊗ I)^† Z(φ) V,    r = [(M - e^{iγ} I)/√(d+1), ℓ/√d],
```

where `ℓ` holds the leaked amplitudes. At the optimal `γ`,
`|r|² = 1 - F_avg + (d - |Tr M|)²/(d(d+1))`. The second term is of higher
order in the gate error, so near a good gate `|r|²` and `1 - F_avg` agree to
leading order. The knob columns of the Jacobian are forward differences with
a fixed step of `1e-4` in the scaled knobs, shortened to the distance to a
bound when both bounds are closer, and the phase columns are exact.
The calibrated sequence ends with `vz(q, -φ_q)`.

`GateCalibration.channel` maps `ρ` to `B ρ B†` with `B = Z(φ) V`. The
calibration solve omits dissipation even on a chip with collapse channels.
Only leakage out of the computational subspace reduces the trace. The
channel records `(0, fit_duration)` in ns. The end is the later of the
scheduled end, including any trailing idle, and the end of the last
delivered field. The pulse sequence alone can therefore understate the
fit duration. A virtual gate can have zero duration. Later changes to
the chip leave the original interval on the report.

The report gives the error after the ideal gate, as cycle benchmarking and
cycle error reconstruction define it. Its generator is `H = i log U_P`, where
`U_P` is the polar part of `Z(φ) V (U ⊗ I)^† = (U ⊗ I) M (U ⊗ I)^†`, and its
Pauli coefficients are `Tr(P H)/d` (a rotation `θ` about `P` gives `θ/2`).
The error before the gate, the polar part of `M`, has the same eigenphases
and worst-case distance. It also gives the leakage, the Jacobian condition number and its
change under a ten times smaller step, knobs at a bound, the infidelity of
the gate's own block with all spectators in `|0>`, with each other gate-set
qubit in `|1>`, and in the computational state of the other qubits where it
is largest (all with the implemented corrections, read from the composed gate
on every gate-set qubit), and the infidelity after `N` repetitions. Over
sampled start times in [0, 100) ns at fixed frame offsets, it gives the
smallest and largest `1 - F_avg` with the implemented corrections. A
reusable gate with one carrier changes with the start time by the
conjugation by `C`, expressed in the computational frame. When the ideal
commutes with it, as for the built-in SX and X, only the
orientation of the coherent error changes and `F_avg` stays the same.
Otherwise the operation itself changes with the start time: an SX on a 5 GHz
qubit driven at `freq = 4.99` with `detuning = 0.01` has its axis turned by
90° when it starts 25 ns later, and its `F_avg` against SX drops to 0.5. A
gate whose pieces use different carriers turns each piece with its own
carrier, so its error can change with the start time even when the intended
action of each piece commutes with its own rotation. For two transmons
100 MHz apart with `g = 3 MHz`, the echoed CR of §17.4 has
`1 - F_avg = 5.0e-5` at its calibration start and between `3.7e-5` and
`1.4e-4` over the sampled starts. Its dominant observed harmonic has a
period of `1/(2 Δf) = 5 ns`, which fits interference between the errors of
the two CR halves, between which the echo flips the control. Other error
terms can have other periods. The cache applies these changes exactly, and the
fit at start 0 does not average over them. The `solver_floor`
status is a heuristic: the integrator's unitarity defect does not bound a
coherent phase error.

The free spectator Z is a frame update in program order. A later pulse in the
spectator's frame that overlaps the gate in time sees the update for its whole
duration, so such overlapping gates are solved together and do not inherit
the isolated calibration's fidelity.

### 17.4 Built-in natives

`drag_sx()` schedules one `GaussianDRAG` pulse at the dressed qubit frequency
with phase `-arg m`, where `m = Σ_l H_l(f) m_l` is the delivered `0 -> 1`
element of §6.2.1: the dressed element of each line that the signal chain
reaches, times the chain's transfer at the carrier. The seeds are
`β = 1/(4π |α|)` and the amplitude of `Chip.rotation_amplitude()`,
`A = θ/(2π |m| |∫E dt|)` (§6.2.1). The knobs are the amplitude and `β`, which
keeps the fit small. The pulse detuning is an optional knob, bounded to ±5 MHz.
It can lower the joint error, for example by centering the carrier between the
frequencies that a spectator ZZ shift gives, but near the optimum of `β` a
detuning and a change of `β` act almost alike. With both knobs and a spectator
in the block, the fit on two transmons 100 MHz apart moved to the detuning bound
with `β ≈ ±10 ns`. For an X fit with `spectators="none"` next to a neighbor 100
MHz away with `g = 3 MHz`, scored with the neighbor in `|0>`, a 30 ns ±4σ pulse
has `1 - F_avg = 1.5e-4`, mostly population left in the neighbor. The defaults
(40 ns, ±3σ) give `1.9e-6`.

`cross_resonance()` drives the control at the target frequency. The seeds are
the complex amplitudes `a` of the CR tone and `c` of the target tone that solve

```text
z_a a + z_c c = 1/(4 h ∫E dt),        x_a a + x_c c = s N/∫E dt
```

for `h` halves. With `m_0` and `m_1` the delivered elements (§6.2.1) of the CR
tone on the target's `0 -> 1` transition with the control in 0 and in 1,
`z_a = (m_0 - m_1)/2` and `x_a = (m_0 + m_1)/2`. On a line without transforms
these are the susceptibility coefficients `C_Z/A` and `C_I/A` of §9.2.
`z_c = (t_0 - t_1)/2` and `x_c = (t_0 + t_1)/2` come from the delivered elements
`t_0` and `t_1` of the target tone, so crosstalk between the two lines enters
both equations. The chain enters at the carrier frequency only, so envelope
bandwidth and delays that differ between paths are left out. The first equation
sets the ZX angle to π/2 over the gate. The template has `N = 0`, so the target
tone cancels IX. The echoed form runs CR+, the calibrated X on the control, CR-
with both tones shifted by π, and X again. The default Gaussian edge width
is `σ = 6/(2πd)`. For dressed detuning `Δ = f_c - f_t` and control
anharmonicity `α_c`, the nearest transition sets
`d = min(|Δ|, |Δ + α_c|, |2Δ + α_c|)`. These detunings correspond to the
control's 0–1, 1–2 and two-photon 0–2 transitions. A two-level control uses
`d = |Δ|`. If a specified duration fits only the shorter edges based on
`|Δ|`, quchip uses those edges and warns. For a fixed pulse, the joins
between the Gaussian edges and the plateau contribute a spectral amplitude
that falls as the inverse cube of the frequency offset.

Rotary seeds (Sundaresan et al., PRX Quantum 1, 020318 (2020)) have `N > 0` and
`s = ±1`. The target tone then turns the target by `N` turns per half about the
ZX axis, along it or against it. CR- reverses the tone, and IX commutes with ZX
and with the X on the control, so the two turns cancel for any `N`. With
`θ(t) = 2πN ∫_0^t E / ∫_0^T E` on one half, a static `ζ Z_t Z_s/4` between the
target and a spectator gives a first-order term of size
`(πζ/2) |∫ cos(θ(t) - θ(T)/2) dt|` in the error generator after the gate for
that half. The sine part vanishes for a symmetric tone. The seeds take `N` at
the zeros of this integral below a peak target-tone Rabi rate of `|α|/8` of the
target, and the knob keeps the same bound. The two tones together drive the
target at a peak rate of `N/∫E dt ± 1/(4h ∫E dt)` in the two control states, so
the seeds also stop at the `N` where this rate reaches `|α|/8`. A pair whose
cancellation tone meets or exceeds the target-tone bound already at `N = 0`, as
when line crosstalk carries the CR tone to the target's line, gets no rotary
seeds and no cancellation-amplitude bound, as with `rotary=False`. The
weak-drive rule of an automatic CR duration holds for the template, at `N = 0`.
A rotary seed can drive the control harder, and the fit screens it. The zeros
are whole turns for a square tone and lie between whole turns for Gaussian
edges: `N = 0.72, 1.62, 2.59, 3.58, 4.58` for a 200 ns half with 47.7 ns edges.
The ZX term adds ±1/8 turn per half with the control state, so the two control
branches have different zeros and a residual of first order in `ζ` stays: the
seeds reduce this term but do not remove it. In a model of the control, target,
and spectator with only these IX, ZX, and ZZ terms and instantaneous echoes, the
norm of the target-spectator part of the error generator at `N = 2.59` is 6% of
its value at `N = 0`, and the part beyond first order falls as `ζ²`. The ZZ
during the echo pulses, when the tones are off, also contributes. The first echo
falls after the target has turned by `N` turns, so this part depends on `N` too,
and it combines with the residual of the halves as a vector of error-generator
coefficients, not by adding norms. The gate set solves each rotary seed once,
with the virtual-Z phases fitted, fits from the template and from the two best
seeds, and keeps the lowest cost. A calibration that runs again from fitted
knobs and keeps them screens no seeds. `PulseGateSet.standard()` adds the seeds when
the target couples to another gate-set qubit, directly or through devices that
are not gate-set qubits.

### 17.5 Circuits

A circuit compiles to one `QuantumSequence`. Let `D` be the duration of
the original template or a longer explicit duration. A native reserves all
its qubits for `max(D, T)`, where `T` is the length of its fitted program
including delays. During the fit the same rule applies to each trial program.
An idle advances a qubit even if it has no drive line. Under serial scheduling,
a single idle on several qubits advances them together. At zero duration
the lab propagator is the identity. The virtual frame shifts still act on
the computational amplitudes.

The solver window extends to the end of the last delivered field. A line
delay can extend that window without moving the next scheduled gate. A
drive that overrides `signal()` can vary its delay with the start time.
The gate set resolves its fields at each placement. A switch in the signal
chain can suppress a pulse at time zero, transmit it at a later start,
or select a longer path in the presence of another pulse. When any transform
lacks a declaration of linearity and time invariance, the gate set finds
the delivered windows from the complete program at every calibration trial
and in the placed circuit. It solves the circuit in one piece even for
disjoint gates. A later pulse can change the field delivered by an earlier
one, so its propagator in isolation need not apply.

Gates with disjoint windows can reuse their cached propagators when they
satisfy the placement rule. Idle intervals use the eigensystem of the static
lab Hamiltonian. The solver handles overlapping windows together once per
placement. This includes consecutive gates when a line delay exceeds the
idle between them. Under an automatic excitation cutoff, a circuit with overlapping
gates is solved in one piece instead (§17.6). The composed unitary matches a
direct solve of the same schedule to the solver tolerance. With QuTiP, the
linear interpolation of windowed envelopes adds an error that the solver's
`rtol` sets (§12). On the dynamiqs backend, RZ angles can be JAX tracers.
Inside `jax.jit`, the gate set solves each gate with fixed pulses, and each
group of overlapping gates that no traced angle reaches, once outside the
trace, so the compiled function holds only the algebra of the angles.

`PulseGateSet.run()` solves the schedule once and maps the final lab-frame
state with `e^{2πi F T}`, `W_c^†`, and the virtual-Z correction of
§17.2. The qutip-qip processor of `quchip.interop.qutip_qip` integrates the same
Hamiltonian in the gate set's frame with `qutip.mesolve`, returns to the lab
frame with `R(T)`, and applies the same map.

### 17.6 Excitation cutoff

Gate-set solves use the chip's space policy. Without one, and when the product
space has more than 64 states, the gate set selects
`ExcitationCutoff(max_total=K)` with `K = n + 1` for `n` gate-set qubits. It
raises `K` until each template block, its leakage, and its average gate
fidelity change by less than `1e-6` at `K + 1`. After calibration it compares
each calibrated gate at `K` and `K + 1`. When one changes by more, it raises
`K` and calibrates again from the fitted knobs, up to the full product space.
Both checks use the block with the other gate-set qubits in level 0 and again
with all of them in level 1. A
cached gate acts on every register state, and the second context holds the
most excitations, so it comes closest to the cutoff. Under the RWA the cutoff
projector commutes with `N`, so the placement rule of §17.2 still holds.

Each drive adds a transient excitation to the state it acts on, so gates that
run at the same time need more headroom than one gate. On a chain of four
transmons at `K = n + 2`, one echoed CR gate matches the full space to `3e-8`,
but two at once differ by `5e-6`, and four 10 ns X gates at once by `8e-4`.
Under an automatic cutoff, `unitary()` and `run()` count the gates at once from
the windows of §17.5, which end at each gate's last delivered field, and solve a
circuit with up to `m` of them in one piece at `K + m - 1`, capped at the full
product space. Gates at once can end with population above `K`, for example in
`|22>` after two strong pulses on levels without anharmonicity. Composed on the
`K` space, each window would drop that population at its end, and the dropped
amplitudes would add up over later windows. The extra excitation per gate and
the check with the other qubits in level 1 are heuristics, not bounds, and
`space=` sets the cutoff by hand.

### 17.7 Bound values

`PulseGateSet.with_params()` evaluates the calibrated gates at other chip and pulse
values without a new calibration. The pulses keep their calibrated carriers,
phases, virtual-Z corrections and timing, apart from the bound values. The
dressed computational states and the idle eigensystem come from the bound
chip, while the frame clocks keep the calibrated dressed frequencies. A qubit
moved by `δ` therefore idles against its calibrated clock, and an idle of length
`T` on one qubit has `1 - F_avg = (2/3) sin²(πδT)`. The pieces of §17.2, their
time windows, the excitation cutoff and the spectators stay as calibrated.
Concrete bound values must keep each window and the reuse of each reused piece,
which the gate set checks when it first uses each gate. It compares the
original and bound windows at every placement if a drive overrides
`signal()` or a signal transform lacks declared linearity and time
invariance. The check includes the other pulses in the schedule.
A binding that moves a delivered window requires a new calibration. A
drive or transform that makes a window depend on a traced value cannot
supply the concrete timing the gate set needs. When chip values are traced,
every bound chip value must
leave the windows fixed by structure: device, coupling and port values, values
of a drive that does not build its own signal, and the factor of a `Gain` or
the amplitude and phase of a crosstalk. With traced chip values, and after a
binding of a pulse carrier, a gate is solved at each placement.

[koch]: https://arxiv.org/abs/cond-mat/0703002
[vool]: https://arxiv.org/abs/1610.03438
[rasmussen]: https://arxiv.org/abs/2103.01225
[fluxonium-ref]: https://arxiv.org/abs/0906.0831
[lindblad]: https://doi.org/10.1007/BF01608499
[input-output]: https://doi.org/10.1103/PhysRevA.31.3761
[series-product]: https://arxiv.org/abs/0707.0048
[feedback]: https://arxiv.org/abs/0804.3442
[kockum]: https://arxiv.org/abs/1406.0350
[caves]: https://doi.org/10.1103/PhysRevD.26.1817
[wiseman]: https://doi.org/10.1017/CBO9780511813948
[mckay]: https://doi.org/10.1103/PhysRevA.96.022330
[magesan]: https://arxiv.org/abs/1804.04073
[malekakhlagh]: https://arxiv.org/abs/2005.00133
[bravyi]: https://arxiv.org/abs/1105.0675
[lowdin]: https://doi.org/10.1063/1.1747632
[des-cloizeaux]: https://doi.org/10.1016/0029-5582(60)90177-2
[krantz]: https://arxiv.org/abs/1904.06560
[blais]: https://arxiv.org/abs/2005.12667
[didier]: https://arxiv.org/abs/1706.06566
[yan]: https://doi.org/10.1103/PhysRevApplied.10.054062
[beaudoin]: https://arxiv.org/abs/1107.3990
[gough-gohm]: https://arxiv.org/abs/0807.2338
