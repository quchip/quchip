# Guides

Learn the main quchip workflows: coupled models, pulse simulations,
microwave measurements, reductions and fitting.

New to quchip? Start with {doc}`your first chip <defining-and-inspecting-a-chip>`.

- {doc}`Extending quchip <../extensions>`: declare your own operators, models and controls.
- {doc}`Import circuits from scqubits <scqubits>`: turn scqubits devices and
  coupled systems into quchip models, and export them back.

## Spectra and dynamics

- {doc}`Spectra and parameter sweeps <statics-and-parameter-studies>`:
  compare dressed observables and track states through avoided crossings.
- {doc}`Pulses, leakage, and readout <dynamics-pulses-and-readout>`:
  compare pulse bandwidth, leakage, and conditional resonator response.
- {doc}`What happens during a qubit measurement? <continuous-measurement>`:
  follow single trajectories, map their density, and condition on an endpoint.

## Gates and circuits

- {doc}`Gate sets and circuits <gate-sets>`:
  calibrate native gates and compose circuits from their cached propagators.
- {doc}`Calibration environments <calibration-environments>`:
  train and compare calibration agents on simulated chips with crosstalk,
  drift, readout errors and finite shots.

## Microwave networks

- {doc}`Readout and fridge wiring <steady-state-and-vna>`:
  calculate VNA traces and qubit readout with receiver noise.
- {doc}`Resonance fluorescence and photon correlations <resonance-fluorescence>`:
  read the output spectrum, `g1` and `g2` of a driven emitter.

## Model reduction and fitting

- {doc}`Model reduction <chip-transformations>`:
  compare a reduced model with the full pulse simulation.
- {doc}`Gradients and parameter fitting <differentiability>`:
  differentiate observables and fit shared model parameters.

## From the talk

The {doc}`SQA 2026 examples <from-sqa-2026>` cover five short calculations
from the talk.

For studies of specific physical questions, see {doc}`../studies/index`.
For API choices and common pitfalls, see the {doc}`cookbook <../cookbook>`.

```{toctree}
:hidden:
:maxdepth: 1

Extending quchip <../extensions>
Import circuits from scqubits <scqubits>
Spectra and parameter sweeps <statics-and-parameter-studies>
Pulses, leakage, and readout <dynamics-pulses-and-readout>
Readout and fridge wiring <steady-state-and-vna>
Resonance fluorescence and photon correlations <resonance-fluorescence>
Model reduction <chip-transformations>
Gradients and parameter fitting <differentiability>
Cookbook <../cookbook>
SQA 2026 examples <from-sqa-2026>
What happens during a qubit measurement? <continuous-measurement>
Gate sets and circuits <gate-sets>
Calibration environments <calibration-environments>
```
