<p align="center">
  <a href="https://quchip.org">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://docs.quchip.org/_static/quchip-wordmark-dark.png">
      <source media="(prefers-color-scheme: light)" srcset="https://docs.quchip.org/_static/quchip-wordmark-light.png">
      <img src="https://docs.quchip.org/_static/quchip-wordmark-light.png" alt="quchip" width="400">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://quchip.org">Website</a> ·
  <a href="https://docs.quchip.org">Documentation</a> ·
  <a href="https://arxiv.org/abs/2607.17081">Paper</a>
</p>

<p align="center">
  <a href="https://pypi.org/project/quchip/"><img src="https://img.shields.io/pypi/v/quchip" alt="PyPI version"></a>
  <a href="#project-status-and-contributing"><img src="https://img.shields.io/badge/status-alpha-orange" alt="Project status: alpha"></a>
  <a href="https://pypi.org/project/quchip/"><img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11 or newer"></a>
  <a href="https://github.com/quchip/quchip/actions/workflows/ci.yml"><img src="https://github.com/quchip/quchip/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
  <a href="https://docs.quchip.org"><img src="https://github.com/quchip/quchip/actions/workflows/docs.yml/badge.svg?branch=main" alt="Documentation build status"></a>
</p>

`quchip` is an open-source Python package to model quantum devices. Define a
chip once, by its devices, couplings, losses, control lines, and ports, and
use it for static spectra, steady-state responses, and lossy pulse dynamics.
quchip can reduce a large chip by capping its excitation number or
eliminating devices, and with the JAX backend one derivative can run through
all three simulations. The built-in models cover circuit QED, and custom Hamiltonians,
operators, and loss channels describe other systems.

> [!WARNING]
> quchip is an alpha-stage 0.x project. Minor releases can change public APIs, so pin an exact version when reproducibility matters.

## Install

`quchip` requires Python 3.11 or newer.

```bash
python -m pip install "quchip[dynamics]"
```

`pip install quchip` installs the core, which defines chips and computes their
dressed statics, reductions and fits. The `dynamics` extra adds QuTiP for pulse
simulations, steady states and the VNA, as in the example below. Other extras add
the dynamiqs backend (`dynamiqs`), plots (`viz`), scqubits (`scqubits`), or all
of these (`all`). The [installation page](https://docs.quchip.org/get-started/installation.html)
lists what each one installs. Extras can be combined. To install the current source instead:

```bash
git clone https://github.com/quchip/quchip.git
cd quchip
python -m pip install ".[dynamics]"
```

## Define and simulate a chip

A transmon with a control line couples to a readout resonator on a feedline,
and both lose energy. `quchip` uses GHz for ordinary frequencies, ns for
time, and mK for temperature.

```python
import numpy as np
from quchip import (
    RWA, Capacitive, ChargeDrive, Chip, DuffingTransmon, Gaussian, PortNetwork,
    QuantumSequence, Resonator, SpectrumSweep, Sweep, VNA,
)

qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.30, levels=4, T1=30_000.0, label="q")
readout = Resonator(freq=6.8, levels=4, internal_quality_factor=100_000, label="r")
coupling = Capacitive(qubit, readout, g=0.060, label="qr")

feedline = PortNetwork(label="feedline")
coupler = feedline.port("coupler", target=readout, external_quality_factor=6800)
port = feedline.expose("port", at=coupler)
xy = ChargeDrive(qubit, label="xy")

chip = Chip([qubit, readout], couplings=[coupling], port_network=feedline,
            frame="rotating", approximation=RWA())
chip.wire(xy)
```

The same chip serves three families of simulations. Sweep the qubit through
the readout for the static spectrum:

```python
qubit_freqs = np.linspace(6.5, 7.1, 121)
sweep = SpectrumSweep(chip, [Sweep(qubit_freqs, name="q.freq")],
                      evals_count=3, overlap_threshold=0.0)
energies = sweep.run(progress=False).eigenvalues
transitions = energies[:, 1:] - energies[:, :1]
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://docs.quchip.org/_static/readme/readme_spectrum-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://docs.quchip.org/_static/readme/readme_spectrum.png">
  <img src="https://docs.quchip.org/_static/readme/readme_spectrum.png" alt="The two lowest transitions of the chip against the bare qubit frequency, with an avoided crossing where the qubit meets the readout" width="542">
</picture>

Probe the port for the steady-state response to a weak probe, with the qubit
held in |0⟩ and in |1⟩:

```python
probe = np.linspace(6.798, 6.805, 351)
vna = VNA(chip)
s11 = {level: vna.sweep(probe, when={qubit: level}).s(port, port) for level in (0, 1)}
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://docs.quchip.org/_static/readme/readme_response-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://docs.quchip.org/_static/readme/readme_response.png">
  <img src="https://docs.quchip.org/_static/readme/readme_response.png" alt="The reflection at the port against the probe frequency, with one dip for each qubit state" width="542">
</picture>

Drive the qubit with a 10 ns Gaussian pulse for the lossy pulse dynamics:

```python
shape = Gaussian(duration=10.0, sigmas=3.0)
pi_pulse = shape.with_params({"amplitude": chip.rotation_amplitude(qubit, xy, shape)})
sequence = QuantumSequence(chip)
sequence.schedule(xy, envelope=pi_pulse, freq=chip.freq(qubit))
result = sequence.simulate(initial_state={qubit: 0})
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://docs.quchip.org/_static/readme/readme_pulse-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://docs.quchip.org/_static/readme/readme_pulse.png">
  <img src="https://docs.quchip.org/_static/readme/readme_pulse.png" alt="The populations of the lowest three transmon levels during the pulse, with a small transient population of the third level" width="542">
</picture>

On the dynamiqs backend, JAX differentiates the three together, here with
respect to the coupling at fixed pulse amplitude and carrier:

```python
import jax
import jax.numpy as jnp
from quchip import set_default_backend

set_default_backend("dynamiqs")  # the JAX backend, from quchip[dynamiqs]


def predictions(g):
    coupled = chip.with_params({"qr.g": g})
    shift = coupled.dispersive_shift(qubit, readout)
    lifetime = 1 / VNA(coupled).resonances()["q"].linewidth
    pulse = sequence.with_params({"qr.g": g})
    final = pulse.simulate(tlist=[0.0, 10.0], initial_state={qubit: 0})
    return jnp.stack([shift, lifetime, final.population(qubit, 1)[-1]])


slopes = jax.jacrev(predictions)(0.060)
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://docs.quchip.org/_static/readme/readme_derivatives-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://docs.quchip.org/_static/readme/readme_derivatives.png">
  <img src="https://docs.quchip.org/_static/readme/readme_derivatives.png" alt="The dispersive shift, the qubit lifetime, and the population after the fixed pulse against the coupling, each with the tangent line that the derivative from the code above gives" width="1084">
</picture>

[Your first chip](https://docs.quchip.org/get-started/first-chip) inspects a similar model's Hamiltonian and dropped terms, changes a parameter, and fits bare parameters to dressed targets.

## Guides

- [Your first chip](https://docs.quchip.org/get-started/first-chip): build a coupled model, inspect its Hamiltonian, and fit dressed targets.
- [Spectra and parameter sweeps](https://docs.quchip.org/guides/spectra-and-sweeps): follow an avoided crossing, check state labels, and change parameters.
- [Pulses, leakage, and readout](https://docs.quchip.org/guides/pulses-and-readout): compare pulse selectivity, read pulses as gates, and simulate conditional resonator response.
- [Readout and fridge wiring](https://docs.quchip.org/guides/steady-state-and-vna): calculate VNA traces, their resonances, and qubit readout with receiver noise.
- [Model reduction](https://docs.quchip.org/guides/model-reduction): compare a reduced model with the full pulse simulation, remove a readout from its feedline, solve in an exact excitation space, and truncate the excitation number.
- [Gradients and parameter fitting](https://docs.quchip.org/guides/gradients-and-fitting): differentiate spectra and pulse responses, and fit model parameters.
- [Gate sets and circuits](https://docs.quchip.org/guides/gate-sets): calibrate native gates, and compose and run circuits with them, including qutip-qip circuits.
- [Resonance fluorescence and photon correlations](https://docs.quchip.org/guides/resonance-fluorescence): read the output spectrum, `g1` and `g2` of a driven emitter.
- [Import circuits from scqubits](https://docs.quchip.org/guides/scqubits): turn scqubits devices and coupled systems into quchip models and back.
- [Extending quchip](https://docs.quchip.org/extensions): define custom models, controls, dissipation and interoperability mappings.
- [Cookbook](https://docs.quchip.org/cookbook): practical API choices, tips and common pitfalls.

The spectra, pulses, model reduction and gradients guides are also Jupyter notebooks in [`examples/`](https://github.com/quchip/quchip/tree/main/examples).

## Studies

- [Purcell filtering and T1](https://docs.quchip.org/studies/purcell-filter): how much can a Purcell filter suppress qubit decay while keeping the readout bandwidth?
- [Fluxonium spectroscopy](https://docs.quchip.org/studies/fluxonium-spectroscopy): does one model reproduce published fluxonium and readout data, and does a gradient fit recover the circuit energies?
- [Resonator depletion with CLEAR](https://docs.quchip.org/studies/resonator-depletion): how much faster does a CLEAR pulse empty a filtered readout resonator than waiting?
- [What happens during a qubit measurement?](https://docs.quchip.org/studies/continuous-measurement): follow single measurement trajectories, map their density, and condition on an endpoint.

## How quchip works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://docs.quchip.org/_static/readme/quchip_model-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://docs.quchip.org/_static/readme/quchip_model.png">
  <img src="https://docs.quchip.org/_static/readme/quchip_model.png" alt="A chip and a reduced chip feed static spectra, pulse dynamics, and steady-state responses, and derivatives run from the predictions back to the chip's parameters" width="1084">
</picture>

From the parts of a chip, quchip builds the triple (S, L, H) of the SLH formalism: a Hamiltonian H, coupling operators L to its external channels, and a direct scattering matrix S between those channels. H is H₀ for the undriven chip plus a drive term for each control line. Each family of simulations uses only the filled entries under its equation, and the probe of a steady-state response enters through L. A reduction returns a smaller chip in the same parameters θ, and derivatives run from the predictions back to θ. By default, quchip applies the rotating-wave approximation and records each term that it drops.

quchip runs time evolution on QuTiP, the default backend, or on dynamiqs, the JAX backend, and the [backend guide](https://docs.quchip.org/reference/backends-and-solvers.html) compares the two. It also exchanges selected device and composite models with scqubits and runs qutip-qip circuits on a chip's calibrated gates. The [physics guide](https://docs.quchip.org/physics) documents the implemented conventions and approximations.

## Project status and contributing

Report bugs and model requests through [GitHub Issues](https://github.com/quchip/quchip/issues). Use [Discussions](https://github.com/quchip/quchip/discussions) for questions and open-ended proposals. Before making code or physics changes, read the [contributing guide](https://github.com/quchip/quchip/blob/main/CONTRIBUTING.md).

## Paper and citation

The accompanying paper is [quchip: A Differentiable Toolkit for Modeling Quantum Devices](https://arxiv.org/abs/2607.17081) (arXiv:2607.17081).

If you use quchip, cite:

```bibtex
@misc{alyousef2026quchip,
      title={quchip: A Differentiable Toolkit for Modeling Quantum Devices},
      author={Ibraheem AlYousef},
      year={2026},
      eprint={2607.17081},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
      doi={10.48550/arXiv.2607.17081},
      url={https://arxiv.org/abs/2607.17081},
}
```

Software citation metadata is also in [CITATION.cff](https://github.com/quchip/quchip/blob/main/CITATION.cff).

## License

`quchip` is distributed under the Apache License 2.0. See [LICENSE](https://github.com/quchip/quchip/blob/main/LICENSE).
