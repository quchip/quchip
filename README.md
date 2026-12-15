<p align="center">
  <a href="https://quchip.org">
    <img src="https://docs.quchip.org/_static/readme/quchip-wordmark.png" alt="quchip" width="432">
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
chip once and use it for static spectra, steady-state responses, and lossy
pulse dynamics. quchip can reduce a large chip by capping its excitation
number or eliminating devices, and on the JAX backend one derivative can run
through all three simulations. The built-in models cover circuit QED, and
custom Hamiltonians and loss channels describe other systems.

> [!WARNING]
> quchip is an alpha-stage 0.x project. Minor releases can change public APIs, so pin an exact version when reproducibility matters.

## Install

`quchip` requires Python 3.11 or newer. For the example below, install
the dynamics extra, which includes QuTiP.

```bash
python3 -m pip install "quchip[dynamics]"
```

Use `"quchip[dynamiqs]"` for derivatives through a solve. The core
installation covers chip definitions, spectra, reductions and fits.

These extras apply from 0.6. To run this example from a checkout, use
`python3 -m pip install ".[dynamiqs]"` in the repository root.
See the [installation options](https://docs.quchip.org/get-started/installation.html)
and [upgrade guide for 0.5.x](https://docs.quchip.org/get-started/upgrade.html).

## Define and simulate a chip

A transmon with a control line couples to a readout resonator on a feedline,
and both lose energy. `quchip` uses GHz for ordinary frequencies and ns for
time.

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

Sweep the qubit through the readout:

```python
qubit_freqs = np.linspace(6.5, 7.1, 121)
sweep = SpectrumSweep(chip, [Sweep(qubit_freqs, name="q.freq")],
                      evals_count=3, overlap_threshold=0.0)
energies = sweep.run(progress=False).eigenvalues
transitions = energies[:, 1:] - energies[:, :1]
```

<img src="https://docs.quchip.org/_static/readme/readme_spectrum.png" alt="The two lowest transitions of the chip against the bare qubit frequency, with an avoided crossing where the qubit meets the readout" width="542">

Compute the weak-probe reflection for the dressed states labeled |0⟩ and
|1⟩ of the qubit. Each calculation holds its reference state fixed during
the probe. The excited state can decay in a time-domain measurement.

```python
probe = np.linspace(6.798, 6.805, 351)
vna = VNA(chip)
s11 = {level: vna.sweep(probe, when={qubit: level}).s(port, port) for level in (0, 1)}
```

<img src="https://docs.quchip.org/_static/readme/readme_response.png" alt="The reflection at the port against the probe frequency, with one dip for each qubit state" width="542">

Estimate the amplitude for a π rotation and simulate a 10 ns Gaussian
pulse. About 96.7% of the population ends in the first excited level.

```python
shape = Gaussian(duration=10.0, sigmas=3.0)
pi_pulse = shape.with_params({"amplitude": chip.rotation_amplitude(qubit, xy, shape)})
sequence = QuantumSequence(chip)
sequence.schedule(xy, envelope=pi_pulse, freq=chip.freq(qubit))
result = sequence.simulate(initial_state={qubit: 0})
```

<img src="https://docs.quchip.org/_static/readme/readme_pulse.png" alt="The populations of the lowest three transmon levels during the pulse, with a small transient population of the third level" width="542">

Differentiate the full dispersive pull, the inverse linewidth of the
qubit-like pole and the final excited-state population with respect to
the coupling. The pulse amplitude and carrier stay fixed.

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

<img src="https://docs.quchip.org/_static/readme/readme_derivatives.png" alt="The dispersive shift, the inverse pole linewidth, and the population after the fixed pulse against the coupling, each with the tangent line that the derivative from the code above gives" width="1084">

## How quchip works

<img src="https://docs.quchip.org/_static/readme/quchip_model.png" alt="A chip and a reduced chip feed static spectra, pulse dynamics, and steady-state responses, and derivatives run from the predictions back to the chip's parameters" width="1084">

From the parts of a chip, quchip builds its SLH model: a Hamiltonian H, with
a drive term for each control line, coupling operators L to the ports and loss
channels, and a direct scattering matrix S between those channels. Each family
of simulations uses the filled entries under its equation, and derivatives run
from the predictions back to the chip's parameters. By default, quchip applies
the rotating-wave approximation and records each term that it drops.

quchip runs time evolution on QuTiP, the default backend, or on dynamiqs, the
JAX backend. The [backend guide](https://docs.quchip.org/reference/backends-and-solvers.html)
compares the two, and the [physics guide](https://docs.quchip.org/physics)
gives the conventions and approximations.

## Documentation

Start with [Your first chip](https://docs.quchip.org/get-started/first-chip),
then follow the [guides](https://docs.quchip.org/guides/) and the
[studies](https://docs.quchip.org/studies/). The
[cookbook](https://docs.quchip.org/cookbook) collects API choices, tips and
common pitfalls.

## Project status and contributing

Report bugs and model requests through [GitHub Issues](https://github.com/quchip/quchip/issues). Use [Discussions](https://github.com/quchip/quchip/discussions) for questions and open-ended proposals. Before making code or physics changes, read the [contributing guide](https://github.com/quchip/quchip/blob/main/CONTRIBUTING.md).

## Paper and citation

If you use quchip, cite the paper
[quchip: A Differentiable Toolkit for Modeling Quantum Devices](https://arxiv.org/abs/2607.17081)
(arXiv:2607.17081). [CITATION.cff](https://github.com/quchip/quchip/blob/main/CITATION.cff) holds the
citation metadata.

## License

`quchip` is distributed under the Apache License 2.0. See [LICENSE](https://github.com/quchip/quchip/blob/main/LICENSE).
