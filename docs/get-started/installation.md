# Installation

quchip requires Python 3.11 or newer. Install it in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install quchip
```

On Windows, activate with `.venv\Scripts\activate` instead.

This installs the core: the chip definition, its resolved Hamiltonian, the
dressed statics, the reductions and `fit_a_dress()`. The core needs NumPy,
SciPy, JAX, psutil and tqdm, and it imports no simulation library.

## Extras

Pulse simulations, steady states and the VNA need a solver. Install it with
the `dynamics` extra:

```bash
python -m pip install "quchip[dynamics]"
```

| Extra | Installs | Gives |
| --- | --- | --- |
| `dynamics` | QuTiP, loky, equinox | pulse simulations, propagators and channels, steady states, the VNA, measurements, and the pulse-calibrated gate set, on the default QuTiP backend |
| `dynamiqs` | `dynamics` and dynamiqs | the JAX backend: gradients through a solve and compiled batches |
| `viz` | Matplotlib, pyvis | the plots of results and sequences, and the chip and port-network graphs |
| `scqubits` | scqubits | `to_scqubits()` and `from_scqubits()` |
| `qutip-qip` | `dynamics` and qutip-qip 0.5 or later, on Python 3.12 or later | `to_qutip_qip()`, `from_qutip_qip()` and qutip-qip circuits in the gate set |
| `all` | every extra above except `qutip-qip` | everything that the extras give |

Combine extras with commas, for example `"quchip[dynamiqs,viz]"`. The quotes
keep a shell such as zsh from reading the brackets as a pattern. qutip-qip 0.5
is not on PyPI yet, so install it from GitHub first, as the
{doc}`gate-set guide <../guides/gate-sets>` shows.

A call that needs a missing extra raises `ImportError` with its install line,
for example `pip install "quchip[dynamics]"`. See
{doc}`backend and solver options <../reference/backends-and-solvers>` for numerical settings.

## Install from source

To run the pulse examples from the current development version, install the dynamics extra from source.

```bash
git clone https://github.com/quchip/quchip.git
cd quchip
python -m pip install ".[dynamics]"
```

## Check the installation

```bash
python -c "import quchip; print(quchip.__version__)"
```

quchip is a 0.x project, so pin the version for reproducible
calculations, for example `quchip==0.5.1`.

Next, {doc}`define your first chip <first-chip>`.
