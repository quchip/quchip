# Installation

Use Python 3.11 or newer. Start in a fresh virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, activate with `.venv\Scripts\activate`.

## Choose a version

For the latest published version on PyPI, run

```bash
python3 -m pip install quchip
python3 -c "import quchip; print(quchip.__version__)"
```

These pages describe 0.6. If the command prints 0.5.x, the installation
and some calls differ. See the {doc}`upgrade guide <upgrade>`. To reproduce
an earlier calculation, pin its exact version, for example
`python3 -m pip install "quchip==0.5.1"`, and keep the versions of its
dependencies. For 0.5.x and 0.6.0, add `"qutip<5.4"` to that command, since
some of their solves with loss fail on QuTiP 5.4.

## Install from source

To get the current `main` branch, clone the repository. To try a pull
request, switch to its branch before installing.

```bash
git clone https://github.com/quchip/quchip.git
cd quchip
```

From the 0.6 checkout containing `pyproject.toml`, install both solvers
and the plotting tools with

```bash
python3 -m pip install ".[dynamiqs,viz]"
```

Use `python3 -m pip install .` for the core alone. Record the commit with
`git rev-parse HEAD`. If you run notebooks, select the kernel from this
same environment.

## Choose extras for 0.6

The core covers chip definitions, Hamiltonians, dressed spectra, reductions
and `fit_a_dress()`. It uses NumPy, SciPy, JAX, psutil and tqdm. The
{doc}`first chip <first-chip>` example runs with just the core.

| Extra | What it adds |
|---|---|
| `dynamics` | QuTiP, loky and equinox for pulses, propagators, channels, steady states, VNA sweeps, measurements and pulse gates |
| `dynamiqs` | Everything in `dynamics` plus dynamiqs for JAX derivatives through solves and compiled batches |
| `viz` | Matplotlib and pyvis for plots and interactive chip and port-network graphs |
| `scqubits` | scqubits for circuit import and export |
| `qutip-qip` | `dynamics` and the circuit adapter on Python 3.12 or newer |
| `all` | All of the above except `qutip-qip` |

The `dynamics` extra requires QuTiP 5.3, which has wheels for Python 3.11
to 3.14.

For a 0.6 release on PyPI, combine extras with commas. Keep the quotes so
that shells such as zsh pass the brackets to pip.

```bash
python3 -m pip install "quchip[dynamics,viz]"
```

For a source checkout, use `".[dynamics,viz]"` in the same command.
For qutip-qip, install the compatible revision first as shown in the
{doc}`gate-set guide <../guides/gate-sets>`. Python 3.11 skips that
dependency even when you request the extra.

An import or a call that needs a missing extra raises `ImportError` with
an install command. See {doc}`backends and solvers <../reference/backends-and-solvers>`
for numerical settings.
