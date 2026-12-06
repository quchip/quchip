"""Draw the figures of the README example from the README's own code.

The script runs the Python blocks of ``README.md`` in order and plots their
variables: the avoided crossing, the reflection at the port, the populations
during the pulse, and three predictions against the coupling with the
tangents that the derivative gives. The derivative needs ``quchip[dynamiqs]``.

    python3 tools/readme_figures.py
    python3 tools/theme_figures.py readme_spectrum readme_response readme_pulse readme_derivatives

The first command writes the light ``.svg`` and ``.png`` files in
``docs/images``. The second derives the dark variants and copies the README
pairs to ``docs/_static/readme/``.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
INK, ACCENT, BLUE, MUTED, FADED = "#16181C", "#C92F33", "#246FA8", "#50565A", "#9AA0A8"


def readme_example(*, derivatives: bool = True) -> dict[str, Any]:
    """Run the Python blocks of the README in order and return their variables."""
    readme = ROOT / "README.md"
    blocks = re.findall(r"```python\n(.*?)\n```", readme.read_text(encoding="utf-8"), re.DOTALL)
    uses_jax = ["import jax" in code for code in blocks]
    if uses_jax.count(True) != 1 or not uses_jax[-1]:
        raise ValueError("the README must take its derivatives in its last Python block only")
    example: dict[str, Any] = {"__name__": "__readme__"}
    # The blocks before the last run on the default backend, and the last needs quchip[dynamiqs].
    for code in blocks if derivatives else blocks[:-1]:
        exec(compile(code, str(readme), "exec"), example)
    return example


def panels(count: int = 1):
    """A row of panels, each as wide as one panel of the overview figure's row."""
    figure, axes = plt.subplots(1, count, figsize=(6.0 if count == 1 else 4.0 * count, 3.75), layout="constrained")
    figure.get_layout_engine().set(w_pad=0.12, h_pad=0.12, wspace=0.06)
    return figure, axes


def heading(axis, title, subtitle):
    axis.set_title(title, loc="left", fontsize=17, pad=30)
    axis.annotate(subtitle, (0, 1), xytext=(0, 9), xycoords="axes fraction", textcoords="offset points",
                  fontsize=11.5, color=MUTED, va="bottom")


def save(figure, stem: str) -> None:
    figure.savefig(IMAGES / f"{stem}.svg")
    figure.savefig(IMAGES / f"{stem}.png")
    plt.close(figure)


def spectrum(example: dict[str, Any]) -> None:
    """The two lowest transitions while the qubit crosses the readout."""
    qubit_freqs, transitions = np.asarray(example["qubit_freqs"]), np.asarray(example["transitions"])
    splitting = np.min(transitions[:, 1] - transitions[:, 0])
    figure, axis = panels()
    axis.plot(qubit_freqs, qubit_freqs, color=FADED, ls="--", lw=1.1)
    axis.axhline(float(example["readout"].freq), color=FADED, ls="--", lw=1.1)
    axis.plot(qubit_freqs, transitions, color=INK, lw=2.4)
    axis.set(xlabel="Bare qubit frequency (GHz)", ylabel="Transition (GHz)", xlim=(qubit_freqs[0], qubit_freqs[-1]),
             xticks=[6.6, 6.8, 7.0], yticks=[6.6, 6.8, 7.0])
    heading(axis, "Static spectrum", fr"The qubit through the readout $\cdot$ $2g = {1e3 * splitting:.0f}$ MHz")
    save(figure, "readme_spectrum")


def response(example: dict[str, Any]) -> None:
    """The reflection at the port for the qubit in its lowest two states."""
    figure, axis = panels()
    for level, color in ((0, INK), (1, BLUE)):
        axis.plot(example["probe"], np.abs(np.asarray(example["s11"][level])), color=color, lw=2.4,
                  label=fr"$|{level}\rangle$")
    axis.set(xlabel="Probe frequency (GHz)", ylabel=r"$|S_{11}|$", xticks=[6.799, 6.801, 6.803, 6.805],
             yticks=[0.85, 0.90, 0.95, 1.00], ylim=(0.845, 1.005))
    axis.legend(loc="lower right", handlelength=1.6)
    heading(axis, "Steady-state response", "Weak-probe reflection at the port, by qubit state")
    save(figure, "readme_response")


def pulse(example: dict[str, Any]) -> None:
    """The populations of the transmon during the pulse, with its envelope."""
    result, qubit = example["result"], example["qubit"]
    times = np.asarray(result.times)
    envelope = np.asarray(example["pi_pulse"].sample(times, real=True))
    figure, axis = panels()
    for level, color in enumerate((INK, BLUE, ACCENT)):
        axis.plot(times, np.asarray(result.population(qubit, level)).real, color=color, lw=2.4,
                  label=fr"$|{level}\rangle$")
    axis.plot(times, envelope / np.max(envelope), color=FADED, ls="--", lw=1.4, label="pulse")
    axis.set(xlabel="Time (ns)", ylabel="Population", xlim=(0.0, times[-1]), ylim=(-0.02, 1.02),
             xticks=[0, 5, 10], yticks=[0.0, 0.5, 1.0])
    axis.legend(loc="center left", handlelength=1.6)
    heading(axis, "Pulse dynamics", fr"A {times[-1]:.0f} ns Gaussian pulse, first-guess $\pi$ amplitude")
    save(figure, "readme_pulse")


def derivatives(example: dict[str, Any]) -> None:
    """Three predictions against the coupling, with the tangents of the derivative."""
    predictions, slopes = example["predictions"], np.asarray(example["slopes"], dtype=float)
    couplings = np.linspace(0.050, 0.070, 9)
    values = np.asarray([np.asarray(predictions(g), dtype=float) for g in couplings])
    centre = couplings.size // 2
    # GHz, ns and 1 against GHz become MHz, us and 1 against MHz.
    scales = np.array([1e3, 1e-3, 1.0])
    exponent = int(np.floor(np.log10(abs(1e-3 * slopes[2]))))
    titles = (
        ("Dispersive shift", "Dispersive shift (MHz)", f"Slope ${1e3 * slopes[0]:+.1f}$ kHz per MHz"),
        ("Qubit lifetime", r"$T_1$ ($\mu$s)", f"Slope ${1e-3 * slopes[1]:+.0f}$ ns per MHz"),
        ("Population after the pulse", r"Population of $|1\rangle$",
         fr"Slope ${1e-3 * slopes[2] / 10.0**exponent:+.1f}\times 10^{{{exponent}}}$ per MHz $\cdot$ fixed pulse"),
    )
    figure, axes = panels(3)
    for index, (axis, (title, label, subtitle)) in enumerate(zip(axes, titles)):
        tangent = values[centre, index] + slopes[index] * (couplings - couplings[centre])
        axis.plot(1e3 * couplings, scales[index] * tangent, color=ACCENT, lw=2.4, label="JAX derivative")
        axis.plot(1e3 * couplings, scales[index] * values[:, index], "o", color=INK, ms=6.5, label="simulations")
        axis.set(xlabel=r"Coupling $g$ (MHz)", ylabel=label, xticks=[50, 60, 70])
        heading(axis, title, subtitle)
    axes[0].legend(loc="lower left", handlelength=1.6)
    save(figure, "readme_derivatives")


def main() -> None:
    example = readme_example()
    plt.style.use(ROOT / "docs" / "_static" / "quchip.mplstyle")
    plt.rcParams["text.usetex"] = bool(shutil.which("latex"))
    plt.rcParams.update({"font.size": 12.5, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
                         "legend.fontsize": 11.5})
    for draw in (spectrum, response, pulse, derivatives):
        draw(example)


if __name__ == "__main__":
    main()
