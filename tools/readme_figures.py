"""Draw the figures of the README example from the README's own code.

The script runs the Python blocks of ``README.md`` in order and plots their
variables: the avoided crossing, the reflection at the port, the populations
during the pulse, and three predictions against the coupling with the
tangents that the derivative gives. The derivative needs ``quchip[dynamiqs]``.

    python3 tools/readme_figures.py
    python3 tools/theme_figures.py readme_spectrum readme_response readme_pulse readme_derivatives

The first command writes the light ``.svg`` and ``.png`` files in
``docs/images``. The second derives the dark variants and copies the README
pairs to ``docs/_static/readme/``. To simulate on one machine and draw on
another, for example where LaTeX is installed, save the plotted values with
``--save-data values.npz`` and draw from them with ``--data values.npz``.

GitHub picks the image of a ``<picture>`` by the system's color scheme, not
by its own theme, so each figure carries a rounded white card that reads on
light and dark pages.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
INK, ACCENT, BLUE, MUTED, FADED, WHITE = "#16181C", "#C92F33", "#246FA8", "#50565A", "#9AA0A8", "#FFFFFF"
COUPLINGS = np.linspace(0.050, 0.070, 9)
# The white card around each figure, in inches: its margin and the radius of its corners.
CARD_MARGIN, CARD_RADIUS = 0.21, 0.12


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


def plotted_values(example: dict[str, Any]) -> dict[str, np.ndarray]:
    """Return every array that the figures plot, from the variables of the README example."""
    qubit, result = example["qubit"], example["result"]
    times = np.asarray(result.times)
    # The dressed index of |q=0, r=1> marks the resonator-like branch at each bare qubit frequency.
    resonator_like = np.asarray(example["sweep"].run(progress=False).dressed_index(q=0, r=1)).astype(int) - 1
    predictions = example["predictions"]
    return {
        "qubit_freqs": np.asarray(example["qubit_freqs"]),
        "transitions": np.asarray(example["transitions"]),
        "resonator_like": resonator_like,
        "readout_freq": np.asarray(float(example["readout"].freq)),
        "probe": np.asarray(example["probe"]),
        "reflection": np.asarray([np.abs(np.asarray(example["s11"][level])) for level in (0, 1)]),
        "times": times,
        "populations": np.asarray([np.asarray(result.population(qubit, level)).real for level in range(3)]),
        "envelope": np.asarray(example["pi_pulse"].sample(times, real=True)),
        "predictions": np.asarray([np.asarray(predictions(g), dtype=float) for g in COUPLINGS]),
        "slopes": np.asarray(example["slopes"], dtype=float),
    }


def panels(count: int = 1):
    """A row of panels, each as wide as one panel of the overview figure's row, inside the card margin."""
    width = 6.0 if count == 1 else 4.0 * count
    figure, axes = plt.subplots(1, count, figsize=(width + 2 * CARD_MARGIN, 3.75 + 2 * CARD_MARGIN),
                                layout="constrained")
    figure.get_layout_engine().set(w_pad=0.12 + CARD_MARGIN, h_pad=0.12 + CARD_MARGIN, wspace=0.06)
    return figure, axes


def heading(axis, title, subtitle):
    axis.set_title(title, loc="left", fontsize=17, pad=30)
    axis.annotate(subtitle, (0, 1), xytext=(0, 9), xycoords="axes fraction", textcoords="offset points",
                  fontsize=11.5, color=MUTED, va="bottom")


def save(figure, stem: str) -> None:
    width, height = figure.get_size_inches()
    figure.patches.append(FancyBboxPatch((0, 0), width, height, boxstyle=f"round,pad=0,rounding_size={CARD_RADIUS}",
                                         transform=figure.dpi_scale_trans, facecolor=WHITE, edgecolor="none",
                                         zorder=-10))
    figure.savefig(IMAGES / f"{stem}.svg")
    figure.savefig(IMAGES / f"{stem}.png")
    plt.close(figure)


def spectrum(values: dict[str, np.ndarray]) -> None:
    """The two lowest transitions while the qubit crosses the readout, colored by the state each resembles."""
    qubit_freqs, transitions = values["qubit_freqs"], values["transitions"]
    splitting = np.min(transitions[:, 1] - transitions[:, 0])
    figure, axis = panels()
    axis.plot(qubit_freqs, qubit_freqs, color=FADED, ls="--", lw=1.1)
    axis.axhline(float(values["readout_freq"]), color=FADED, ls="--", lw=1.1)
    for index in (0, 1):
        resonator_like = values["resonator_like"] == index
        for mask, color, label in ((~resonator_like, INK, "qubit-like"), (resonator_like, ACCENT, "resonator-like")):
            # Each segment takes one more sample at its ends, so the two colors meet without a gap.
            grown = mask.copy()
            grown[1:] |= mask[:-1]
            grown[:-1] |= mask[1:]
            axis.plot(qubit_freqs, np.where(grown, transitions[:, index], np.nan), color=color, lw=2.4,
                      label=label if index == 0 else None)
    axis.legend(loc="lower right", handlelength=1.6)
    axis.set(xlabel="Bare qubit frequency (GHz)", ylabel="Transition frequency (GHz)",
             xlim=(qubit_freqs[0], qubit_freqs[-1]), xticks=[6.6, 6.8, 7.0], yticks=[6.6, 6.8, 7.0])
    heading(axis, "Static spectrum",
            fr"The qubit through the readout resonator $\cdot$ $2g = {1e3 * splitting:.0f}$ MHz")
    save(figure, "readme_spectrum")


def response(values: dict[str, np.ndarray]) -> None:
    """The reflection at the port for the qubit held in its lowest two states."""
    figure, axis = panels()
    for level, color in ((0, INK), (1, BLUE)):
        axis.plot(values["probe"], values["reflection"][level], color=color, lw=2.4, label=fr"$|{level}\rangle$")
    axis.set(xlabel="Probe frequency (GHz)", ylabel=r"$|S_{11}|$", xticks=[6.799, 6.801, 6.803, 6.805],
             yticks=[0.85, 0.90, 0.95, 1.00], ylim=(0.845, 1.005))
    axis.legend(loc="lower right", handlelength=1.6)
    heading(axis, "Steady-state response", "Weak-probe reflection with the qubit held in each state")
    save(figure, "readme_response")


def pulse(values: dict[str, np.ndarray]) -> None:
    """The populations of the transmon during the pulse, with its envelope."""
    times, envelope = values["times"], values["envelope"]
    figure, axis = panels()
    for level, color in enumerate((INK, BLUE, ACCENT)):
        axis.plot(times, values["populations"][level], color=color, lw=2.4, label=fr"$|{level}\rangle$")
    axis.plot(times, envelope / np.max(envelope), color=FADED, ls="--", lw=1.4, label="pulse")
    axis.set(xlabel="Time (ns)", ylabel="Population", xlim=(0.0, times[-1]), ylim=(-0.02, 1.02),
             xticks=[0, 5, 10], yticks=[0.0, 0.5, 1.0])
    axis.legend(loc="center left", handlelength=1.6)
    heading(axis, "Pulse dynamics", fr"A {times[-1]:.0f} ns Gaussian pulse, first-guess $\pi$ amplitude")
    save(figure, "readme_pulse")


def derivatives(values: dict[str, np.ndarray]) -> None:
    """Three predictions against the coupling, with the tangents of the derivative."""
    predictions, slopes = values["predictions"], values["slopes"]
    centre = COUPLINGS.size // 2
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
        tangent = predictions[centre, index] + slopes[index] * (COUPLINGS - COUPLINGS[centre])
        axis.plot(1e3 * COUPLINGS, scales[index] * tangent, color=ACCENT, lw=2.4, label="JAX derivative")
        axis.plot(1e3 * COUPLINGS, scales[index] * predictions[:, index], "o", color=INK, ms=6.5, label="simulations")
        axis.set(xlabel=r"Coupling $g$ (MHz)", ylabel=label, xticks=[50, 60, 70])
        heading(axis, title, subtitle)
    axes[0].legend(loc="lower left", handlelength=1.6)
    save(figure, "readme_derivatives")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save-data", type=Path, metavar="NPZ", help="simulate and save the plotted values only")
    parser.add_argument("--data", type=Path, metavar="NPZ", help="draw from saved values without simulating")
    args = parser.parse_args()
    if args.data is not None:
        with np.load(args.data) as saved:
            values = {name: saved[name] for name in saved.files}
    else:
        values = plotted_values(readme_example())
    if args.save_data is not None:
        np.savez(args.save_data, **values)
        return
    plt.style.use(ROOT / "docs" / "_static" / "quchip.mplstyle")
    plt.rcParams["text.usetex"] = bool(shutil.which("latex"))
    plt.rcParams.update({"font.size": 12.5, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
                         "legend.fontsize": 11.5})
    for draw in (spectrum, response, pulse, derivatives):
        draw(values)


if __name__ == "__main__":
    main()
