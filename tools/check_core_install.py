"""Check an install of quchip with no extra: the statics run, and a solve and a plot name their extra.

CI runs this script in a new environment made with `pip install .`, outside the source tree:

    python tools/check_core_install.py docs/get-started/first-chip.md

It runs the code of the first guide and compares its printed numbers with the outputs of the guide,
fits a cross-Kerr target whose coupling needs its seed, and eliminates a mediating resonator.
"""

from __future__ import annotations

import contextlib
import io
import math
import re
import sys
from importlib.util import find_spec
from pathlib import Path

LIBRARIES = ("qutip", "matplotlib", "dynamiqs", "loky", "equinox", "pyvis", "scqubits")
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?")


def same_output(printed: str, expected: str) -> bool:
    """Compare two outputs as text, with each number to a relative 1e-6 or an absolute 1e-9."""
    if NUMBER.sub("#", printed.strip()) != NUMBER.sub("#", expected.strip()):
        return False
    pairs = zip(NUMBER.findall(printed), NUMBER.findall(expected))
    return all(math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9) for a, b in pairs)


def run_guide(path: Path) -> dict[str, object]:
    """Run each Python block of a guide and check the output block that follows it."""
    namespace: dict[str, object] = {}
    blocks = re.findall(r"```(python|text)\n(.*?)```", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    for index, (kind, code) in enumerate(blocks):
        if kind != "python":
            continue
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            exec(code, namespace)
        following = blocks[index + 1] if index + 1 < len(blocks) else None
        if following is not None and following[0] == "text":
            assert same_output(printed.getvalue(), following[1]), (code, printed.getvalue(), following[1])
    return namespace


def main(guide: str) -> None:
    """Run the checks, and raise AssertionError at the first one that fails."""
    present = [name for name in LIBRARIES if find_spec(name) is not None]
    assert not present, f"an install with no extra holds {present}"
    import quchip

    assert "site-packages" in Path(quchip.__file__).parts, quchip.__file__
    exec("from quchip import *", {})

    # The statics of the first guide, with its fit of a cross-Kerr target.
    namespace = run_guide(Path(guide))
    fit = namespace["fit"]
    assert fit.converged
    seeds = {report.name: report.seed_source for report in fit.parameter_reports}
    assert seeds["qr.g"] == "isolated-pair root solve", seeds

    # The elimination of a resonator that mediates the coupling of two transmons.
    from quchip import Capacitive, ChargeDrive, Chip, DuffingTransmon, Gaussian, QuantumSequence, Resonator, eliminate

    q1 = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3, label="q1")
    q2 = DuffingTransmon(freq=5.3, anharmonicity=-0.25, levels=3, label="q2")
    bus = Resonator(freq=7.0, levels=3, label="bus")
    chip = Chip([q1, q2, bus], [Capacitive(q1, bus, g=0.05), Capacitive(q2, bus, g=0.04)])
    reduced = eliminate(chip, bus).chip
    assert {device.label for device in reduced.devices} == {"q1", "q2"}
    # The bus pulls each transmon by about 1.3 MHz, and the reduced chip keeps it to about 1.4 kHz.
    for label in ("q1", "q2"):
        assert abs(reduced.freq(label) - chip.freq(label)) < 1e-5, (label, reduced.freq(label), chip.freq(label))

    # An explicit export, a solve and a plot name the extra that they need.
    ket, hamiltonian = chip.bare_state(), chip.hamiltonian()
    chip.wire(ChargeDrive(q1, label="xy"))
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=Gaussian(duration=10.0, sigmas=3.0, amplitude=0.02), freq=5.0)
    for call, extra in ((lambda: ket.to_backend("qutip"), "dynamics"),
                        (lambda: hamiltonian.to_backend("dynamiqs"), "dynamiqs"),
                        (sequence.simulate, "dynamics"), (lambda: quchip.simulate, "dynamics"),
                        (chip.plot_graph, "viz")):
        try:
            call()
        except ImportError as error:
            assert f'pip install "quchip[{extra}]"' in str(error), str(error)
        else:
            raise AssertionError(f"{call} ran without the {extra} extra")
    print(f"quchip {quchip.__version__}: the statics ran, and a solve and a plot named their extra")


if __name__ == "__main__":
    main(*sys.argv[1:])
