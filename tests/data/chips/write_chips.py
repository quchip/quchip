"""Write the saved chips and components that the type-key tests load.

Run it with a quchip install and an output folder, for example::

    python tests/data/chips/write_chips.py tests/data/chips/v0.5.0

The folder ``v0.4.0`` was written by quchip 0.4.0 and the folder ``v0.5.0`` by
quchip 0.5.0. Both installs read this one file, so it uses only the names that
both releases hold.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from quchip import (
    Capacitive,
    ChargeBasisTransmon,
    ChargeDrive,
    Chip,
    ControlEquipment,
    CouplingDrive,
    CrossKerr,
    Crosstalk,
    Delay,
    DeviceDrive,
    DuffingTransmon,
    FluxDrive,
    FluxTunableTransmon,
    Fluxonium,
    Gain,
    Gaussian,
    GaussianDRAG,
    GaussianEdge,
    KerrCavity,
    LinearRamp,
    ParametricDrive,
    PhaseDrive,
    PortNetwork,
    Qubit,
    Resonator,
    Square,
    SquareWithGaussianEdges,
    TunableCapacitive,
    eliminate,
)
from quchip.approximations import RWA
from quchip.chip.coupling_base import BaseCoupling
from quchip.control.drive import BaseDrive
from quchip.control.drives_two_photon import TwoPhotonDrive
from quchip.control.envelopes import Envelope
from quchip.control.equipment import CrosstalkMatrix
from quchip.control.signal import SignalTransform
from quchip.declarative.dynamics import CosineCoefficient, TimeCoefficient
from quchip.devices.base import BaseDevice
from quchip.interop.eigenbasis import EigenbasisDevice

try:
    from quchip.control.envelopes import CosineEnvelope
except ImportError:  # quchip 0.4 keeps it in its extensions module
    from quchip.extensions.envelopes import CosineEnvelope  # type: ignore[no-redef]


ROOTS = (BaseDevice, BaseCoupling, BaseDrive, Envelope, SignalTransform, TimeCoefficient)


def control_chip() -> Chip:
    """Return a chip with every shipped drive, signal transform and saved coupling."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0", T1=20_000.0, T2=15_000.0)
    q1 = FluxTunableTransmon(freq=5.4, anharmonicity=-0.22, flux_bias=0.1, asymmetry=0.3, levels=3, label="q1")
    r = Resonator(freq=7.0, levels=4, label="r", internal_quality_factor=1e5)
    k = KerrCavity(freq=6.2, kerr=0.001, levels=4, label="k", thermal_occupation=0.01)
    qb = Qubit(freq=4.8, label="qb")
    readout = Capacitive(q0, r, g=0.05, label="q0_r")
    tunable = TunableCapacitive(q0, q1, g_0=0.01, label="tc")
    cross_kerr = CrossKerr(q1, k, chi=-0.002, label="ck")
    equipment = ControlEquipment(
        lines=[
            ChargeDrive(q0, label="xy0"),
            PhaseDrive(q0, label="ph0"),
            FluxDrive(q1, label="z1"),
            DeviceDrive(qb, label="dd"),
            TwoPhotonDrive(k, label="pump2"),
            ParametricDrive(tunable, label="pump"),
            CouplingDrive(readout, label="cd"),
        ],
        signal_chain=[
            Crosstalk(source="xy0", victim="z1", beta=0.1, theta=0.2, delay=1.5),
            Delay(line="ph0", delta_t=2.0),
            Gain(line="dd", factor=0.5 + 0.25j),
            CrosstalkMatrix(
                labels=("xy0", "pump2"),
                beta=np.array([[1.0, 0.05], [0.02, 1.0]]),
                theta=np.array([[0.0, 0.1], [0.3, 0.0]]),
                delay=np.array([[0.0, 1.0], [2.0, 0.0]]),
            ),
        ],
    )
    return Chip(
        devices=[q0, q1, r, k, qb],
        couplings=[readout, tunable, cross_kerr],
        control_equipment=equipment,
        label="controls",
    )


def circuit_chip() -> Chip:
    """Return a chip with the devices that are built from circuit energies or spectra."""
    transmon = ChargeBasisTransmon(E_C=0.25, E_J=12.5, n_g=0.1, levels=3, label="cbt", num_basis=21)
    fluxonium = Fluxonium(E_C=1.0, E_J=4.0, E_L=0.9, phi_ext=0.5, levels=3, label="fx", num_basis=60)
    charge = np.array([[0.0, 0.6, 0.0], [0.6, 0.0, 0.8], [0.0, 0.8, 0.0]])
    spectrum = EigenbasisDevice([0.0, 4.5, 8.7], charge_operator=charge, label="eig", source_type="example")
    return Chip(
        devices=[transmon, fluxonium, spectrum],
        couplings=[Capacitive(transmon, fluxonium, g=0.01), Capacitive(fluxonium, spectrum, g=0.02)],
        label="circuits",
        approximation=RWA(),
    )


def feedline_chip() -> Chip:
    """Return a chip whose two resonators share a feedline port network."""
    r1 = Resonator(freq=7.0, levels=2, label="r1")
    r2 = Resonator(freq=7.2, levels=2, label="r2")
    line = PortNetwork(label="feedline")
    rate = 2 * np.pi * 1e-3 / 2
    right = [line.port(f"{mode.label}_right", target=mode, rate=rate) for mode in (r1, r2)]
    left = [line.port(f"{mode.label}_left", target=mode, rate=rate) for mode in (r1, r2)]
    line.cascade(*right)
    line.cascade(*reversed(left))
    line.expose("in", input=right[0], output=left[0])
    line.expose("out", input=left[-1], output=right[-1])
    return Chip([r1, r2], port_network=line, label="feedline", frame="lab")


def eliminated_chip() -> Chip:
    """Return a chip whose bus was eliminated, which leaves a mediated exchange coupling."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.25, levels=3, label="q1")
    bus = Resonator(freq=7.0, levels=3, label="bus")
    chip = Chip([q0, q1, bus], couplings=[Capacitive(q0, bus, g=0.05), Capacitive(q1, bus, g=0.05)], label="reduced")
    return eliminate(chip, "bus").chip


def chips() -> dict[str, Chip]:
    """Return the saved chips by file name."""
    return {
        "controls": control_chip(),
        "circuits": circuit_chip(),
        "feedline": feedline_chip(),
        "eliminated": eliminated_chip(),
    }


def components() -> list[Any]:
    """Return one instance of each shipped class that is saved outside a chip."""
    return [
        CosineEnvelope(duration=20.0, amplitude=0.5),
        Gaussian(duration=20.0, sigmas=4, amplitude=0.3),
        GaussianDRAG(duration=20.0, sigmas=4, amplitude=0.3, beta=0.1),
        GaussianEdge(duration=40.0, edge_duration=10.0, sigmas=3, amplitude=0.2),
        LinearRamp(duration=30.0, ramp_duration=5.0, amplitude=0.4),
        Square(duration=10.0, amplitude=0.1),
        SquareWithGaussianEdges(duration=50.0, amplitude=0.2, edge_frac=0.2, sigmas=3),
        CosineCoefficient(amplitude=0.01, frequency=0.2, phase=0.3),
    ]


def type_keys() -> dict[str, dict[str, str]]:
    """Return each registry's keys with the module and name of the class that each key loads."""
    return {
        root.__name__: {key: f"{cls.__module__}.{cls.__qualname__}" for key, cls in sorted(root._registry.items())}
        for root in ROOTS
    }


def dumps(value: Any) -> str:
    """Return the JSON text that the saved files hold."""
    return json.dumps(value, indent=1) + "\n"


def write(folder: Path) -> None:
    """Write each chip, the component list and the registry keys to *folder* as JSON."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, chip in chips().items():
        (folder / f"{name}.json").write_text(dumps(chip.to_dict()))
    (folder / "components.json").write_text(dumps([component.to_dict() for component in components()]))
    (folder / "type_keys.json").write_text(dumps(type_keys()))


if __name__ == "__main__":
    write(Path(sys.argv[1]))
