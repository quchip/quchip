"""Local fit evaluation keeps the ports of each neighborhood."""

from __future__ import annotations

import pytest

from quchip import Capacitive, Chip, DuffingTransmon, PortNetwork, Resonator, fit_a_dress
from quchip.inverse_design.subsystems import build_local_subsystem


def _readout_chip(ports: bool) -> Chip:
    """A transmon with a readout and a second readout, optionally with one port per readout."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    r0 = Resonator(freq=7.0, levels=3, label="r0")
    r1 = Resonator(freq=7.3, levels=3, label="r1")
    network = None
    if ports:
        network = PortNetwork(label="readout")
        for readout in (r0, r1):
            network.expose(readout.label, at=network.port(readout.label, target=readout, rate=0.006))
    return Chip([q0, r0, r1], [Capacitive(q0, r0, g=-1.0e-4, label="q0_r0")], frame=5.1, port_network=network)


@pytest.mark.unit
def test_local_subsystem_keeps_only_the_ports_of_kept_devices() -> None:
    """A local subsystem keeps each port whose targets it holds, and no network without one."""
    chip = _readout_chip(ports=True)

    assert [port.label for port in build_local_subsystem(chip, ("q0", "r0")).ports] == ["r0"]
    assert build_local_subsystem(chip, ("q0",)).port_network is None


def test_local_fit_with_independent_ports_matches_the_portless_fit() -> None:
    """Independent ports add no Hamiltonian term, so the local fit is the same with and without them."""
    expected = fit_a_dress(_readout_chip(ports=False), evaluator="local")

    result = fit_a_dress(_readout_chip(ports=True), evaluator="local")

    assert result.converged
    assert result.final_params == pytest.approx(expected.final_params, rel=1e-12)


def test_local_fit_builds_each_neighborhood_once_in_a_residual(monkeypatch) -> None:
    """A residual restricts and diagonalizes each distinct neighborhood once, and the fit evaluates its first and
    its last point once."""
    from quchip.engine import dressing, sectors
    from quchip.inverse_design import fit as fit_module

    restrictions, eigensystems, evaluated = [], [], []

    def parameters(chip: Chip) -> tuple[float, ...]:
        return (*(float(value) for device in chip.devices for value in device.tunable_params().values()),
                *(float(coupling.coupling_strength) for coupling in chip.couplings))

    def counted(module, name, record):
        original = getattr(module, name)

        def call(*args, **kwargs):
            record(*args)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, call)

    def record_candidate(candidate, *_):
        if not evaluated:
            eigensystems.clear()  # The seed of the coupling strength diagonalizes before the first residual.
        if not evaluated or evaluated[-1] is not candidate:
            evaluated.append(candidate)

    counted(fit_module, "build_local_subsystem", lambda _, labels: restrictions.append(labels))
    counted(sectors, "_eigensystem", lambda *_: eigensystems.append(1))
    counted(dressing, "_labeled_kernel_eigensystem", lambda *_: eigensystems.append(1))
    counted(fit_module, "_evaluate_checked_spec", record_candidate)

    result = fit_a_dress(_readout_chip(ports=False), evaluator="local")

    # The five targets read two neighborhoods: q0 with r0, and r1 alone. The check before the fit restricts once more.
    assert len(result.final_targets) == 5 and set(restrictions) == {("q0", "r0"), ("r1",)}
    assert len(restrictions) == 2 * (len(evaluated) + 1)
    # q0 with r0 diagonalizes the totals 0, 1 and 2, and r1 the totals 0 and 1.
    assert len(eigensystems) == 5 * len(evaluated)
    points = [parameters(candidate) for candidate in evaluated]
    assert points.count(points[0]) == 1 and points.count(parameters(result.chip)) == 1
