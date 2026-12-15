"""Reductions of excitation-conserving chips keep exact sectors through jit, gradients and backends."""
import jax
import numpy as np
import pytest

from quchip import (
    Capacitive, Chip, DuffingTransmon, PortNetwork, Resonator, RWA,
    eliminate,
)
from quchip.declarative.excitation import excitation_sectors

pytestmark = pytest.mark.optional_backend
pytest.importorskip("dynamiqs")


def _readout_chip(alphas=(-0.262, -0.264), levels=(4, 4, 4, 3, 3), g=0.04, backend="dynamiqs", ports=False):
    q1 = DuffingTransmon(freq=5.326, anharmonicity=alphas[0], levels=levels[0], label="q1", T1=30000.)
    q2 = DuffingTransmon(freq=5.192, anharmonicity=alphas[1], levels=levels[1], label="q2", T1=30000.)
    bus = Resonator(freq=6.298, levels=levels[2], label="bus", internal_quality_factor=2e5)
    r1 = Resonator(freq=6.558, levels=levels[3], label="r1", internal_quality_factor=8e4)
    r2 = Resonator(freq=6.657, levels=levels[4], label="r2", internal_quality_factor=1.2e5)
    couplings = [Capacitive(q1, bus, g=0.03), Capacitive(q2, bus, g=0.03),
                 Capacitive(q1, r1, g=g, label="q1_r1"), Capacitive(q2, r2, g=0.04)]
    network = None
    if ports:
        network = PortNetwork(label="feed")
        network.port("r1", target=r1, rate=0.01)
        network.port("r2", target=r2, rate=0.01)
    return Chip([q1, q2, bus, r1, r2], couplings, port_network=network, frame=5.2, approximation=RWA(),
                backend=backend)


def _off_band(operator, dims, changes):
    """Entries whose total level change, column minus row, is not in ``changes``."""
    levels = excitation_sectors(tuple(dims))
    change = levels[None, :] - levels[:, None]
    return np.abs(np.asarray(operator))[~np.isin(change, sorted(changes))]


def _jumps(chip, resolved):
    return [np.asarray(chip.backend.to_array(op)) for op in chip.backend._collapse_operators(resolved)]


def _resolved_matrices(chip):
    resolved = chip.resolve()
    jumps = [chip.backend.to_array(op) for op in chip.backend._collapse_operators(resolved)]
    return resolved.hamiltonian().matrix(backend=chip.backend), jumps


def _assert_jit_matches_eager(build, value):
    eager_h, eager_jumps = _resolved_matrices(build(value))
    h, jumps = jax.jit(lambda x: _resolved_matrices(build(x)))(value)
    np.testing.assert_allclose(h, eager_h, atol=1e-12)
    assert len(jumps) == len(eager_jumps)
    for jump, expected in zip(jumps, eager_jumps, strict=True):
        np.testing.assert_allclose(jump, expected, atol=1e-12)


def test_transformed_port_declares_its_excitation_change_inside_jit():
    """A port transformed by an elimination traced inside jit resolves in the rotating frame."""
    def reduced(g):
        qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q", T1=20000.)
        resonator = Resonator(freq=6.0, levels=3, label="r")
        network = PortNetwork(label="m")
        network.port("r", target=resonator, rate=0.05)
        chip = Chip([qubit, resonator], [Capacitive(qubit, resonator, g=g)], port_network=network,
                    frame=5.0, approximation=RWA(), backend="dynamiqs")
        return eliminate(chip, "r", method="exact").chip

    _assert_jit_matches_eager(reduced, 0.06)


@pytest.mark.validation
def test_issue_operating_points_reduce_exactly_and_resolve():
    """Operating points that previously left stray bands reduce exactly and resolve in the rotating frame."""
    # Before sector-wise diagonalization this reported point left 2.6e-12
    # off-band entries that made the rotating-frame collapse check fail.
    alphas = (-0.2618228086648377, -0.2636511734115886)
    _assert_sector_exact_readout(eliminate(_readout_chip(alphas), "bus", method="exact").chip)


def _assert_sector_exact_readout(reduced):
    (terms,) = reduced.effective_terms
    assert np.all(_off_band(terms.hamiltonian, terms.dims, {0}) == 0.0)
    for channel in terms.channels:
        assert np.all(_off_band(channel.operator, terms.dims, terms.excitation_changes[channel.name]) == 0.0)
    for jump in _jumps(reduced, reduced.resolve()):
        assert np.all(_off_band(jump, reduced.dims, {1}) == 0.0)
