"""Collapse support remains structural through bases and retained coordinates."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quchip import (
    RWA, Capacitive, Chip, DuffingTransmon, EffectiveTerms, PortNetwork,
    QuantumSequence, Resonator, eliminate,
)
from quchip.chip.effective import OperatorProjection
from quchip.engine.frames import IncompatibleFrameError
from tests.extension_guide import CollectiveDecayCoupling
from quchip.declarative import DeviceModel, Scalar, parameter


class Diagonal(DeviceModel):
    freq: Scalar = parameter()

    def local_hamiltonian(self, op, p):
        return p.freq * op.n - 3. * (op.n @ op.n)


def _readout_chip(*, loss=False, backend="dynamiqs"):
    a = DuffingTransmon(freq=5., anharmonicity=-.25, levels=2, label="a", T1=200. if loss else None)
    b = DuffingTransmon(freq=5.2, anharmonicity=-.25, levels=2, label="b")
    bus = Resonator(freq=6.3, levels=2, label="bus")
    readout = Resonator(freq=7., levels=2, label="readout")
    network = PortNetwork(label="m")
    network.port("out", target=readout, rate=.05)
    return Chip([a, b, bus, readout], [Capacitive(a, bus, g=.08, label="leg"),
                Capacitive(b, bus, g=.08), Capacitive(a, readout, g=.06)],
                port_network=network, approximation=RWA(), backend=backend, frame="rotating")


@pytest.mark.validation
@pytest.mark.optional_backend
def test_collective_decay_frequency_gradient_matches_one_excitation_solution():
    """Collective decay in a common frame matches the independent two-amplitude solution."""
    from scipy.linalg import expm

    pytest.importorskip("dynamiqs")
    a = DuffingTransmon(freq=5., anharmonicity=-.25, levels=2, label="a")
    b = DuffingTransmon(freq=5.05, anharmonicity=-.25, levels=2, label="b")
    shared = CollectiveDecayCoupling(a, b, exchange_strength=0., decay_rate=.1, label="shared")
    source = Chip([a, b], [shared], frame=5., approximation=RWA(), backend="dynamiqs")

    def population(frequency):
        chip = source.with_params({"a.freq": frequency})
        result = QuantumSequence(chip).simulate(tlist=jnp.linspace(0., 5., 11), initial_state={"a": 1})
        return jnp.real(result.population("a", level=1)[-1])

    def reference(frequency):
        generator = -2j * np.pi * np.diag([frequency - 5., .05]) - .05 * np.ones((2, 2))
        return abs((expm(5. * generator) @ [1., 0.])[0]) ** 2

    point, step = 4.97, 1e-5
    plain = population(point)
    compiled, compiled_derivative = jax.jit(jax.value_and_grad(population))(point)
    # dynamiqs integrates at rtol 1e-9 and atol 1e-11 by default. The bound is ten times that rtol.
    np.testing.assert_allclose([plain, compiled], reference(point), rtol=1e-8, atol=1e-11)
    expected = (reference(point + step) - reference(point - step)) / (2 * step)
    # The central difference of the exact solution has O(step^2) error near 1e-10, so solver error dominates.
    np.testing.assert_allclose(compiled_derivative, expected, rtol=1e-7, atol=1e-11)


@pytest.mark.optional_backend
def test_sw_induced_loss_still_rejects_incompatible_frames():
    """The induced loss on the other survivor cannot share a phase in independent frames."""
    pytest.importorskip("dynamiqs")
    source = _readout_chip(loss=True)

    def amplitude(g):
        reduced = eliminate(source.with_params({"leg.g": g}), "bus").chip
        return jnp.real(reduced.resolve().collapse_terms[0].operator.to_dense()[0, 1])

    with pytest.raises(ValueError, match="operator bands with different phases"):
        jax.jit(amplitude)(.08)


@pytest.mark.optional_backend
def test_traced_diagonal_basis_keeps_authored_order_and_rejects_reordered_levels():
    """Traced energies keep a diagonal model's authored level order, and execution checks that order."""
    pytest.importorskip("dynamiqs")

    def operator(frequency):
        a = Diagonal(freq=frequency, levels=3, label="a")
        b = Diagonal(freq=frequency, levels=3, label="b")
        chip = Chip([a, b], [CollectiveDecayCoupling(a, b, exchange_strength=0., decay_rate=.1)], frame=1.,
                    backend="dynamiqs")
        return chip.resolve().collapse_terms[0].operator.to_dense()

    compiled = jax.jit(operator)
    # At f=10 the energies 0, 7 and 8 are in index order. Both calls build the same exact entries.
    np.testing.assert_allclose(compiled(10.), operator(10.), atol=2e-14)
    # At f=9 the energies 0, 6 and 6 tie. The stable sort keeps their index order, as tracing does.
    np.testing.assert_allclose(compiled(9.), operator(9.), atol=2e-14)
    # At f=-1 the energies 0, -4 and -14 are reversed. Plain evaluation sorts them, and one phase remains.
    operator(-1.)
    # At f=5 the energies 0, 2 and -2 give the native lowering edges level changes 1 and -2.
    with pytest.raises(ValueError, match="operator bands with different phases"):
        operator(5.)
    for frequency in (-1., 5.):
        with pytest.raises(jax.errors.JaxRuntimeError, match="out of index order"):
            compiled(frequency).block_until_ready()
        with pytest.raises(ValueError, match="out of index order"):
            jax.grad(lambda f: jnp.real(operator(f)[1, 0]))(frequency)


@pytest.mark.optional_backend
def test_traced_eigen_truncation_keeps_only_the_lowest_levels():
    """A traced eigen truncation keeps the levels of plain evaluation, and a lower dropped level raises."""
    pytest.importorskip("dynamiqs")
    q = DuffingTransmon(freq=1., anharmonicity=-.9, levels=5, label="q")
    q.basis, q.projection_levels = "eigen", 3
    chip = Chip([q], backend="dynamiqs")

    def energies(frequency):
        return chip.with_params({"q.freq": frequency}).resolve(frame="lab").bases["q"].energies

    compiled = jax.jit(energies)
    # At f=3 the energies 0, 3, 5.1, 6.3 and 6.6 increase, so both calls keep the first three exactly.
    np.testing.assert_allclose(compiled(3.), energies(3.), atol=1e-14)
    # At f=1 the energies are 0, 1, 1.1, 0.3 and -1.4. Plain evaluation keeps levels 4, 0 and 3.
    np.testing.assert_allclose(energies(1.), [-1.4, 0., .3], atol=1e-14)
    with pytest.raises(jax.errors.JaxRuntimeError, match="out of index order"):
        compiled(1.).block_until_ready()


def test_concrete_device_values_keep_sorted_levels_inside_a_trace():
    """Concrete device values inside a JAX trace give the sorted levels of plain evaluation."""
    # Above level 21 the authored energies of this model decrease, so a traced order check would fail.
    q = DuffingTransmon(freq=5., anharmonicity=-.25, levels=24, label="q")
    gap = jax.jit(lambda scale: scale * q.transition_frequency(0, 1))(1.)
    # E_1 - E_0 is exactly the frequency in floating point.
    assert float(gap) == 5.


def test_collective_channel_rechecks_bands_after_an_undeclared_map():
    """A collective channel that crosses a map with no declared level changes keeps its retained bands."""
    q = Resonator(freq=5., levels=2, label="q")
    r = Resonator(freq=5.5, levels=2, label="r")
    # The map mixes |00> and |11>, so it adds total level changes of two.
    mixing = np.eye(4, dtype=complex)
    mixing[np.ix_([0, 3], [0, 3])] = [[np.cos(.3), np.sin(.3)], [-np.sin(.3), np.cos(.3)]]
    projection = OperatorProjection(("q", "r"), (2, 2), ("q", "r"), (2, 2), mixing)
    terms = EffectiveTerms(("q", "r"), (2, 2), np.zeros((4, 4)), projection=projection, label="user")
    shared = CollectiveDecayCoupling(q, r, exchange_strength=0., decay_rate=.1, label="shared")
    chip = Chip([q, r], [shared], effective_terms=(terms,), approximation=RWA(), frame=5.)
    with pytest.raises(ValueError, match="operator bands with different phases"):
        chip.resolve()


def test_global_elimination_drops_level_changes_after_an_undeclared_map():
    """A global elimination declares no level changes when an earlier map declared none."""
    q = Resonator(freq=5., levels=2, label="q")
    r = Resonator(freq=5.5, levels=2, label="r")
    bus = Resonator(freq=7., levels=3, label="bus")
    mixing = np.eye(4, dtype=complex)
    mixing[np.ix_([0, 3], [0, 3])] = [[np.cos(.3), -np.sin(.3)], [np.sin(.3), np.cos(.3)]]
    projection = OperatorProjection(("q", "r"), (2, 2), ("q", "r"), (2, 2), mixing)
    terms = EffectiveTerms(("q", "r"), (2, 2), np.zeros((4, 4)), projection=projection, label="user")
    shared = CollectiveDecayCoupling(q, r, exchange_strength=0., decay_rate=.1, label="shared")
    chip = Chip([q, r, bus], [Capacitive(r, bus, g=.05, label="rb"), shared], effective_terms=(terms,),
                approximation=RWA(), frame=5.)
    with pytest.raises(IncompatibleFrameError, match="operator bands with different phases"):
        chip.resolve()
    reduced = eliminate(chip, "bus").chip
    assert reduced.effective_terms[-1].excitation_changes is None
    with pytest.raises(IncompatibleFrameError, match="operator bands with different phases"):
        reduced.resolve()


def test_global_elimination_without_an_earlier_map_keeps_level_changes():
    """A global elimination on a chip with no earlier map declares the level changes of its channels."""
    q = DuffingTransmon(freq=5., anharmonicity=-.25, levels=2, label="q")
    r = DuffingTransmon(freq=5.5, anharmonicity=-.25, levels=2, label="r")
    bus = DuffingTransmon(freq=7., anharmonicity=-.25, levels=3, label="bus", T1=100.)
    chip = Chip([q, r, bus], [Capacitive(q, bus, g=.05, label="qb"), Capacitive(r, bus, g=.05, label="rb")],
                approximation=RWA(), frame=5.)
    terms, = eliminate(chip, "bus").chip.effective_terms
    assert terms.excitation_changes == {"thermal_emission": frozenset({1})}
