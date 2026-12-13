"""A level label names its dressed state as an initial state, as a target and in a superposition."""


import numpy as np
import pytest

from quchip import RWA, Capacitive, Chip, DuffingTransmon, QuantumSequence

# The one-excitation block under RWA() has detuning -0.1 GHz and coupling 0.03 GHz, so tan 2θ = 0.6.
RABI = np.hypot(0.1, 0.06)
COS2 = 0.5 * (1 + 0.1 / RABI)


def pair(approximation=None, frame="lab", backend="qutip"):
    """Return two transmons 100 MHz apart with g = 30 MHz."""
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.1, anharmonicity=-0.25, levels=3, label="q1")
    return Chip([q0, q1], [Capacitive(q0, q1, g=0.03, label="c")], approximation=approximation or RWA(),
                frame=frame, backend=backend)


def tight(backend):
    """Solver tolerances far below the checked differences."""
    if backend == "dynamiqs":
        dq = pytest.importorskip("dynamiqs")
        return {"method": dq.method.Tsit5(rtol=1e-10, atol=1e-12)}
    return {"atol": 1e-12, "rtol": 1e-10}


def vector(chip, state):
    return np.asarray(chip.backend.to_array(state)).reshape(-1)


def test_a_bare_start_exchanges_and_a_dressed_start_stays():
    """From the bare |10>, population falls to 1 - sin²2θ; the label overlap stays cos²θ, as it does from {"q0": 1}."""
    chip = pair()
    times = np.linspace(0.0, 1 / RABI, 201)
    bare = QuantumSequence(chip).simulate(times, initial_state=chip.bare_state(q0=1), options=tight("qutip"))
    dressed = QuantumSequence(chip).simulate(times, initial_state={"q0": 1}, options=tight("qutip"))
    # The exchange is deepest at half a period, 1 / (2 Rabi).
    assert float(np.asarray(bare.population("q0", 1))[100]) == pytest.approx(1 - 0.6**2 / 1.36, abs=1e-8)
    np.testing.assert_allclose(bare.overlap({"q0": 1}), COS2, atol=1e-8, rtol=0)
    np.testing.assert_allclose(dressed.overlap({"q0": 1}), 1.0, atol=1e-8, rtol=0)
    # Population is the local projector, and the bare ket target gives the bare overlap.
    np.testing.assert_allclose(dressed.population("q0", 1), COS2, atol=1e-8, rtol=0)
    np.testing.assert_allclose(dressed.overlap(chip.bare_state(q0=1)), COS2, atol=1e-8, rtol=0)


@pytest.mark.unit
def test_compact_bare_products_take_local_kets_inside_the_cutoff():
    """compact_state(dressed=False) reads a product of local kets on its labels, and the cutoff bounds its weight."""
    from quchip import ChargeBasisTransmon, ExcitationCutoff, Resonator

    chip = pair()
    plus = (chip["q0"].basis_state(0) + chip["q0"].basis_state(1)) / np.sqrt(2)
    compact = chip.compact_state({"q0": plus, "q1": 1}, dressed=False)
    assert compact.space.totals == (1, 2)
    native = vector(chip, chip.bare_state(q0=plus, q1=1)).reshape(3, 3)
    np.testing.assert_allclose(np.asarray(compact.values).reshape(-1),
                               [native[tuple(level)] for level in compact.space.levels], atol=1e-14, rtol=0)
    with pytest.raises(TypeError, match="dressed=False"):
        chip.compact_state({"q0": plus})
    # Half of |+>|1> has N = 2, above the cutoff.
    with pytest.raises(ValueError, match="weight 0.5"):
        chip.with_space(ExcitationCutoff(1)).compact_state({"q0": plus, "q1": 1}, dressed=False)
    # The ground levels of native-basis devices add no round-off support.
    r = Resonator(freq=6.0, levels=3, label="r")
    devices = [ChargeBasisTransmon(E_C=0.25, E_J=12.0, n_g=0.1, num_basis=7, basis="native", label=f"t{i}")
               for i in range(3)]
    plus = (r.basis_state(0) + r.basis_state(1)) / np.sqrt(2)
    assert Chip([r, *devices]).compact_state({"r": plus}, dressed=False).space.totals == (0, 1)


@pytest.mark.unit
@pytest.mark.optional_backend
def test_a_traced_local_ket_keeps_the_support_of_integer_levels():
    """Under jit and a cutoff, a traced ket counts all its levels, and an integer level counts only itself."""
    pytest.importorskip("dynamiqs")
    import jax
    import jax.numpy as jnp

    from quchip import ExcitationCutoff, Resonator

    chip = Chip([DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=2, label="a"),
                 Resonator(freq=6.0, levels=3, label="r")], backend="dynamiqs", space=ExcitationCutoff(1))

    @jax.jit
    def values(x):
        ket = jnp.array([1.0, x], dtype=complex) / jnp.sqrt(1 + x**2)
        return jnp.asarray(chip.compact_state({"a": ket, "r": 0}, dressed=False).values).reshape(-1)

    # The cutoff keeps |00>, |01> and |10>, and the resonator stays in level 0.
    np.testing.assert_allclose(np.asarray(values(0.5)), np.array([2, 0, 1]) / np.sqrt(5), atol=1e-14, rtol=0)
