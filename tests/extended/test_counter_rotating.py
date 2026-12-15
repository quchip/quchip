"""Two-body band selection, device ordering and phase-sensitive frame equivalence."""

from __future__ import annotations

from quchip.approximations import RWA, Exact

import numpy as np
import pytest

from quchip.engine.bands import (
    _decompose_product_canonical_bands,
    canonical_to_dense_array,
    decompose_canonical_bands,
)
from quchip.algebra.canonical import CanonicalOperator


def _annihilation(d: int) -> np.ndarray:
    """Lowering operator a for a d-level truncated oscillator."""
    a = np.zeros((d, d), dtype=complex)
    for n in range(1, d):
        a[n - 1, n] = np.sqrt(n)
    return a


def _capacitive_full(d_a: int, d_b: int) -> np.ndarray:
    """Full (a + a†)(b + b†) in product basis, analytically."""
    a = _annihilation(d_a)
    b = _annihilation(d_b)
    x_a = a + a.conj().T  # a + a†
    x_b = b + b.conj().T  # b + b†
    return np.kron(x_a, x_b)


def _two_body_canonical(matrix: np.ndarray, d_a: int, d_b: int) -> CanonicalOperator:
    """Wrap a dense product-basis matrix as a two-mode CanonicalOperator."""
    return CanonicalOperator.from_dense(matrix, dims=(d_a, d_b), subsystem_labels=("a", "b"))


def _decompose(matrix: np.ndarray, d_a: int, d_b: int) -> dict[tuple[int, int], np.ndarray]:
    """Decompose via the production canonical path; return dense band matrices."""
    bands = _decompose_product_canonical_bands(_two_body_canonical(matrix, d_a, d_b), (d_a, d_b))
    return {band: np.asarray(canonical_to_dense_array(c)) for band, c in bands.items()}


@pytest.mark.unit
class TestDecomposition:
    """The product-band decomposition on two devices."""

    # Shared dimensions for the capacitive coupling tests
    DA, DB = 3, 5

    def test_uniformly_tiny_operator_keeps_proportionate_bands(self):
        """Scaling every entry down by the same factor prunes no band: the cutoff is relative to the operator's norm."""
        full = _capacitive_full(self.DA, self.DB)
        tiny = 1e-18 * full
        bands = _decompose(tiny, self.DA, self.DB)
        assert set(bands.keys()) == {(1, 1), (1, -1), (-1, 1), (-1, -1)}

    def test_band_far_below_rtol_of_parent_is_dropped(self):
        """A band many orders of magnitude below the parent's norm is pruned; comparable bands survive."""
        full = _capacitive_full(self.DA, self.DB)
        contaminated = full.copy()
        contaminated[0, 0] = 1e-20  # populates the (0, 0) band alone, far below the O(1) dominant bands
        bands = _decompose(contaminated, self.DA, self.DB)
        assert (0, 0) not in bands, f"Expected (0, 0) band to be pruned, got {bands.keys()}"
        assert set(bands.keys()) == {(1, 1), (1, -1), (-1, 1), (-1, -1)}


class TestHamiltonianStructure:
    """Tests for ΔN decomposition wiring in Chip and engine."""

    @pytest.mark.unit
    @pytest.mark.parametrize("approximation", [Exact(), RWA()], ids=["Exact", "RWA"])
    def test_coupling_written_in_the_reversed_device_order_resolves_to_the_same_model(self, approximation):
        """Capacitive(r, q) on the chip [q, r] gives the terms of Capacitive(q, r), at t = 0, 3.7 and 9 ns."""
        from quchip import Capacitive, Chip, DuffingTransmon, Resonator

        def total(reverse: bool, time: float) -> np.ndarray:
            q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
            r = Resonator(freq=7.0, levels=5, label="r")
            coupling = Capacitive(r, q, g=0.05, label="g") if reverse else Capacitive(q, r, g=0.05, label="g")
            model = Chip([q, r], [coupling], frame="rotating").resolve(approximation=approximation)
            terms = [np.asarray(term.operator.to_dense()) * term.coefficient for term in model.static_terms]
            terms += [np.asarray(term.operator.to_dense()) * term.time_dependence.signal.evaluate(time, xp=np)
                      for term in model.dynamic_terms]
            return sum(terms)

        for time in (0.0, 3.7, 9.0):
            np.testing.assert_allclose(total(True, time), total(False, time), atol=1e-13)


def test_lab_vs_rotating_lowering_phase_parity_nonrwa():
    """An exact interaction gives the same demodulated complex field in both frames."""
    from quchip import Capacitive, Chip, DuffingTransmon, Resonator
    from quchip.dynamics.solve import simulate

    def field(frame):
        q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
        r = Resonator(freq=7.0, levels=5, label="r")
        chip = Chip([q, r], [Capacitive(q, r, g=0.05)], frame=frame, approximation=Exact())
        result = simulate(
            chip, [], np.linspace(0, 200, 501),
            initial_state=chip.bare_state(q=0, r=r.coherent_state(0.2)),
            e_ops={"r": r.lowering_operator()},
            options={"nsteps": 10000, "atol": 1e-10, "rtol": 1e-10},
        )
        return np.asarray(result._expect_data["r"].values)

    lab = field("lab")
    assert abs(lab[0] - 0.2) < 1e-6
    np.testing.assert_allclose(field("rotating"), lab, atol=2e-4, rtol=0)


@pytest.mark.unit
class TestConcreteZeroBandDrop:
    """Traced sparse operators retain their declared support."""

    def test_traced_sparse_payload_keeps_only_structural_bands(self) -> None:
        """Traced sparse values retain declared one- and two-mode structure."""
        import jax
        import jax.numpy as jnp

        seen: dict[str, object] = {}

        @jax.jit
        def reconstruct(scale):
            canonical = CanonicalOperator.from_dia(
                scale * jnp.asarray([[0.0, 1.0, 2.0]], dtype=jnp.complex128),
                np.asarray([1], dtype=int),
                shape=(3, 3),
                dims=(3,),
                subsystem_labels=("q",),
            )
            bands = decompose_canonical_bands(canonical, 3)
            seen["weights"] = tuple(bands)
            seen["layouts"] = {band.layout for band in bands.values()}
            return sum(canonical_to_dense_array(band) for band in bands.values())

        rebuilt = reconstruct(jnp.asarray(2.0))
        assert seen == {"weights": (1,), "layouts": {"dia"}}
        np.testing.assert_allclose(
            np.asarray(rebuilt),
            np.asarray([[0.0, 2.0, 0.0], [0.0, 0.0, 4.0], [0.0, 0.0, 0.0]]),
        )

        seen_two: dict[str, object] = {}

        @jax.jit
        def reconstruct_two(scale):
            canonical = CanonicalOperator.from_dia(
                scale * jnp.asarray([[0.0, 0.0, 0.0, 1.0]], dtype=jnp.complex128),
                np.asarray([3], dtype=int),
                shape=(4, 4),
                dims=(2, 2),
                subsystem_labels=("a", "b"),
            )
            bands = _decompose_product_canonical_bands(canonical, (2, 2))
            seen_two["weights"] = tuple(bands)
            seen_two["layouts"] = {band.layout for band in bands.values()}
            return sum(canonical_to_dense_array(band) for band in bands.values())

        rebuilt_two = reconstruct_two(jnp.asarray(3.0))
        assert seen_two == {"weights": ((1, 1),), "layouts": {"csr"}}
        expected_two = np.zeros((4, 4), dtype=complex)
        expected_two[0, 3] = 3.0
        np.testing.assert_allclose(np.asarray(rebuilt_two), expected_two)
