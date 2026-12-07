"""Projection of multi-device operators into captured local eigenbases."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from quchip import RWA, Capacitive, Chip, Exact, Fluxonium
from quchip.utils import memory as _memory
from quchip.declarative import CouplingModel, Scalar, parameter


class _MixedCoupling(CouplingModel):
    """Sums, scalar factors and same-device products of single-device operators."""

    g: Scalar = parameter(unit="GHz")

    def interaction(self, a, b, p):
        exchange = a.charge * b.charge
        squared = (a.phi * b.charge) @ (a.phi * b.charge)
        return p.g * exchange - 0.3 * p.g * squared + 0.1 * (a.n2 * b.I)


class _OpaqueCapacitive(CouplingModel):
    """The capacitive interaction authored as one opaque two-device callable."""

    g: Scalar = parameter(unit="GHz")

    def interaction(self, a, b, p):
        del p

        def charge_product(g):
            return g * np.kron(np.asarray(a.space.matrix("n")), np.asarray(b.space.matrix("n")))

        return charge_product


class _PowerOfSum(CouplingModel):
    """The power (cos φ_a + cos φ_b)^16, which expands into 65536 single-device products."""

    g: Scalar = parameter(unit="GHz")

    def interaction(self, a, b, p):
        power = a.cos_phi * b.I + a.I * b.cos_phi
        for _ in range(4):
            power = power @ power
        return p.g * power


def _fluxonium_pair(**options) -> tuple[Fluxonium, Fluxonium]:
    return (
        Fluxonium(E_C=1.0, E_J=4.0, E_L=0.5, phi_ext=0.5, levels=5, label="fa", **options),
        Fluxonium(E_C=1.0, E_J=5.0, E_L=0.5, phi_ext=0.5, levels=5, label="fb", **options),
    )


def _dense_projection(chip: Chip) -> np.ndarray:
    """Project a two-device lab-frame Hamiltonian through its dense native product space."""
    first, second = (np.asarray(device.unresolved_hamiltonian().matrix()) for device in chip.devices)
    (coupling,) = chip.couplings
    native = (
        np.kron(first, np.eye(len(second)))
        + np.kron(np.eye(len(first)), second)
        + np.asarray(coupling.interaction_hamiltonian().matrix())
    )
    bases = chip.resolve().bases
    transform = np.kron(*(np.asarray(bases[device.label].vectors) for device in chip.devices))
    return transform.conj().T @ native @ transform


def test_projection_equals_the_dense_native_projection() -> None:
    """Both projection routes give the operator of the dense native product space."""
    # At num_basis=15 the 65536 products of (cos φ_a + cos φ_b)^16 would hold 0.6 GB,
    # and its dense lowering 7 MB, so the engine takes the dense route.
    for num_basis, model, g in ((21, _MixedCoupling, 0.05), (15, _PowerOfSum, 1e-5)):
        fa, fb = _fluxonium_pair(num_basis=num_basis)
        chip = Chip([fa, fb], couplings=[model(fa, fb, g=g)], basis="eigen")

        # The native spectrum spans about 100 GHz, so float64 round-off in either projection stays near 1e-14.
        np.testing.assert_allclose(
            np.asarray(chip.resolve(approximation=Exact()).hamiltonian().matrix()),
            _dense_projection(chip),
            rtol=0.0,
            atol=1e-12,
        )


def test_default_fluxonium_pair_resolves_without_the_dense_native_product_space() -> None:
    """Two coupled default fluxoniums need memory of order num_basis², not num_basis⁴."""
    fa, fb = _fluxonium_pair()
    chip = Chip([fa, fb], couplings=[Capacitive(fa, fb, g=0.5)], basis="eigen")

    tracemalloc.start()
    try:
        chip.freq()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # One dense native product-space array alone holds 16·num_basis⁴ bytes, 410 GB here.
    assert peak < 100 * 16 * fa.num_basis**2


def test_projection_checks_the_memory_of_the_cheaper_route(monkeypatch: pytest.MonkeyPatch) -> None:
    """The route with the smaller estimated peak runs only when that peak fits in the available memory."""
    fa, fb = _fluxonium_pair(num_basis=41)
    monkeypatch.setattr(_memory, "available_memory_bytes", lambda: 10**7)

    factorized = Chip([fa, fb], couplings=[Capacitive(fa, fb, g=0.5)], basis="eigen")
    assert factorized.resolve().dims == (5, 5)
    # The 65536 products of (cos φ_a + cos φ_b)^16 would hold 3.6 GB, and its dense lowering 0.3 GB.
    # Under Exact() the excitation-number proof of the power of a sum checks its own memory before the projection.
    for coupling, options in ((_OpaqueCapacitive(fa, fb, g=0.5), {}),
                              (_PowerOfSum(fa, fb, g=1e-5), {"approximation": RWA()})):
        chip = Chip([fa, fb], couplings=[coupling], basis="eigen", **options)
        with pytest.raises(MemoryError, match="dense projection of an operator on fa, fb at native dimension N = 1681"):
            chip.resolve()
    # At the default num_basis=400 the products would hold 339 GB, and the dense lowering 2.9 TB.
    fa, fb = _fluxonium_pair()
    chip = Chip([fa, fb], couplings=[_PowerOfSum(fa, fb, g=1e-5)], basis="eigen", approximation=RWA())
    with pytest.raises(MemoryError, match="factor-by-factor projection of an operator on fa, fb"):
        chip.resolve()
