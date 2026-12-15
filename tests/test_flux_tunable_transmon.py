"""Flux bias, SQUID asymmetry and charge-scale derivatives."""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pytest


class TestFluxTunableTransmon:
    def test_flux_for_frequency_at_bias_matches_construction(self):
        """flux_for_frequency(q.freq) should return the original flux_bias."""
        from quchip import FluxTunableTransmon

        flux_bias = 0.15
        q = FluxTunableTransmon(freq=4.2, anharmonicity=-0.20, flux_bias=flux_bias)
        phi = float(q.flux_for_frequency(q.freq))
        npt.assert_allclose(phi, flux_bias, atol=1e-5)

    def test_asymmetric_squid(self):
        """Non-zero asymmetry should affect frequency at nonzero flux."""
        from quchip import FluxTunableTransmon

        q_sym = FluxTunableTransmon(freq=4.47, anharmonicity=-0.2006, asymmetry=0.0)
        q_asym = FluxTunableTransmon(freq=4.47, anharmonicity=-0.2006, asymmetry=0.1)
        npt.assert_allclose(float(q_sym.frequency_at(0.0)), float(q_asym.frequency_at(0.0)), rtol=1e-4)
        f_sym = float(q_sym.frequency_at(0.3))
        f_asym = float(q_asym.frequency_at(0.3))
        assert f_asym > f_sym, "Asymmetric SQUID should have higher freq at non-zero flux"

    def test_flux_bias_rebind_round_trips_and_remains_jax_differentiable(self):
        """A rebound calibration serializes and its Hamiltonian remains differentiable in flux."""
        import jax
        import jax.numpy as jnp

        pytest.importorskip("dynamiqs")

        from quchip import Chip, FluxTunableTransmon
        from quchip.backend.dynamiqs import DynamiqsBackend

        q = FluxTunableTransmon(freq=4.47, anharmonicity=-0.2006, flux_bias=0.0, levels=3, label="c")
        chip = Chip([q], backend=DynamiqsBackend())
        rebound = chip.with_params({"c.flux_bias": 0.2})
        restored = Chip.from_dict(rebound.to_dict())
        assert restored.parameters["c.flux_bias"] == pytest.approx(0.2)
        assert restored.parameters["c.freq"] == pytest.approx(rebound.parameters["c.freq"])

        def first_transition(flux_bias):
            shifted = chip.with_params({"c.flux_bias": flux_bias})
            matrix = shifted.hamiltonian().matrix(backend=shifted.backend)
            energies = jnp.linalg.eigvalsh(matrix)
            return energies[1] - energies[0]

        gradient = jax.jit(jax.grad(first_transition))(0.2)
        assert jnp.isfinite(gradient)
        assert abs(float(gradient)) > 1.0e-6


def _qubit_resonator_exchange(qubit, g=0.010):
    """Return ``|<1_q 0_r|H|0_q 1_r>|`` for a two-level resonator coupled capacitively to *qubit*."""
    from quchip import Capacitive, Chip, Resonator

    resonator = Resonator(freq=5.0, levels=2, label="r")
    matrix = np.asarray(Chip([qubit, resonator], [Capacitive(qubit, resonator, g=g)]).hamiltonian().matrix())
    return abs(matrix[2, 1])


class TestChargeScale:
    @pytest.mark.optional_backend
    def test_charge_scale_gradient_matches_its_analytic_derivative(self):
        """jax.grad of the exchange element in flux_bias equals g ds/dΦ."""
        pytest.importorskip("dynamiqs")
        import jax
        import jax.numpy as jnp

        from quchip import Capacitive, Chip, FluxTunableTransmon, Resonator
        from quchip.backend.dynamiqs import DynamiqsBackend

        asymmetry, g = 0.2, 0.010
        q = FluxTunableTransmon(freq=6.0, anharmonicity=-0.2, asymmetry=asymmetry, levels=3, label="q")
        r = Resonator(freq=5.0, levels=2, label="r")
        chip = Chip([q, r], [Capacitive(q, r, g=g)], backend=DynamiqsBackend())

        def exchange(flux_bias):
            matrix = chip.with_params({"q.flux_bias": flux_bias}).hamiltonian().matrix(backend=chip.backend)
            return jnp.real(matrix[2, 1])  # <1_q 0_r|H|0_q 1_r> = g s(Φ)

        def scale_derivative(flux):
            x = np.cos(np.pi * flux) ** 2 + asymmetry**2 * np.sin(np.pi * flux) ** 2
            return 0.125 * x**-0.875 * np.pi * np.sin(2.0 * np.pi * flux) * (asymmetry**2 - 1.0)

        gradient = jax.jit(jax.grad(exchange))
        for flux in (0.0, 0.25, 0.3):
            assert float(gradient(flux)) == pytest.approx(g * scale_derivative(flux), rel=1e-10, abs=1e-15)

    @pytest.mark.validation
    def test_charge_scale_converges_to_the_charge_basis_transmon(self):
        """The exchange ratio J(Φ)/J(0) approaches the charge-basis result as (E_J,max/E_C)^(-1/2)."""
        from quchip import ChargeBasisTransmon, FluxTunableTransmon

        E_C = 0.2

        def largest_deviation(ratio):
            E_J_max = ratio * E_C

            def charge_basis(flux):
                return ChargeBasisTransmon(
                    E_C=E_C, E_J=E_J_max * np.cos(np.pi * flux), levels=2, basis="eigen", num_basis=41, label="q"
                )

            def tunable(flux):
                sweet_spot_freq = np.sqrt(8.0 * E_C * E_J_max) - E_C
                q = FluxTunableTransmon(freq=sweet_spot_freq, anharmonicity=-E_C, levels=2, label="q")
                q.flux_bias = flux
                return q

            reference = _qubit_resonator_exchange(charge_basis(0.0))
            sweet_spot = _qubit_resonator_exchange(tunable(0.0))
            return max(
                abs(
                    (_qubit_resonator_exchange(tunable(flux)) / sweet_spot)
                    / (_qubit_resonator_exchange(charge_basis(flux)) / reference)
                    - 1.0
                )
                for flux in (0.1, 0.2, 0.3)
            )

        deviations = [largest_deviation(ratio) for ratio in (60.0, 120.0, 240.0)]

        # The anharmonic correction to the charge element has relative order sqrt(E_C/E_J) (Koch et al. 2007),
        # so each doubling of E_J,max/E_C divides the remaining deviation by about sqrt(2).
        assert deviations[0] / deviations[1] == pytest.approx(np.sqrt(2.0), rel=0.1)
        assert deviations[1] / deviations[2] == pytest.approx(np.sqrt(2.0), rel=0.1)
        assert deviations[2] < 0.1 / np.sqrt(240.0)
