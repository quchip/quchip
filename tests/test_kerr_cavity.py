"""The Kerr cavity spectrum agrees with the number-state energies."""

from __future__ import annotations

import numpy as np
import numpy.testing as npt

from quchip.devices.kerr_cavity import KerrCavity


class TestKerrCavityHamiltonian:
    """Verify KerrCavity eigenvalues against the analytical formula."""

    def test_eigenvalues_analytical(self):
        """E_n = omega*n - K*n*(n-1)."""
        omega = 5.0
        K = 1.0
        levels = 8
        cav = KerrCavity(freq=omega, kerr=K, levels=levels, label="cav")
        from quchip.backend import get_default_backend
        backend = get_default_backend()
        evals = np.sort(np.linalg.eigvalsh(cav.hamiltonian().matrix(backend=backend)).real)
        expected = np.array([omega * n - K * n * (n - 1) for n in range(levels)])
        expected_sorted = np.sort(expected)
        npt.assert_allclose(evals, expected_sorted, atol=1e-10)
