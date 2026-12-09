"""The statics eigensystem against the chip's own lab-frame Hamiltonian, and its limits at ties and asymmetries."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from quchip import Capacitive, ChargeDrive, Chip, Coupling, DuffingTransmon, Exact, Resonator
from quchip.algebra import OperatorAlgebra

pytestmark = pytest.mark.filterwarnings("ignore::quchip.AccuracyWarning")

DYNAMIQS = pytest.mark.optional_backend
BACKENDS = ["qutip", pytest.param("dynamiqs", marks=DYNAMIQS)]


def _coherent_projector(a: Any, b: Any, algebra: OperatorAlgebra) -> Any:
    """|alpha><alpha| on the first mode for alpha = 1, built with the factories of the active algebra."""
    ket = algebra.coherent(2, 1.0)
    return algebra.tensor(algebra.matmul(ket, algebra.dag(ket)), algebra.identity(2))


def _callback_chip(**options: Any) -> Chip:
    """Two two-level modes at 5 and 6 GHz, coupled by 0.1 GHz times a coherent-state projector on the first."""
    a = Resonator(freq=5.0, levels=2, label="a")
    b = Resonator(freq=6.0, levels=2, label="b")
    return Chip([a, b], [Coupling(a, b, g=0.1, interaction=_coherent_projector, label="ab")],
                approximation=Exact(), **options)


def _transmon_pair(**options: Any) -> Chip:
    """Two coupled three-level transmons under Exact()."""
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="a")
    b = DuffingTransmon(freq=5.3, anharmonicity=-0.22, levels=3, label="b")
    return Chip([a, b], [Capacitive(a, b, g=0.02, label="g")], approximation=Exact(), **options)


@pytest.mark.e2e
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("build", [_callback_chip, _transmon_pair], ids=["callback coupling", "transmon pair"])
def test_dressed_eigensystem_diagonalizes_the_lab_frame_hamiltonian_of_the_backend(build: Any, backend: str) -> None:
    """With U and E from chip.dress() and H in GHz from the chip's lab-frame resolve, H U = U diag(E) to rounding."""
    if backend == "dynamiqs":
        pytest.importorskip("dynamiqs")
    chip = build(backend=backend)
    dressed = chip.dress()
    vectors = np.asarray(dressed.eigenvector_matrix, dtype=complex)
    energies = np.asarray(dressed.eigenvalues, dtype=float)
    native = chip.resolve(frame="lab").hamiltonian().matrix(backend=chip.backend)
    hamiltonian = np.asarray(chip.backend.to_array(native), dtype=complex)

    np.testing.assert_allclose(hamiltonian @ vectors, vectors * energies[None, :], rtol=0, atol=1e-12)


@pytest.mark.unit
def test_callback_with_a_coherent_state_keeps_its_dressed_frequency() -> None:
    """A coupling built from a two-level coherent state gives the dressed frequency of the solver backends."""
    assert float(_callback_chip().freq("a")) == pytest.approx(5.042434614008, abs=5e-12)


@pytest.mark.unit
def test_drive_element_of_a_coherent_state_operator_keeps_its_value() -> None:
    """A charge operator |alpha><alpha| at two levels and alpha = 1 gives <1|D|0> = sin(1) cos(1)."""

    class ProjectorCharge(Resonator):
        def charge_coupling_operator(self) -> Any:
            ket = self.coherent_state(1.0)
            return ket @ ket.dag()

    mode = ProjectorCharge(freq=5.0, levels=2, label="a")
    chip = Chip([mode])
    chip.wire(ChargeDrive(target=mode, label="d"))

    element = complex(chip.drive_matrix_elements("a")["d"])

    assert element == pytest.approx(np.sin(1.0) * np.cos(1.0), abs=1e-12)
    assert element == pytest.approx(0.4546487134, abs=5e-11)
