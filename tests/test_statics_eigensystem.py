"""The statics eigensystem against the chip's own lab-frame Hamiltonian, and its limits at ties and asymmetries."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from quchip import Capacitive, ChargeDrive, Chip, Coupling, DuffingTransmon, Exact, Resonator, eliminate
from quchip.algebra import OperatorAlgebra, algebra_context
from quchip.algebra.array import array_kernel
from quchip.backend import coerce_backend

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
    """With U and E from chip.dress() and H in GHz as the solver backend assembles it, H U = U diag(E) to rounding."""
    if backend == "dynamiqs":
        pytest.importorskip("dynamiqs")
    chip = build(backend=backend)
    dressed = chip.dress()
    vectors = np.asarray(dressed.eigenvector_matrix, dtype=complex)
    energies = np.asarray(dressed.eigenvalues, dtype=float)
    # Inside the scope of the backend, resolve() builds on it and not on the kernel of the statics.
    with algebra_context(chip.backend):
        resolved = chip.resolve(frame="lab")
        native = resolved.hamiltonian().matrix()
    if backend == "dynamiqs":
        # The kernel stores CSR. dynamiqs stores DIA, or a dense operator for the dense projector.
        assert "csr" not in {term.operator.layout for term in resolved.static_terms}
    hamiltonian = np.asarray(native, dtype=complex)

    np.testing.assert_allclose(hamiltonian @ vectors, vectors * energies[None, :], rtol=0, atol=1e-12)


@pytest.mark.e2e
@DYNAMIQS
@pytest.mark.parametrize(("levels", "alpha"), [(3, 1.0j), (5, -1.3 + 0.8j)])
def test_coherent_state_of_dynamiqs_is_that_of_the_kernel_and_of_qutip(levels: int, alpha: complex) -> None:
    """At 3 and 5 levels, coherent() of dynamiqs equals that of the kernel and of QuTiP to 1e-12."""
    pytest.importorskip("dynamiqs")
    states = [np.asarray(algebra.to_array(algebra.coherent(levels, alpha)), dtype=complex)
              for algebra in (coerce_backend("dynamiqs"), array_kernel(), coerce_backend("qutip"))]

    np.testing.assert_allclose(states[0], states[1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(states[0], states[2], rtol=0, atol=1e-12)


@pytest.mark.unit
def test_exact_elimination_keeps_an_exchange_below_the_tidy_up_of_qutip() -> None:
    """Modes detuned by 2e-15 GHz with g = 1e-15 GHz: the lifted |1> of an exact elimination has P_b = 0.1464."""
    exchange = 1e-15
    a = Resonator(freq=0.001, levels=2, label="a")
    b = Resonator(freq=0.001 + 2e-15, levels=2, label="b")
    detuning = float(b.freq) - float(a.freq)
    chip = Chip([a, b], [Capacitive(a, b, g=exchange, label="ab")], approximation=Exact(), backend="qutip")

    lifted = np.asarray(eliminate(chip, "b", method="exact").mapping.embedding)[:, 1]

    # The two-state mixing. QuTiP's addition removes this exchange, and a reduction built with it gave zero.
    two_state = (1 - abs(detuning) / np.sqrt(detuning**2 + 4 * exchange**2)) / 2
    # Rounding of the two frequencies at 1e-19 GHz moves the mixing in its fifth digit.
    assert two_state == pytest.approx(0.14645, abs=1e-5)
    assert abs(lifted[1]) ** 2 + abs(lifted[3]) ** 2 == pytest.approx(two_state, abs=5e-5)


def _identical_transmons(**options: Any) -> Chip:
    """Two identical three-level transmons (5.0 GHz, anharmonicity -0.25 GHz) with g = 0.01 GHz under Exact()."""
    a = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="a")
    b = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="b")
    return Chip([a, b], [Capacitive(a, b, g=0.01, label="g")], approximation=Exact(), **options)


@pytest.mark.unit
@DYNAMIQS
def test_tied_labels_take_the_two_tied_levels_and_the_backends_agree() -> None:
    """The tied labels (1, 2) and (2, 1) share 14.730020534 and 14.770020492 GHz, the same way on each backend."""
    pytest.importorskip("dynamiqs")
    tied = [14.730020534, 14.770020492]
    chips = [_identical_transmons(), _identical_transmons(backend="qutip"), _identical_transmons(backend="dynamiqs")]
    energies = [(float(chip.energy({"a": 1, "b": 2})), float(chip.energy({"a": 2, "b": 1}))) for chip in chips]

    # Rounding in the eigenvectors decides which label takes which level, so it can differ between LAPACK builds.
    assert sorted(energies[0]) == pytest.approx(tied, abs=5e-10)
    assert energies[1] == energies[0] and energies[2] == energies[0]


@pytest.mark.unit
def test_statics_keep_an_exchange_below_the_tidy_up_of_qutip() -> None:
    """Two identical modes with g = 1e-15 GHz split by 2g, where QuTiP's addition removes entries below 1e-14."""
    a = Resonator(freq=0.001, levels=2, label="a")
    b = Resonator(freq=0.001, levels=2, label="b")
    chip = Chip([a, b], [Capacitive(a, b, g=1e-15, label="g")], approximation=Exact())

    energies = sorted([float(chip.energy({"a": 0, "b": 1})), float(chip.energy({"a": 1, "b": 0}))])

    assert energies[1] - energies[0] == pytest.approx(2e-15, abs=1e-17)
    assert chip.dress().assignment_overlaps[(0, 1)] == pytest.approx(0.5, abs=1e-9)


@pytest.mark.unit
def test_number_statics_read_the_lower_triangle_of_an_asymmetric_effective_term() -> None:
    """Opposite entries 2 and 2 + 2e-12 GHz pass the Hermitian check, and the energies are those of the entry 2."""
    from quchip import EffectiveTerms

    def energies(upper: float) -> np.ndarray:
        mode = Resonator(freq=5.0, levels=2, label="a")
        terms = EffectiveTerms(("a",), (2,), np.array([[0.0, upper], [2.0, 0.0]]))
        return np.asarray(Chip([mode], effective_terms=(terms,), approximation=Exact()).dress().eigenvalues)

    np.testing.assert_array_equal(energies(2.0 + 2e-12), energies(2.0))
    # The symmetrized matrix, which the traced solver and v0.5.0 use, has its upper level 6.25e-13 GHz higher.
    symmetrized = 2.5 + np.sqrt(2.5**2 + (2.0 + 1e-12) ** 2)
    assert symmetrized - energies(2.0)[1] == pytest.approx(6.25e-13, abs=5e-15)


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
