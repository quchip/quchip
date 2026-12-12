"""The chip's own calls on the array kernel: resolve, the Hamiltonians, describe and status need no solver library."""

from __future__ import annotations

import gc
import importlib.util
import subprocess
import sys

import numpy as np
import pytest

from quchip import (
    Capacitive,
    ChargeDrive,
    Chip,
    Coupling,
    CustomSpace,
    DeviceModel,
    DuffingTransmon,
    Exact,
    PortNetwork,
    QuantumSequence,
    Resonator,
    Scalar,
    eliminate,
    parameter,
)
from quchip.algebra import ArrayAlgebra, ArrayOperator
from quchip.algebra.array import array_kernel
from quchip.control.envelopes import Gaussian
from tests.physics_sentinel.test_refactor_references import assert_matches
from tools.write_refactor_references import bus_elimination, load_references

pytestmark = pytest.mark.filterwarnings("ignore::quchip.AccuracyWarning")

HAS_SOLVER = importlib.util.find_spec("qutip") is not None
SOLVER_MODULES = ("qutip", "dynamiqs")


def _pair() -> tuple[Chip, DuffingTransmon, Resonator]:
    """A four-level transmon and a five-level resonator with a drive line on the transmon."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=4, label="q")
    r = Resonator(freq=7.0, levels=5, label="r")
    chip = Chip([q, r], [Capacitive(q, r, g=0.05, label="qr")])
    chip.wire(ChargeDrive(q, label="xy"))
    return chip, q, r


def _pair_matrices() -> tuple[np.ndarray, np.ndarray]:
    """Return the Hamiltonian of the pair as defined and under the RWA, in GHz, written out by hand."""
    a = np.diag(np.sqrt(np.arange(1.0, 4.0)), 1)
    b = np.diag(np.sqrt(np.arange(1.0, 5.0)), 1)
    n_q, n_r = a.T @ a, b.T @ b
    local = np.kron(5.0 * n_q - 0.125 * n_q @ (n_q - np.eye(4)), np.eye(5)) + 7.0 * np.kron(np.eye(4), n_r)
    exchange = 0.05 * (np.kron(a.T, b) + np.kron(a, b.T))
    pair_terms = 0.05 * (np.kron(a, b) + np.kron(a.T, b.T))
    return local + exchange - pair_terms, local + exchange


@pytest.mark.unit
def test_pair_gives_its_statics_and_its_own_calls() -> None:
    """The pair gives its dressed numbers, both Hamiltonians, a resolved model, a description and a status."""
    chip, q, r = _pair()
    assert chip.freq(q) == pytest.approx(4.9987507802749604, abs=1e-12)
    assert chip.freq(r) == pytest.approx(7.0012492197250396, abs=1e-12)
    assert chip.dispersive_shift(q, r) == pytest.approx(-0.00027715760913693543, abs=1e-12)
    np.testing.assert_allclose(
        np.asarray(chip.kerr_matrix().values),
        [[-0.24972275082271445, -0.00027715760913693543], [-0.00027715760913693543, -9.156814861910334e-08]],
        atol=1e-12,
    )
    as_defined, under_rwa = _pair_matrices()
    np.testing.assert_allclose(np.asarray(chip.unresolved_hamiltonian().matrix()), as_defined, atol=1e-12)
    np.testing.assert_allclose(np.asarray(chip.hamiltonian().matrix()), under_rwa, atol=1e-12)
    resolved = chip.resolve()
    assert resolved.dims == (4, 5)
    total = sum(np.asarray(term.operator.to_dense()) * term.coefficient for term in resolved.static_terms)
    np.testing.assert_allclose(total / (2 * np.pi), under_rwa, atol=1e-12)
    assert "ChargeDrive" in chip.describe() and "Sectors" in chip.describe()


@pytest.mark.unit
def test_two_chips_that_share_a_device_follow_a_write_to_it() -> None:
    """Two chips that hold one device both give its new frequency after a write, also from filled caches."""
    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=3, label="r")
    pair, alone = Chip([q, r], [Capacitive(q, r, g=0.05, label="qr")]), Chip([q])
    before = pair.freq(q)
    assert alone.freq(q) == pytest.approx(5.0)
    q.freq = 5.2
    assert alone.freq(q) == pytest.approx(5.2)
    assert pair.freq(q) - before == pytest.approx(0.2, abs=1e-3)


@pytest.mark.unit
def test_status_prints_the_dressed_frequencies(capsys: pytest.CaptureFixture[str]) -> None:
    """status() prints each device with its dressed frequency."""
    chip, _, _ = _pair()
    chip.status()
    printed = capsys.readouterr().out
    assert "dressed=4.99875 GHz" in printed and "dressed=7.00125 GHz" in printed


@pytest.mark.unit
def test_resolved_model_of_a_default_chip_is_stored_by_the_kernel() -> None:
    """chip.resolve() and sequence.resolve() hold NumPy values in the CSR layout of the kernel."""
    chip, _, _ = _pair()
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=Gaussian(duration=10.0, sigmas=3.0, amplitude=0.02), freq=5.0)
    for resolved in (chip.resolve(), chip.resolve(frame="rotating"), sequence.resolve()):
        operators = [term.operator for term in resolved.static_terms + resolved.dynamic_terms]
        assert operators
        assert {operator.layout for operator in operators} == {"csr"}
        assert all(isinstance(operator.values, np.ndarray) for operator in operators)


@pytest.mark.e2e
def test_own_calls_of_a_default_chip_load_no_solver_library() -> None:
    """After every own call of a chip, sys.modules holds no solver library, and the handed-out objects are kernel's."""
    script = (
        "import contextlib, io, sys\n"
        "from quchip import Capacitive, ChargeDrive, Chip, DuffingTransmon, QuantumSequence, Resonator\n"
        "from quchip import eliminate, eliminate_spectators\n"
        "from quchip.control.envelopes import Gaussian\n"
        "q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=4, label='q')\n"
        "r = Resonator(freq=7.0, levels=5, label='r')\n"
        "chip = Chip([q, r], [Capacitive(q, r, g=0.05, label='qr')])\n"
        "chip.wire(ChargeDrive(q, label='xy'))\n"
        "sequence = QuantumSequence(chip)\n"
        "sequence.schedule('xy', envelope=Gaussian(duration=10.0, sigmas=3.0, amplitude=0.02))\n"
        "chip.describe(); chip.unresolved_hamiltonian().matrix(); chip.hamiltonian().matrix(); chip.resolve()\n"
        "chip.resolve(frame='rotating'); chip.resolve().dress().dressed_eigenvalues\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        "    chip.status()\n"
        "sequence.resolve(); sequence.describe(); q.resolve()\n"
        "chip.freq(q); chip.kerr_matrix(); chip.dispersive_shift(q, r); chip.settings; chip.partition()\n"
        "q2 = DuffingTransmon(freq=5.3, anharmonicity=-0.22, levels=3, label='q2')\n"
        "joined = Chip([q, q2, r], [Capacitive(q, r, g=0.05), Capacitive(q2, r, g=0.04)])\n"
        "reduced = eliminate(joined, r).chip\n"
        "reduced.freq(q); eliminate_spectators(joined, [q, q2]).chip.freq(q2)\n"
        "handed = (q.lowering_operator(), chip.state({q: 1}), chip.dress().eigenstates[0], chip.bare_state(q=1),\n"
        "          chip.observable(q, 'n'), chip.from_array(q.number_operator(), device=q))\n"
        "print(sorted({type(value).__name__ for value in handed}))\n"
        "print(sorted(name for name in ('qutip', 'dynamiqs') if sys.modules.get(name) is not None))\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert done.stdout.strip().splitlines()[-2:] == ["['ArrayOperator']", "[]"]


@pytest.mark.e2e
def test_import_of_quchip_loads_no_extra() -> None:
    """After import quchip in a new process, sys.modules holds no extras package, no solver or plot library, and no
    SciPy optimizer."""
    script = (
        "import sys, quchip\n"
        "extras = ('quchip.backend', 'quchip.results', 'quchip.dynamics', 'quchip.gateset', 'quchip.viz',"
        " 'quchip.interop.scqubits', 'quchip.interop.qutip_qip')\n"
        "libraries = ('qutip', 'matplotlib', 'dynamiqs', 'loky')\n"
        "print(sorted(name for name in sys.modules if name.startswith((*extras, 'scipy.optimize'))"
        " or name.split('.')[0] in libraries))\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"

@pytest.mark.unit
def test_operators_and_kets_are_of_the_kernel_on_every_install() -> None:
    """Outside every scope the helpers return kernel objects, and chip.backend names the solver or raises."""
    chip, q, _ = _pair()
    helpers = (q.lowering_operator(), q.number_operator(), q.basis_state(1), chip.state({q: 1}),
               chip.operator_in_dressed_basis(q, "n"), chip.dress().eigenstates[0],
               chip.resolve().dress().eigenstates[0],
               eliminate(chip, "r").mapping.project_state(chip.state({q: 1})))
    assert all(isinstance(value, ArrayOperator) for value in helpers)
    assert isinstance(array_kernel(), ArrayAlgebra)
    if HAS_SOLVER:
        assert type(chip.backend).__name__ == "QuTiPBackend"
    else:
        with pytest.raises(ImportError, match=r"quchip\[dynamics\]"):
            chip.backend
    np.testing.assert_allclose(np.asarray(q.lowering_operator()), np.diag(np.sqrt(np.arange(1.0, 4.0)), 1), atol=1e-15)


@pytest.mark.unit
def test_resolved_model_gives_the_same_kets_after_its_chip_is_gone() -> None:
    """dress() of a resolved model whose chip was collected returns kernel kets, as with the chip."""
    resolved = _pair()[0].resolve()
    gc.collect()
    assert isinstance(resolved.dress().eigenstates[0], ArrayOperator)


@pytest.mark.e2e
def test_elimination_of_the_bus_matches_its_reference() -> None:
    """eliminate() of a mediating resonator and freq() on its chip equal the saved reference of that reduction."""
    assert_matches(bus_elimination(), load_references()["bus_pair/eliminate"], "bus_pair/eliminate")


@pytest.mark.e2e
def test_resolve_of_twenty_transmons_stops_at_the_memory_guard() -> None:
    """chip.resolve() of twenty three-level transmons raises MemoryError for the product-space assembly."""
    qubits = [DuffingTransmon(freq=5.0 + 0.01 * i, anharmonicity=-0.25, levels=3, label=f"q{i}") for i in range(20)]
    couplings = [Capacitive(qubits[i], qubits[i + 1], g=0.01, label=f"g{i}") for i in range(19)]
    with pytest.raises(MemoryError, match="Product-space operator assembly at dimension 3486784401"):
        Chip(qubits, couplings).resolve()


@pytest.mark.unit
def test_interaction_callback_receives_the_kernel_and_gives_the_capacitive_model() -> None:
    """A callback built from tensor, dag, +, scalar * and @ runs on the kernel and equals Capacitive."""
    seen: list[tuple[str, str]] = []

    def interaction(device_a, device_b, algebra):
        a, b = device_a.lowering_operator(), device_b.lowering_operator()
        seen.append((type(algebra).__name__, type(a).__name__))
        quadrature_a, quadrature_b = algebra.dag(a) + (-1.0) * a, algebra.dag(b) + (-1.0) * b
        identity = device_b.identity()
        return (-1.0) * (algebra.tensor(quadrature_a, identity) @ algebra.tensor(device_a.identity(), quadrature_b))

    def resolved(coupling_of):
        q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
        r = Resonator(freq=7.0, levels=3, label="r")
        return Chip([q, r], [coupling_of(q, r)], approximation=Exact())

    custom = resolved(lambda q, r: Coupling(q, r, g=0.05, interaction=interaction, label="qr"))
    builtin = resolved(lambda q, r: Capacitive(q, r, g=0.05, label="qr"))
    matrix = np.asarray(custom.hamiltonian().matrix())
    assert seen and set(seen) == {("ArrayAlgebra", "ArrayOperator")}
    np.testing.assert_allclose(matrix, np.asarray(builtin.hamiltonian().matrix()), atol=1e-12)
    assert custom.freq("q") == pytest.approx(builtin.freq("q"), abs=1e-12)


@pytest.mark.unit
def test_operator_product_with_a_star_names_the_matrix_product() -> None:
    """A callback that writes a * b for two kernel operators gets a TypeError that names a @ b."""
    def interaction(device_a, device_b, algebra):
        a = device_a.lowering_operator()
        return algebra.tensor(algebra.dag(a) * a, device_b.identity())

    q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
    r = Resonator(freq=7.0, levels=3, label="r")
    chip = Chip([q, r], [Coupling(q, r, g=0.05, interaction=interaction, label="qr")])
    with pytest.raises(TypeError, match="Write a @ b for the matrix product"):
        chip.resolve()


class _Atom(DeviceModel):
    """A three-level device whose operators are matrices of a custom space."""

    freq: Scalar = parameter(positive=True)

    def local_space(self):
        lowering = np.asarray([[0.0, 1.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0]])
        return CustomSpace(3, {"I": np.eye(3), "energy": np.diag([0.0, 1.0, 1.9]), "dipole": lowering,
                               "excitation": np.diag([0.0, 1.0, 2.0])})

    def local_hamiltonian(self, op, p):
        return p.freq * op["energy"]

    def lowering_operator(self):
        return self.local_operator("dipole")

    def number_operator(self):
        return self.local_operator("excitation")


@pytest.mark.unit
def test_custom_device_model_resolves_on_the_kernel() -> None:
    """A device model with a custom space gives its matrix through chip.resolve() and its dressed frequency."""
    atom = _Atom(4.0, levels=3, label="atom")
    r = Resonator(freq=6.0, levels=3, label="r")

    def exchange(device_a, device_b, algebra):
        a, b = device_a.lowering_operator(), device_b.lowering_operator()
        return algebra.tensor(algebra.dag(a), b) + algebra.tensor(a, algebra.dag(b))

    chip = Chip([atom, r], [Coupling(atom, r, g=0.03, interaction=exchange, label="g")])
    matrix = np.asarray(chip.hamiltonian().matrix())
    b = np.diag(np.sqrt(np.arange(1.0, 3.0)), 1)
    dipole = np.asarray([[0.0, 1.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0]])
    expected = (np.kron(4.0 * np.diag([0.0, 1.0, 1.9]), np.eye(3)) + 6.0 * np.kron(np.eye(3), b.T @ b)
                + 0.03 * (np.kron(dipole.T, b) + np.kron(dipole, b.T)))
    np.testing.assert_allclose(matrix, expected, atol=1e-12)
    low, high = np.linalg.eigvalsh(expected[np.ix_([1, 3], [1, 3])])
    assert chip.freq(atom) == pytest.approx(low, abs=1e-12)
    assert chip.freq(r) == pytest.approx(high, abs=1e-12)


@pytest.mark.unit
def test_resolved_cascade_holds_the_exchange_with_its_sign() -> None:
    """chip.resolve() of a zero-phase cascade a to b holds <01|H|10> = -i sqrt(k_a k_b) / (4 pi) GHz."""
    a = Resonator(freq=5.0, levels=3, label="a")
    b = Resonator(freq=5.4, levels=3, label="b")
    network = PortNetwork(label="line")
    port_a = network.port("a_port", target=a, rate=0.04)
    port_b = network.port("b_port", target=b, rate=0.03)
    network.cascade(port_a, port_b)
    network.expose("feedline", input=port_a.input, output=port_b.output)
    resolved = Chip([a, b], port_network=network, approximation=Exact()).resolve(frame="lab")
    total = sum(np.asarray(term.operator.to_dense()) * term.coefficient for term in resolved.static_terms)
    element = total[1, 3] / (2 * np.pi)
    assert element == pytest.approx(-1j * np.sqrt(0.04 * 0.03) / (4 * np.pi), abs=1e-15)
    assert element == pytest.approx(-0.002756644477j, abs=1e-12)
    assert total[3, 1] == pytest.approx(np.conj(total[1, 3]), abs=1e-15)


@pytest.mark.unit
def test_dress_at_a_time_keeps_the_frame_and_the_time_of_the_resolved_model() -> None:
    """dress(at_time=t) of a driven model equals the eigenvalues of its Hamiltonian in its frame at that time."""
    chip, q, r = _pair()
    sequence = QuantumSequence(chip)
    sequence.schedule("xy", envelope=Gaussian(duration=10.0, sigmas=3.0, amplitude=0.2), freq=4.9)
    spectra = {}
    for frame in ("lab", {"q": 4.9, "r": 4.9}):
        resolved = sequence.resolve(frame=frame)
        assert resolved.dynamic_terms
        for time in (2.0, 5.0):
            dressed = resolved.dress(at_time=time)
            expected = np.linalg.eigvalsh(np.asarray(resolved.hamiltonian().matrix(t=time)))
            values = np.sort(np.asarray(list(dressed.dressed_eigenvalues.values()), dtype=float))
            np.testing.assert_allclose(values, expected, atol=1e-11)
            spectra[str(frame), time] = expected
    lab, rotating = spectra["lab", 5.0], spectra[str({"q": 4.9, "r": 4.9}), 5.0]
    # In the frame of the drive the spectrum follows the envelope, and it differs from the lab-frame one.
    assert np.max(np.abs(rotating - spectra[str({"q": 4.9, "r": 4.9}), 2.0])) > 1e-4
    assert np.max(np.abs(lab - rotating)) > 1.0
