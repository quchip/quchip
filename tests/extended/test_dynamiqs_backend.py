"""Dynamiqs backend behavior and solver coverage."""

from __future__ import annotations


import numpy as np
import numpy.testing as npt
import pytest

pytestmark = pytest.mark.optional_backend

dynamiqs = pytest.importorskip("dynamiqs")
jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from quchip.backend.dynamiqs import DynamiqsBackend  # noqa: E402
from quchip.backend.protocol import Backend  # noqa: E402
from quchip.chip.chip import Chip  # noqa: E402
from quchip.devices.transmon.duffing import DuffingTransmon  # noqa: E402
from quchip.control import ChargeDrive  # noqa: E402
from quchip.control.sequence import QuantumSequence  # noqa: E402
from quchip.control.envelopes import Square  # noqa: E402
from quchip.engine.ir import (  # noqa: E402
    DynamicTerm,
    EngineResult,
    ResolvedSLH,
)
from quchip.algebra.canonical import CanonicalOperator  # noqa: E402
from quchip.algebra.array import array_kernel  # noqa: E402
from quchip.declarative.signals import Constant, ScalarModulation, Window  # noqa: E402


@pytest.fixture
def backend() -> DynamiqsBackend:
    """Return a fresh dynamiqs backend instance."""
    return DynamiqsBackend()


@pytest.mark.unit
def test_dynamiqs_backend_enables_float64(backend: DynamiqsBackend) -> None:
    """Dynamiqs backend forces JAX float64 mode for physics accuracy."""
    assert jax.config.read("jax_enable_x64") is True
    assert backend.array_module is jnp


@pytest.mark.unit
def test_dynamiqs_reads_a_traced_kernel_ket(backend: DynamiqsBackend) -> None:
    """Reading a kernel ket as a JAX array preserves its complex amplitudes and derivatives."""
    def weight(g):
        ket = array_kernel().from_array(jnp.array([[1.], [1j * g]]), dims=[[2], [1]])
        return backend.to_array(ket)[1, 0].imag ** 2

    # The dyadic input and its square are exactly representable.
    npt.assert_array_equal(jax.jit(jax.value_and_grad(weight))(.125), (.015625, .25))


@pytest.mark.unit
@pytest.mark.parametrize("full", [False, True])
def test_csr_conversion_keeps_sparse_support_even_when_diagonal_padding_costs_more(
    backend: DynamiqsBackend, full: bool,
) -> None:
    """Both inputs span all seven diagonals. Only the second stores every coordinate."""
    if full:
        indices = np.tile(np.arange(4), 4)
        indptr = np.arange(0, 17, 4)
        expected = np.arange(1, 17).reshape(4, 4)
    else:
        indices = np.array([0, 1, 2, 3, 0, 0, 0])
        indptr = np.array([0, 4, 5, 6, 7])
        expected = np.array([[1, 2, 3, 4], [5, 0, 0, 0], [6, 0, 0, 0], [7, 0, 0, 0]])

    def convert(values):
        canonical = CanonicalOperator.from_csr(
            values, indices, indptr, shape=(4, 4), dims=(4,), subsystem_labels=("q",),
        )
        return backend.from_canonical_operator(canonical)

    values = np.arange(1, len(indices) + 1, dtype=complex)
    for rebuilt in (convert(values), jax.jit(convert)(values)):
        if full:
            assert rebuilt.layout == dynamiqs.dense
        else:
            assert rebuilt.layout == dynamiqs.dia
            assert tuple(rebuilt.data.offsets) == tuple(range(-3, 4))
        npt.assert_array_equal(backend.to_array(rebuilt), expected)


@pytest.mark.unit
def test_prepare_windowed_scalar_modulation_supports_traced_stop_time() -> None:
    """A windowed scalar modulation's traced stop time works under jax.jit and evaluates within the window."""
    backend = DynamiqsBackend()
    op = CanonicalOperator.from_dense(
        np.eye(2, dtype=complex),
        dims=(2,),
        subsystem_labels=("q",),
    )

    @jax.jit
    def sample_rhs(stop):
        desc = EngineResult(
            slh=ResolvedSLH.from_terms(
                static_terms=(),
                dynamic_terms=(
                    DynamicTerm(
                        operator=op,
                        time_dependence=ScalarModulation(
                            signal=Window(
                                child=Constant(1.0 + 0.0j),
                                start=0.0,
                                stop=stop,
                            )
                        ),
                        origin="drive",
                    ),
                ),
                collapse_terms=(),
            ),
            dims=(2,),
            metadata={},
        )
        prepared = backend.prepare_hamiltonian(desc, np.linspace(0.0, 1.0, 5))
        return backend.to_array(prepared.rhs(0.5))

    sample = np.asarray(sample_rhs(jnp.asarray(1.0)))
    npt.assert_allclose(sample, np.eye(2, dtype=complex), atol=1e-12)


@pytest.mark.unit
def test_propagator_passes_the_arrays_of_a_method_to_dynamiqs(backend: DynamiqsBackend) -> None:
    """A method that holds arrays, here LowRank with its PRNG key, reaches dynamiqs and does not break the cache key."""
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3, label="q")
    chip = Chip(devices=[qubit], frame="rotating", backend=backend)
    chip.wire(ChargeDrive(target=qubit, label="d"))
    sequence = QuantumSequence(chip)
    sequence.charge(qubit, envelope=Square(duration=20.0, amplitude=0.02), freq=5.0)
    with pytest.raises(TypeError, match="LowRank"):
        sequence.propagator(options={"method": dynamiqs.method.LowRank(2, key=jax.random.PRNGKey(0))})


# ---------------------------------------------------------------------------
# Cached jitted ``solve_problem`` (the dynamiqs single-solve artifact cache):
# parity vs the un-jitted protocol-default path, grad/vmap traceability, and
# adversarial cache-correctness (no structural collision, no stale-value reuse).


def _r5_problem(chip, qubit, amp, tlist):
    seq = QuantumSequence(chip)
    seq.charge(qubit, envelope=Square(duration=40.0, amplitude=jnp.asarray(amp)), freq=5.0)
    return seq.build_problem(tlist=tlist, initial_state=chip.state(q=0), e_ops=chip.e_ops(q="n"),
                             states="final")


@pytest.mark.validation
def test_cached_jit_solve_no_stale_value_reuse() -> None:
    """Same structure with different traced values shares one compiled artifact but binds its own physics."""
    backend = DynamiqsBackend()
    tlist = np.linspace(0.0, 40.0, 5)
    cache = backend._get_jit_solve_cache()
    cache.clear()

    def problem_for(amp):
        qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.30, levels=3, label="q")
        drive = ChargeDrive(target=qubit, label="d")
        chip = Chip(devices=[qubit], frame="rotating", backend=backend, label="cv")
        chip.wire(drive)
        return _r5_problem(chip, qubit, amp, tlist)

    p_lo, p_hi = problem_for(0.02), problem_for(0.08)
    r_lo, r_hi = backend.solve_problem(p_lo), backend.solve_problem(p_hi)

    # identical structure -> a single shared compiled artifact
    assert len(cache) == 1
    # yet each matches its OWN uncached reference (the reused artifact binds the
    # fresh operators, not a stale closure)
    for p, r in ((p_lo, r_lo), (p_hi, r_hi)):
        ru = Backend.solve_problem(backend, p)
        assert float(np.max(np.abs(np.asarray(r.expect[0]) - np.asarray(ru.expect[0])))) < 1e-9
    # ... and the two genuinely differ (proves it did not silently return one)
    assert float(np.max(np.abs(np.asarray(r_lo.expect[0]) - np.asarray(r_hi.expect[0])))) > 1e-3

    # Propagators of one structure also share one compiled solve, and each matches a direct dynamiqs solve.
    u_lo, u_hi = (np.asarray(backend.solve_propagator(p)) for p in (p_lo, p_hi))
    (solve,) = (value for key, value in cache.items() if key[0] == "propagator")
    assert solve._cache_size() == 1
    for p, u in ((p_lo, u_lo), (p_hi, u_hi)):
        prepared = backend.prepare_hamiltonian(p.engine_result)
        times, _, _, options, _ = backend._resolve_solve_config(p, prepared)
        direct = dynamiqs.sepropagator(prepared.rhs, times, save_propagators=False, progress_meter=False,
                                       method=backend._method_from_dict(options))
        npt.assert_allclose(u, np.asarray(direct.final_propagator.to_jax()), rtol=0, atol=1e-12)
    assert float(np.max(np.abs(u_lo - u_hi))) > 1e-3
