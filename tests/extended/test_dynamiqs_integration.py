"""Cross-backend Dynamiqs integration coverage for supported systems."""

from __future__ import annotations

from quchip.approximations import RWA

import numpy as np
import numpy.testing as npt
import pytest

pytestmark = pytest.mark.optional_backend

dynamiqs = pytest.importorskip("dynamiqs")
jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from quchip import (  # noqa: E402
    Capacitive,
    ChargeDrive,
    Chip,
    ControlEquipment,
    DuffingTransmon,
    Gaussian,
    QuantumSequence,
)
from quchip.backend import reset_default_backend, set_default_backend  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_default_backend():
    """Keep backend selection explicit per scenario."""
    reset_default_backend()
    yield
    reset_default_backend()


def _set_backend(backend_name: str) -> None:
    set_default_backend(backend_name)


def test_concrete_build_ships_no_dead_zero_structure_to_dynamiqs() -> None:
    """A concretely-built coupled chip emits no zero dynamic terms and a pruned static term."""
    # Regression for the overhead-ladder warm-solve gap (benchmarks/overhead, 2026-07-04):
    # SparseDIA payloads carried structurally-zero counter-rotating band terms and the
    # coupling fold's exactly-cancelled diagonals stored as explicit zeros on H0, both
    # integrated by dynamiqs on every step.
    _set_backend("dynamiqs")
    q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
    q1 = DuffingTransmon(freq=5.1, anharmonicity=-0.25, levels=3, label="q1")
    drive = ChargeDrive(target=q0, label="d0")
    chip = Chip(
        devices=[q0, q1],
        couplings=[Capacitive(q0, q1, g=0.01)],
        control_equipment=ControlEquipment(lines=[drive]),
        frame={q0: 5.0, q1: 5.1},
        approximation=RWA(),
    )
    sequence = QuantumSequence(chip)
    sequence.schedule(drive, envelope=Gaussian(duration=20.0, amplitude=0.02, sigmas=3), freq=5.0)
    problem = sequence.build_problem(
        tlist=np.linspace(0.0, 20.0, 41),
        initial_state=chip.bare_state(q0=0, q1=0),
    )
    description = problem.engine_result

    # RWA exchange bands (±1, ∓1) on one coupling + two drive bands — no zero operators.
    assert len(description.dynamic_terms) == 4
    for term in description.dynamic_terms:
        values = np.asarray(term.operator.values)
        assert np.abs(values).max() > 0.0, f"structurally-zero {term.origin} term shipped to the solver"

    # The coupling fold cancels the lab-frame interaction out of H₀ exactly;
    # its offsets must be pruned so only the diagonal (offset 0) remains.
    static = problem.backend.from_canonical_operator(description.static_terms[0].operator)
    assert type(static.data).__name__ == "SparseDIADataArray"
    assert tuple(int(x) for x in np.asarray(static.data.offsets)) == (0,)


def test_dropped_term_audit_survives_traced_coupling() -> None:
    """A jit-traced coupling g flows into the audit raw; the summary never concretizes it."""
    # DroppedTerm amplitude/frequency fields hold raw (possibly traced) GHz values by
    # contract, since chip parameters legitimately arrive as tracers on this backend.
    from quchip.engine.frames import resolve_frame
    from quchip.engine.assembly import build_engine_result

    seen: dict[str, str] = {}

    def build(g):
        q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
        q1 = DuffingTransmon(freq=5.1, anharmonicity=-0.25, levels=3, label="q1")
        chip = Chip(
            [q0, q1],
            couplings=[Capacitive(q0, q1, g=g, label="cap01")],
            frame={q0: 5.0, q1: 5.1},
            approximation=RWA(),
            backend="dynamiqs",
        )
        description = build_engine_result(chip, [], resolved_frame=resolve_frame(chip, chip.frame))
        seen["summary"] = description.dropped_terms_summary()
        # band_weights is static structure, so selecting the populated ab
        # band is trace-safe; its amplitude (the selected entry, g·√2·√2)
        # stays a raw tracer.
        record = next(dt for dt in description.dropped_terms if dt.band_weights == (1, 1))
        return record.amplitude * 2.0

    out = jax.jit(build)(jnp.asarray(0.01))
    assert "amp traced" in seen["summary"]
    assert "detuning traced" in seen["summary"]  # the maximizing entry depends on the traced coupling
    npt.assert_allclose(np.asarray(out), 0.04)  # 2 × the band's 2g max element


def test_low_rank_master_equation_matches_the_default_method() -> None:
    """LowRank at full rank reproduces the default master-equation solve, alone and in a batch."""
    qubit = DuffingTransmon(freq=5.0, anharmonicity=-0.3, levels=3, label="q", T1=2000.0, T2=1500.0)
    drive = ChargeDrive(target=qubit, label="drive")
    chip = Chip(devices=[qubit], control_equipment=ControlEquipment(lines=[drive]), frame="rotating",
                approximation=RWA(), backend="dynamiqs")
    sequence = QuantumSequence(chip)
    pulse = sequence.charge(qubit, envelope=Gaussian(duration=40.0, amplitude=0.029, sigmas=3), freq=qubit.freq)
    times = np.linspace(0.0, 40.0, 5)
    # The PRNG key of LowRank is an array, which the compiled solve receives as an argument.
    method = dynamiqs.method.LowRank(rank=3, ode_method=dynamiqs.method.Dopri8(rtol=1e-9, atol=1e-11),
                                     key=jax.random.PRNGKey(0))

    reference = [sequence.with_params({"pulse.0.amplitude": amplitude}).simulate(
        tlist=times, initial_state={"q": 0}).population("q", level=1) for amplitude in (0.02, 0.029)]
    single = sequence.simulate(tlist=times, initial_state={"q": 0}, options={"method": method})
    npt.assert_allclose(single.population("q", level=1), reference[1], rtol=0, atol=1e-8)

    batch = sequence.simulate_batch(pulse.vary("amplitude", [0.02, 0.029]), tlist=times, initial_state={"q": 0},
                                    options={"method": method}, progress=False)
    npt.assert_allclose(batch.population("q", level=1, reduce="last"), [p[-1] for p in reference], rtol=0, atol=1e-8)
