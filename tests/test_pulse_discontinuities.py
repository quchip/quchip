"""Pulse edges and envelope steps stay sharp, and short pulses retain their area and
gradients, independently of output sampling."""

import numpy as np
import pytest

from quchip import Envelope, Scalar, parameter, qnp


class _SteppedEnvelope(Envelope):
    """Amplitude 1 before 10 ns and 0.5 from 10 ns on, with 10 ns listed as a feature time."""

    duration: Scalar = parameter(positive=True, unit="ns")

    def value(self, t):
        return 1.0 - 0.5 * (t >= 10.0) + 0j

    def sampling_times(self):
        return qnp.asarray([0.0, 10.0, self.duration])


class _MarkedSteppedEnvelope(_SteppedEnvelope):
    """The same shape, with the float64 neighbors of 10 ns also listed, as in #94."""

    def sampling_times(self):
        return qnp.asarray([0.0, np.nextafter(10.0, -np.inf), 10.0, np.nextafter(10.0, np.inf), self.duration])


def _problem(backend, amplitude=5.0, width=0.1, start=150.17):
    from quchip.engine.ir import (
        DynamicTerm,
        EngineResult,
        ResolvedSLH,
    )
    from quchip.algebra.canonical import CanonicalOperator
    from quchip.dynamics.problems import SolveProblem
    from quchip.declarative.signals import (
        Constant,
        ScalarModulation,
        Shift,
        Window,
    )
    operator = CanonicalOperator.from_dense(np.array([[0, 1], [1, 0]], dtype=complex),
                                           dims=(2,), basis="fock", subsystem_labels=("q",))
    signal = Shift(Window(Constant(amplitude), start=0.0, stop=width), delta_t=start)
    engine = EngineResult(slh=ResolvedSLH.from_terms(static_terms=(), collapse_terms=(), dynamic_terms=(
        DynamicTerm(operator=operator, time_dependence=ScalarModulation(signal), origin="drive"),
    )), dims=(2,), metadata={"max_step_ns": 0.025})
    options = {"rtol": 1e-9, "atol": 1e-11}
    from quchip.backend.dynamiqs import DynamiqsBackend

    if isinstance(backend, DynamiqsBackend):
        import dynamiqs as dq
        options = {"method": dq.method.Tsit5(rtol=1e-9, atol=1e-11)}
    return SolveProblem(chip=None, backend=backend, engine_result=engine,
                        initial_state=backend.basis(2, 0), tlist=np.array([0.0, 308.0]),
                        states="final", options=options)


@pytest.mark.parametrize("backend_name", ["qutip", "dynamiqs"])
def test_short_square_pulse_is_resolved_on_two_point_grid(backend_name):
    from quchip import Chip
    backend = Chip([], backend=backend_name).backend
    problem = _problem(backend)
    result = backend.solve_problem(problem)
    excited = abs(backend.to_array(result.final_state)[1, 0]) ** 2
    np.testing.assert_allclose(excited, np.sin(0.5) ** 2, atol=2e-7)
    np.testing.assert_array_equal(result.times, [0.0, 308.0])


def test_qutip_square_pulse_has_no_interpolation_area_outside_support():
    from quchip.backend.qutip import _envelope_coefficient
    from quchip.declarative.signals import Constant, Shift, Window

    start, width = 150.17, 0.1
    signal = Shift(Window(Constant(1.0), start=0.0, stop=width), delta_t=start)
    coefficient = _envelope_coefficient(signal, [0.0, 308.0])
    assert abs(coefficient(start - 0.01)) < 1e-12
    assert abs(coefficient(start + width + 0.01)) < 1e-12
    times = np.linspace(start, start + width, 1001)
    area = np.trapezoid([coefficient(time).real for time in times], times)
    assert area == pytest.approx(width, abs=1e-4)


@pytest.mark.unit
@pytest.mark.parametrize(("envelope_type", "start", "delay"), [
    (_SteppedEnvelope, 2.3, 0.0), (_MarkedSteppedEnvelope, 37.3, 0.0), (_SteppedEnvelope, 0.0, -9.0),
])
def test_qutip_coefficient_keeps_pulse_edges_and_a_listed_step_sharp(envelope_type, start, delay):
    """The QuTiP coefficient equals the signal within 1 fs of the pulse edges and the listed step."""
    from quchip.backend.qutip import _envelope_coefficient
    from quchip.declarative.signals import EnvelopeRef, Shift, Window, evaluate_signal_program

    # At a 2.3 ns start, the adjacent float below the shifted step maps back onto the step.
    # At a 37.3 ns start, the listed neighbors of the step merge with it in absolute time.
    # A -9 ns line delay moves the step to 1 ns, but the pulse's local clock still reads 10 ns.
    # The float32 duration ends the pulse at a float32 sum. _SteppedEnvelope then lists float32 times.
    envelope = envelope_type(duration=np.float32(20.0))
    signal = Shift(Shift(Window(EnvelopeRef(envelope), 0.0, envelope.duration), start), delay)
    coefficient = _envelope_coefficient(signal, [start + delay - 1.0, start + delay + 21.0])
    times = start + delay + np.add.outer([0.0, 10.0, 20.0], np.linspace(-1e-6, 1e-6, 21)).ravel()
    np.testing.assert_allclose([coefficient(t) for t in times], evaluate_signal_program(signal, times),
                               rtol=0, atol=1e-12)


@pytest.mark.unit
def test_qutip_coefficient_of_a_pulse_at_zero_builds_from_negative_time_without_warnings():
    """A pulse edge at t = 0 stays sharp on a grid from -1 ns, and the coefficient builds without a RuntimeWarning."""
    import warnings

    from quchip.backend.qutip import _envelope_coefficient
    from quchip.declarative.signals import Constant, Window

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        coefficient = _envelope_coefficient(Window(Constant(1.0), start=0.0, stop=10.0), [-1.0, 10.0])
    assert coefficient(-1e-6) == pytest.approx(0.0, abs=1e-12)
    assert coefficient(1e-6) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.unit
def test_jax_pulse_signal_matches_numpy_and_its_gradients_match_central_differences():
    """A phased, shifted Gaussian pulse on carriers evaluates in JAX as in NumPy, with gradients from differences."""
    import jax
    import jax.numpy as jnp
    from quchip import Gaussian
    from quchip.declarative.signals import (
        Add,
        Carrier,
        EnvelopeRef,
        Multiply,
        PolarScale,
        Shift,
        Window,
        evaluate_signal_program,
    )
    times = np.linspace(-1.0, 30.0, 311)  # Window edges are not differentiated, and no sample sits on one.

    def values(params, xp=jnp):
        amplitude, theta, start, freq = params
        shape = EnvelopeRef(Gaussian(duration=20.0, sigmas=3.0, amplitude=amplitude))
        pulse = PolarScale(Shift(Window(Multiply((shape, Carrier(freq))), 0.0, 20.0), start), 0.8, theta)
        delayed = Shift(Shift(Window(shape, 0.0, 20.0), start), 0.3)
        return evaluate_signal_program(Add((Multiply((pulse, Carrier(freq, sign=1))), delayed)), times, xp=xp)

    def power(params):
        return jnp.sum(jnp.abs(values(params)) ** 2)

    params = np.array([0.05, 0.37, 1.25, 2.1])
    np.testing.assert_allclose(jax.jit(values)(params), values(params, np), rtol=0, atol=1e-15)
    differences = [(power(params + step) - power(params - step)) / 2e-6 for step in np.eye(4) * 1e-6]
    np.testing.assert_allclose(jax.jit(jax.grad(power))(params), differences, rtol=1e-6)


@pytest.mark.validation
def test_native_batch_can_mix_absent_and_dense_static_terms():
    from dataclasses import replace
    from quchip.backend.dynamiqs import DynamiqsBackend
    from quchip.engine.ir import ResolvedSLH, StaticTerm
    from quchip.algebra.canonical import CanonicalOperator
    from quchip.dynamics.problems import SolveBatch

    backend = DynamiqsBackend()
    first = _problem(backend)
    detuning = 0.3
    operator = CanonicalOperator.from_dense(np.diag([0.0, detuning]).astype(complex),
                                           dims=(2,), basis="fock", subsystem_labels=("q",))
    second = replace(first, engine_result=replace(first.engine_result, slh=ResolvedSLH.from_terms(
        static_terms=(StaticTerm(operator=operator, coefficient=1.0),),
        dynamic_terms=first.engine_result.dynamic_terms, collapse_terms=(),
    )))
    results = backend.solve_batch(SolveBatch(chip=None, problems=(first, second)), progress=False)
    population = [abs(backend.to_array(result.final_state)[1, 0]) ** 2 for result in results]
    omega = np.sqrt(25 + (detuning / 2) ** 2)
    np.testing.assert_allclose(population, [np.sin(0.5) ** 2, 25 / omega**2 * np.sin(0.1 * omega)**2],
                               atol=2e-7)
