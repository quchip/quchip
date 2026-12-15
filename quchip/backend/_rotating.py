"""Transport the first variation of an unresolved local energy pair in a rotating frame.

A separate derivative calculation leaves the ordinary trajectory, integration
method, observables and storage policy intact. Each source C is zero in value.
Its upper entry has angular frequency w and its adjoint has frequency −w.
"""

from __future__ import annotations

import operator
from typing import Any

import dynamiqs as dq
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as linalg
import jax.tree_util as jtu

from quchip.declarative.signals import Add, Carrier, signal_children
from quchip.utils.memory import dense_bytes, require_memory


def _bands(operators, frequencies):
    for op, w in zip(operators, frequencies, strict=True):
        yield op, w
        yield op.dag(), -w


def _constant_response(kind, directions, args, result):
    """Integrate the forced tangent of a constant generator by the exponential Fréchet derivative."""
    frequencies, h, jumps, state, times, observables = args
    master = kind.startswith("me")
    d = h.shape[-1]
    n = d**2 if master else d
    a = dq.slindbladian(h, list(jumps)).to_jax() if master else -1j * h.to_jax()
    zero = jnp.zeros_like(a)
    identity = jnp.eye(n)
    operators = jnp.stack([op.to_jax() for op in directions])

    def transition(t):
        # The upper block integrates exp(A(t-s)) B exp(As) exp(i w s).
        # Differentiating at a block diagonal matrix keeps the rule linear
        # in B, including when transposed by reverse-mode AD.
        dt = t - times[0]

        def contribution(matrix, w):
            if master:
                matrix = jnp.kron(jnp.eye(d), matrix) - jnp.kron(matrix.T, jnp.eye(d))
            b = -1j * matrix
            base = jnp.block([[a, zero], [zero, a + 1j * w * identity]])
            direction = jnp.block([[zero, b], [zero, zero]])
            derivative = linalg.expm_frechet(dt * base, dt * direction, compute_expm=False)
            return jnp.exp(1j * w * times[0]) * derivative[:n, n:]

        @jax.checkpoint
        def step(total, item):
            w, matrix = item
            return total + contribution(matrix, w) + contribution(matrix.conj().T, -w), None

        return jax.lax.scan(step, zero, (jnp.stack(frequencies), operators))[0]

    if kind not in ("sesolve", "mesolve"):
        delta = transition(times[-1])
        return delta if state is None else delta @ state
    initial = dq.vectorize(state.todm()).to_jax() if master else state.to_jax()

    def apply(op, vector):
        return (op @ dq.asqarray(vector, dims=op.dims)).to_jax()

    def sample(t):
        change = transition(t) @ initial
        if master:
            change = change.reshape(d, d).T
        if not observables:
            return change, None
        if master:
            changes = [jnp.trace(apply(op, change)) for op in observables]
        else:
            y = linalg.expm((t - times[0]) * a) @ initial
            changes = [jnp.vdot(y, apply(op, change)) + jnp.vdot(change, apply(op, y)) for op in observables]
        return change, jnp.stack(changes)

    if result[0].shape[0] == 1:
        last, _ = sample(times[-1])
        if master and result[0].shape[-1] == 1:
            # dynamiqs can return the final density matrix vectorized
            # when the user requests no history.
            last = last.T.reshape(result[0].shape)
        values = jax.lax.map(jax.checkpoint(lambda t: sample(t)[1]), times) if observables else None
        history = last.reshape(result[0].shape)
    else:
        history, values = jax.lax.map(jax.checkpoint(sample), times)
    return history, None if values is None else values.T


def _carrier_rate(signal: Any) -> Any:
    """Track explicit carrier phases. An arbitrary callable envelope has no known bandwidth."""
    if isinstance(signal, Carrier):
        return jnp.abs(signal.freq)
    rates = [_carrier_rate(child) for child in signal_children(signal)]
    return jnp.max(jnp.stack(rates)) if rates and isinstance(signal, Add) else sum(rates)


def _clock_response(backend, kind, operators, args, options, active):
    """Resolve the frame phase even when the adaptive error estimator sees a stationary unperturbed state."""
    from quchip.backend.dynamiqs import _dia_qarray

    frequencies, static, coeffs, dynamic, signals, jumps, state, times, observables = args
    master = kind.startswith("me")
    d = static[0].shape[-1]
    extra = 2 if master else 1
    n = d + extra

    def pad(op, speed=None):
        if op.layout is dq.dia:
            offsets = tuple(op.data.offsets)
            diags = jnp.pad(op.data.diags, ((0, 0), (0, extra)))
            if speed is not None:
                if 0 not in offsets:
                    offsets = (0, *offsets)
                    diags = jnp.pad(diags, ((1, 0), (0, 0)))
                diags = diags.at[offsets.index(0), -1].set(speed)
            return _dia_qarray((n,), offsets, diags)
        matrix = jnp.pad(op.to_jax(), ((0, extra), (0, extra)))
        return dq.asqarray(matrix if speed is None else matrix.at[-1, -1].set(speed))

    def magnitudes(op):
        return jnp.abs(op.data.diags if op.layout is dq.dia else op.to_jax())

    rates = [jnp.abs(w) for w in frequencies] + [_carrier_rate(signal) for signal in signals]
    base = jnp.max(jnp.stack(rates)) + 2 * sum((magnitudes(jump)**2).sum() for jump in jumps)
    bands, carriers = zip(*_bands(operators, frequencies), strict=True)
    physical = backend._assemble_modulated_rhs(
        static, coeffs, (*dynamic, *bands), (*signals, *(Carrier(freq=w, sign=1) for w in carriers))
    )

    def with_clock(t):
        # A column-sum bound covers transitions faster than the frame
        # rate. A dissipator contributes at most 2‖L‖². These bounds apply
        # at the solver stages, with the original signal discontinuities.
        # vmap may run both arms of cond. An inactive point must not
        # spend its integration budget following a spectator oscillator.
        op = physical(t) * active
        speed = base * active + (2 if master else 1) * magnitudes(op).sum(axis=0).max()
        return pad(op, jax.lax.stop_gradient(speed))

    h = dq.timecallable(with_clock, discontinuity_ts=physical.discontinuity_ts)
    loss = [pad(jump * active) for jump in jumps]

    def evolve(vector):
        # An independent oscillating component controls the same adaptive
        # steps as the physical block. Project it out before returning.
        if master:
            initial = jnp.pad(vector, ((0, extra), (0, extra))).at[d:, d:].set(.5) / 2
            native = dq.mesolve(h, loss, dq.asqarray(initial), times, **kwargs)
        else:
            initial = jnp.pad(vector, ((0, extra), (0, 0))).at[-1, 0].set(1.) / jnp.sqrt(2.)
            native = dq.sesolve(h, dq.asqarray(initial), times, **kwargs)
        history = native.states.to_jax()[..., :d, :d] * (2 if master else jnp.sqrt(2.))
        return history, None if native.expects is None else 2 * native.expects

    kwargs = dict(options, exp_ops=[pad(op) for op in observables] if observables else None)
    if kind in ("sesolve", "mesolve"):
        return evolve((state.todm() if master else state).to_jax())
    if state is not None:
        def column(vector):
            y = evolve(vector.reshape(d, d).T if master else vector[:, None])[0][-1]
            return y.T.reshape(-1)
        return jax.vmap(column, in_axes=1, out_axes=1)(state)
    if master:
        u = dq.mepropagator(h, loss, times, **options).final_propagator.to_jax()
        indices = (jnp.arange(d)[:, None] * n + jnp.arange(d)).reshape(-1)
        return u[indices[:, None], indices]
    return dq.sepropagator(h, times, **options).final_propagator.to_jax()[:d, :d]


def prepare(backend: Any, kind: str, changes: Any, data: Any, options: dict[str, Any]) -> tuple[Any, Any]:
    """Remove the static tangent of the moving bands and replace it by their time-dependent response."""
    sources, frequencies, _ = changes
    static, coeffs, dynamic, signals, *rest = data
    bands, rates = zip(*_bands(sources, frequencies), strict=True)
    static = (*static, *bands)
    coeffs = (*coeffs, *([-1.] * len(bands)))
    method = options["method"]
    if isinstance(method, dq.method.LowRank) or getattr(method, "dt", None) is not None:
        # A fixed step sees the phases at its own stages. Low-rank
        # evolutions must keep their physical rank and factor shapes.
        rhs = backend._assemble_modulated_rhs(
            static, coeffs, (*dynamic, *bands), (*signals, *(Carrier(freq=w, sign=1) for w in rates))
        )
        return rhs, lambda result: result
    rhs = backend._assemble_modulated_rhs(static, coeffs, dynamic, signals)
    args = (rhs, *rest) if isinstance(method, dq.method.Expm) else (static, coeffs, dynamic, signals, *rest)
    return rhs, lambda result: _transport(backend, result, kind, changes, args, options)


def _memory_guard(kind: str, sources: Any, active: Any, expm: bool) -> Any:
    """Avoid tracing the extra dense workspace if it cannot fit. Only an active point then fails."""
    d = sources[0].shape[-1]
    if expm:
        # Block input and direction, matrix powers, Padé polynomials,
        # LU factors and products, plus the d×d source matrices.
        n = d**2 if kind.startswith("me") else d
        size = dense_bytes(2 * n, 2 * n, copies=24) + dense_bytes(d, d, copies=len(sources))
        task = "Rotating-frame derivative of a matrix exponential"
    elif kind == "mepropagator":
        size = dense_bytes((d + 2)**2, (d + 2)**2, copies=3)
        task = "Rotating-frame derivative of a propagator superoperator"
    else:
        return None
    try:
        require_memory(size, task=task, remedy="Reduce the dimension or solve in the lab frame.")
    except MemoryError as exc:
        # Keep the check in the tangent even when grad discards the value.
        return eqx.error_if(jnp.where(active, jnp.nan, 1.), active, str(exc))
    return None


def _transport(backend: Any, result: Any, kind: str, changes: Any, data: Any, options: dict[str, Any]) -> Any:
    """Add the missing response to a native solve or propagator, leaving all primal values unchanged."""
    sources, frequencies, active = changes
    args = (frequencies, *data)
    expm = isinstance(options["method"], dq.method.Expm)
    outputs = (result.states.to_jax(), result.expects) if kind in ("sesolve", "mesolve") else result

    gradient = options.get("gradient")
    if expm or (gradient is not None and not isinstance(gradient, dq.gradient.BackwardCheckpointed)):
        @jax.custom_jvp
        def corrected(y, src, args, active):
            return y

        @corrected.defjvp
        def add_tangent(primals, tangents):
            y, src, args, active = primals
            dy, ds, dargs, _ = tangents
            scale = _memory_guard(kind, src, active, expm)
            if scale is not None:
                return y, jtu.tree_map(lambda tangent: scale * tangent, dy)

            def response(_):
                if expm:
                    return jtu.tree_map(operator.add, dy, _constant_response(kind, ds, args, y))
                return jax.jvp(lambda s, a: _clock_response(backend, kind, s, a, options, active),
                               (src, args), (ds, dargs))[1]

            return y, jax.lax.cond(active, response, lambda _: dy, None)
        updated = corrected(outputs, sources, args, active)
    else:
        # The native checkpointed adjoint supports reverse differentiation only.
        @jax.custom_vjp
        def reverse(y, src, args, active):
            return y

        def backward(residual, cotangent):
            src, args, active = residual
            scale = _memory_guard(kind, src, active, expm)
            if scale is not None:
                return jtu.tree_map(lambda value: scale * value, cotangent), None, None, None

            def zero(x):
                dtype = jnp.asarray(x).dtype
                return jnp.zeros_like(x, dtype=dtype if jnp.issubdtype(dtype, jnp.inexact) else jax.dtypes.float0)

            def response(_):
                # Recompute the whole variation on the resolved steps. The
                # adjoint on a stationary primal can be unstable even for
                # terms whose sum would vanish in exact arithmetic.
                _, pull = jax.vjp(lambda s, a: _clock_response(backend, kind, s, a, options, active), src, args)
                return jtu.tree_map(zero, cotangent), *pull(cotangent), None

            return jax.lax.cond(active, response,
                                lambda _: (cotangent, jtu.tree_map(zero, src), jtu.tree_map(zero, args), None), None)

        reverse.defvjp(lambda y, src, args, active: (y, (src, args, active)), backward)
        updated = reverse(outputs, sources, args, active)

    if kind not in ("sesolve", "mesolve"):
        return updated
    states, expects = updated
    result = eqx.tree_at(lambda r: r.states.to_jax(), result, states)
    if expects is not None:
        result = eqx.tree_at(lambda r: r.expects, result, expects)
    return result
