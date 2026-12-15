"""Validate numerical outcomes at the Dynamiqs integration boundary.

Dynamiqs discards this status after integration. Keep the adapter local:
native integrators still own equations, saving, controllers and adjoints.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from typing import Any

import diffrax as dx
import dynamiqs as dq
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from quchip.backend.containers import BatchSolveError
from quchip.utils.jax_utils import contains_tracer


def solve_with_status(H: Any, jumps: list[Any], state: Any, times: Any,
                      observables: Any, *, solver: str, method: Any, gradient: Any = None,
                      shared_steps: bool = False, **options: Any) -> tuple[Any, Any]:
    """Run one native integration, retaining status for Diffrax-backed methods.

    ``options`` are the native solver keyword arguments (``save_states``, ...).
    """
    ordinary = (dq.method.Euler, dq.method.Dopri5, dq.method.Dopri8,
                dq.method.Tsit5, dq.method.Kvaerno3, dq.method.Kvaerno5)
    rouchon = (dq.method.Rouchon1, dq.method.Rouchon2, dq.method.Rouchon3)
    if type(method) not in ordinary + (rouchon if solver == "mesolve" else ()):
        kwargs = dict(exp_ops=observables, method=method, gradient=gradient, **options)
        result = (dq.mesolve(H, jumps, state, times, **kwargs) if solver == "mesolve"
                  else dq.sesolve(H, state, times, **kwargs))
        return result, finite_status(result)

    try:
        from dynamiqs._checks import check_times
        from dynamiqs.integrators.apis.mesolve import _check_mesolve_args
        from dynamiqs.integrators.apis.sesolve import _check_sesolve_args
        from dynamiqs.integrators.core import diffrax_integrator, rouchon_integrator
        module = rouchon_integrator if type(method) in rouchon else diffrax_integrator
        constructor = getattr(module, f"{solver}_{type(method).__name__.lower()}_integrator_constructor")
        prepare_save = diffrax_integrator._saveat
        convert_progress = diffrax_integrator.progress_meter_to_diffrax
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("Native batch status requires a compatible dynamiqs integrator interface.") from exc

    H = H if isinstance(H, dq.TimeQArray) else dq.constant(H)
    observables = observables or None
    extra = {}
    if solver == "mesolve":
        jumps = [dq.constant(jump) for jump in jumps]
        _check_mesolve_args(H, jumps, state, observables)
        extra["Ls"] = jumps
    else:
        _check_sesolve_args(H, state, observables)
        extra["result_class"] = dq.SESolveResult  # master-equation constructors bind their own
    method.assert_supports_gradient(gradient)
    integrator = constructor(
        H=H, y0=state, ts=check_times(times, "tsave"), Es=observables,
        method=method, gradient=gradient, options=dq.Options(**options).initialise(), **extra,
    )
    terms, controller, save = integrator.terms, integrator.stepsize_controller, integrator.save
    if shared_steps:
        # Map only the action of H(t) across kets. The adaptive loop and its stage times
        # are shared. Keep the native PID scaling and the clip controller at pulse edges.
        terms = dx.ODETerm(jax.vmap(terms.vf, in_axes=(None, 0, None)))
        norm = jax.vmap(controller.controller.norm)
        controller = eqx.tree_at(lambda c: c.controller.norm, controller, lambda error: jnp.max(norm(error)))
        save = jax.vmap(save, in_axes=(None, 0))

    # dynamiqs passes time to save callbacks and restores native trees from its
    # device-specific buffers. Keep preparation and restoration paired.
    saveat, restore = prepare_save(integrator.ts, save, integrator.y0)
    progress_meter = convert_progress(integrator.options.progress_meter)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # Native complex-integration warning policy.
        solution = dx.diffeqsolve(
            terms, integrator.diffrax_solver,
            t0=integrator.t0, t1=integrator.t1, dt0=integrator.dt0, y0=integrator.y0,
            saveat=saveat, stepsize_controller=controller,
            adjoint=integrator.adjoint, max_steps=integrator.max_steps,
            progress_meter=progress_meter, throw=False,
        )

    def finish(saved: Any, last: Any) -> tuple[Any, Any]:
        data = integrator.postprocess_saved(saved, last)
        return integrator.result(data, infos=integrator.infos(solution.stats)), solution.result

    if shared_steps:
        # Diffrax saves time first, whereas dynamiqs returns the batch axis first.
        return jax.vmap(finish, in_axes=(1, 1), out_axes=(dq.SESolveResult.out_axes(), 0))(*restore(solution.ys))
    return finish(*restore(solution.ys))


def solve_ket_batch(solve: Callable[[bool], tuple[Any, Any]]) -> tuple[Any, Any]:
    """A failed shared grid cannot identify a failed ket. Recover individual results and status."""
    result, status = solve(True)
    failed = status != dx.RESULTS.successful
    if contains_tracer(failed):
        return jax.lax.cond(jnp.any(failed), lambda: solve(False), lambda: (result, status))
    return solve(False) if np.any(np.asarray(failed)) else (result, status)


def finite_status(result: Any) -> Any:
    """Return the status of a method that reports no termination status.

    Expm has no steps, and LowRank raises when its steps run out. Both can
    return NaNs on overflow. LowRank is checked on its low-rank factors.
    """
    states = getattr(result, "lowrank_states", None)
    finite = jnp.all(jnp.isfinite((result.states if states is None else states).to_jax()))
    if result.expects is not None:
        finite = finite & jnp.all(jnp.isfinite(result.expects))
    return dx.RESULTS.where(finite, dx.RESULTS.successful, dx.RESULTS.nonfinite)


def _trace_parameters(params: dict[str, Any]) -> dict[str, Any]:
    """Use device labels in traced diagnostics. JAX sorts dictionary keys and devices have no ordering."""
    return {
        name: {getattr(key, "label", key): level for key, level in value.items()}
        if isinstance(value, Mapping) else value
        for name, value in params.items()
    }


def require_success(result: Any, status: Any, parameters: Any, *, traced_context: Any = (),
                    single: bool = False) -> Any:
    """Reject partial native solutions, retaining numerical context under JIT."""
    traced = contains_tracer(status)

    def check(code, original_index, values):
        if bool(np.asarray(code != dx.RESULTS.successful)):
            if single:
                raise RuntimeError(f"Integration failed: {dx.RESULTS[code]}")
            if traced:
                values = jax.tree.map(lambda value: np.asarray(value).item() if eqx.is_array(value)
                                      and value.ndim == 0 else value, values)
            raise BatchSolveError(int(original_index), dx.RESULTS[code], values)
        return np.asarray(False)

    context = tuple(enumerate(parameters))
    if not traced:
        failed = np.flatnonzero(np.asarray(status != dx.RESULTS.successful))
        if len(failed):
            concrete_index = int(failed[0])
            check(jax.tree.map(lambda leaf: leaf[concrete_index], status), *context[concrete_index])
        return result
    context = tuple((point, _trace_parameters(row)) for point, row in (traced_context or context))
    index = jnp.argmax(status != dx.RESULTS.successful)
    # Select one lane on device for numeric sweeps. String state labels and
    # sparse level mappings can differ in structure, even for identical kets.
    original_index = jnp.asarray([point for point, _ in context])[index]
    try:
        values = jax.tree.map(lambda *leaves: jnp.stack(leaves)[index],
                              *(values for _, values in context))
        by_point = False
    except (TypeError, ValueError):
        values = dict(context)
        by_point = True
    code = jax.tree.map(lambda leaf: leaf[index], status)
    dynamic, static = eqx.partition((code, original_index, values), lambda v: isinstance(v, jax.Array))

    def check_point(payload):
        outcome, point, params = eqx.combine(payload, static)
        return check(outcome, point, params[int(point)] if by_point else params)

    # The effect must survive gradient-only consumers. A pure error guard's
    # checked primal can be removed when differentiation returns only its tangent.
    failed = jax.experimental.io_callback(
        check_point, jax.ShapeDtypeStruct((), jnp.bool_),
        jax.tree.map(jax.lax.stop_gradient, dynamic), ordered=False,
    )
    return eqx.error_if(result, failed, "Batch integration failed.")
