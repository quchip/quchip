"""Band-decompose dict-form ``e_ops`` and demodulate expectations after the solve.

The simulation runs in the resolved rotating frame, but user-facing observables
are in the control frame, where detunings ``Δ = ω_drive − ω_frame`` label the
matrix elements. This module performs the two operations that connect those
frames:

* **Pre-solve (:func:`decompose_eops`):** :mod:`quchip.engine.bands` splits
  each user operator into excitation-change bands ``w = col − row``
  (single-mode) or ``(Δa, Δb)`` (two-mode). Each band is embedded into the full
  product Hilbert space and carries :class:`BandMeta`, so the post-solve step
  knows which phase to apply.

* **Post-solve (:func:`~quchip.dynamics.observables.recombine_expect`):** each band expectation ``⟨O_w⟩(t)``
  is multiplied by ``exp(±i · 2π · ω_demod · w · t)`` and summed over bands.
  The sign selects demodulation or remodulation. Physically, this inverse
  rotating-frame transformation moves each band from the simulation frame to
  the control frame.

An external-plane output request uses a parallel path. One request builds the
backend operators of both the resolved ``L`` and ``L dagger L`` moments before
the solve. After the
solve, quchip reconstructs ``S beta + L`` from the solve-bound input and
propagates the complete field trace to the requested reference plane.

Observable reconstruction reads per-device demodulation frequencies from
:class:`~quchip.engine.ir.ResolvedFrame` and forms the demodulation phase
``exp(i · 2π · ω · w · t)``, the inverse of the rotating-frame shift applied to
the Hamiltonian during assembly.
"""

from __future__ import annotations

from typing import Any

from quchip.algebra import algebra_context
from quchip.declarative.expr import as_operator_expr, materialize_expr
from quchip.devices.base import BaseDevice
from quchip.engine.basis import BasisRecord

def prepare_local_op(
    dev: BaseDevice,
    spec: str | Any,
    basis: BasisRecord,
    backend: Any,
) -> Any:
    """Return one observable in the resolved local solver basis."""
    with algebra_context(backend):
        default_pauli = {"X": "sigma_x", "Y": "sigma_y", "Z": "sigma_z"}.get(spec) if isinstance(spec, str) else None
        if (
            default_pauli is not None
            and type(dev).local_operator is BaseDevice.local_operator
            and getattr(type(dev), default_pauli) is getattr(BaseDevice, default_pauli)
        ):
            authored = dev._pauli_operator(default_pauli, basis=basis)
        else:
            authored = dev.local_operator(spec) if isinstance(spec, str) else spec
    authored = as_operator_expr(
        authored,
        labels=(dev.label,),
        dims=(basis.native_dim,),
        name=rf"\hat O_{{{dev.label}}}",
        owner=dev,
        scope=dev.label,
    )
    local = materialize_expr(authored, backend)
    if local.shape != (basis.native_dim, basis.native_dim):
        raise ValueError(
            f"Operator for {dev.label!r} in the device's own basis must have shape "
            f"{(basis.native_dim, basis.native_dim)}, got {local.shape}."
        )
    if basis.kind == "native":
        return local
    matrix = backend.to_array(local)
    return backend.from_array(
        basis.transform_operator(matrix),
        dims=[[basis.resolved_dim], [basis.resolved_dim]],
    )
