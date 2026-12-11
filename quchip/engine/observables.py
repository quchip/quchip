"""Prepare a device observable in the resolved local basis of its device.

The solves decompose dict-form ``e_ops`` into excitation bands with
:func:`~quchip.dynamics.observables.decompose_eops`, which calls
:func:`prepare_local_op` for each device operator.
"""

from __future__ import annotations

from typing import Any

from quchip.algebra import algebra_context
from quchip.declarative.expr import as_operator_expr, materialize_expr
from quchip.devices.base import BaseDevice
from quchip.declarative.basis import BasisRecord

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
