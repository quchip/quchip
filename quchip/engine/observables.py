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

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Mapping

from quchip.algebra import algebra_context
from quchip.chip.chip import Chip
from quchip.declarative.expr import as_operator_expr, materialize_expr
from quchip.devices.base import BaseDevice
from quchip.engine.basis import BasisRecord
from quchip.algebra.canonical import CanonicalOperator
from quchip.engine.reference import has_filter
from quchip.observables import OutputField, is_output_field
from quchip.utils.labeling import resolve_label
from quchip.engine.bands import local_mode_bands

if TYPE_CHECKING:
    from quchip.backend import Backend

EOpKey = str | tuple[str, str]
BandWeight = int | tuple[int, int]
DeviceLabels = str | tuple[str, str]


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


@dataclass(frozen=True)
class BandMeta:
    """Post-solve metadata for one flattened e_ops band.

    ``key`` is the original dict key. ``weight`` is the excitation-change
    weight (``int`` single-device, ``tuple[int, int]`` two-device).
    ``device_labels`` controls the phase lookup. ``sub_index`` identifies each
    entry when the user passed a list of operators for the same key.
    """

    key: EOpKey
    weight: BandWeight
    device_labels: DeviceLabels
    sub_index: int | None = None


@dataclass(frozen=True)
class OutputMeta:
    """Reconstruction recipe for one solver-facing output operator."""

    key: EOpKey
    observable: OutputField
    role: Literal["amplitude", "flux"]


def _resolve_eop_key(key: Any) -> EOpKey:
    if isinstance(key, str):
        return key
    if isinstance(key, tuple) and len(key) == 2:
        return (resolve_label(key[0]), resolve_label(key[1]))
    return resolve_label(key)


def require_eops_mapping(e_ops: Any) -> None:
    """Raise unless ``e_ops`` is a dict of observables or ``None``."""
    if e_ops is not None and not isinstance(e_ops, dict):
        raise TypeError(f"e_ops must be a dict of observables or None, got {type(e_ops).__name__}.")


def decompose_eops(
    e_ops_dict: Mapping[EOpKey, Any],
    chip: Chip,
    backend: Backend,
    bases: Mapping[str, Any] | None = None,
    engine_result: Any | None = None,
    *,
    space: Any | None = None,
) -> tuple[list[Any], list[BandMeta | OutputMeta]]:
    """Flatten dict-form ``e_ops`` into ``(ops, meta)`` ready for the solver.

    Supported key shapes:

    * ``"device_label"`` (or a device object resolved to its label) with a
      single local operator. The operator is split into single-mode bands on
      that device.
    * ``("label_a", "label_b")`` with a tuple ``(op_a, op_b)``. Each operator
      is split into single-mode bands on its device. All band pairs are
      tensored to give two-body ``(w_a, w_b)`` bands.
    * A string trace name with an ``OutputField`` value. The resolved first
      moments and the normally ordered second moments are reconstructed after
      the solve.

    For each band, the returned :class:`BandMeta` records the original key, the
    weight, and the sub-index, which identifies each entry when the user passed
    a list of operators for one key. The backend solver can use the matching
    ``ops`` list directly. Device operators act on the retained labels of
    ``space``, or else of the engine result's excitation space when it has
    one, and on the product space otherwise.
    """
    if bases is None:
        bases = chip._resolve().bases

    flat_ops: list[Any] = []
    meta: list[BandMeta | OutputMeta] = []
    output_exposures: set[str] = set()

    dims = chip.dims
    if space is None and engine_result is not None:
        space = engine_result.excitation_space

    for raw_key, val in e_ops_dict.items():
        key = _resolve_eop_key(raw_key)

        if is_output_field(val):
            if not isinstance(key, str):
                raise ValueError("Output observable trace names must be strings.")
            if val.exposure in output_exposures:
                raise ValueError(
                    f"Output exposure {val.exposure!r} may be requested only once per solve."
                )
            output_exposures.add(val.exposure)
            if engine_result is None:
                raise ValueError(
                    "Output observables require a resolved transient solve; "
                    "pass them to QuantumSequence.simulate(..., e_ops=...)."
                )
            responses = {} if chip.port_network is None else chip.port_network._responses_by_output()
            if val.exposure in responses:
                raise NotImplementedError(
                    f"Output field {val.exposure!r} carries the emission of retained multiport mode responses "
                    f"{list(responses[val.exposure])}. Time-domain dynamics omit their poles. "
                    "Keep the boundary mode for time-domain output fields."
                )
            _append_output_eops(
                flat_ops,
                meta,
                observable=val,
                engine_result=engine_result,
                backend=backend,
            )
            continue

        if isinstance(key, str):
            device_label = key
            if isinstance(val, tuple):
                raise ValueError(f"Single-device key {device_label!r} requires one operator, got tuple value")

            dev_idx = chip.device_index(device_label)
            dev = chip.device_map[device_label]
            basis = bases[device_label]
            dev_dim = basis.resolved_dim

            if isinstance(val, list):
                ops_with_idx: list[tuple[int | None, Any]] = [(i, op) for i, op in enumerate(val)]
            else:
                ops_with_idx = [(None, val)]

            for sub_idx, op in ops_with_idx:
                op = prepare_local_op(dev, op, basis, backend)
                bands = local_mode_bands(backend, op, dim=dev_dim, label=device_label,
                                         semantic_to_solver=basis.energy_to_solver()) or [(0, op)]
                for weight, band in bands:
                    embedded = (backend.embed(band, dev_idx, dims) if space is None
                                else space.embed(backend, band, (dev_idx,)))
                    flat_ops.append(embedded)
                    meta.append(
                        BandMeta(
                            key=device_label,
                            weight=weight,
                            device_labels=device_label,
                            sub_index=sub_idx,
                        )
                    )
            continue

        if isinstance(key, tuple) and len(key) == 2:
            label_a, label_b = key
            if not (isinstance(val, tuple) and len(val) == 2):
                raise ValueError(f"Two-device key {key!r} requires a tuple value (op_a, op_b)")

            op_a, op_b = val
            idx_a = chip.device_index(label_a)
            idx_b = chip.device_index(label_b)
            dev_a = chip.device_map[label_a]
            dev_b = chip.device_map[label_b]
            basis_a = bases[label_a]
            basis_b = bases[label_b]
            dim_a = basis_a.resolved_dim
            dim_b = basis_b.resolved_dim

            op_a = prepare_local_op(dev_a, op_a, basis_a, backend)
            op_b = prepare_local_op(dev_b, op_b, basis_b, backend)

            for w_a, band_a in local_mode_bands(
                backend,
                op_a,
                dim=dim_a,
                label=label_a,
                semantic_to_solver=basis_a.energy_to_solver(),
            ) or [(0, op_a)]:
                for w_b, band_b in local_mode_bands(
                    backend,
                    op_b,
                    dim=dim_b,
                    label=label_b,
                    semantic_to_solver=basis_b.energy_to_solver(),
                ) or [(0, op_b)]:
                    product = backend.tensor(band_a, band_b)
                    embedded = (backend.embed_two_body(product, idx_a, idx_b, dims) if space is None
                                else space.embed(backend, product, (idx_a, idx_b)))
                    flat_ops.append(embedded)
                    meta.append(
                        BandMeta(
                            key=(label_a, label_b),
                            weight=(w_a, w_b),
                            device_labels=(label_a, label_b),
                        )
                    )
            continue

        raise ValueError("e_ops dict keys must be device labels (str) or 2-tuples of device labels")

    return flat_ops, meta


def _append_output_eops(
    flat_ops: list[Any],
    meta: list[BandMeta | OutputMeta],
    *,
    observable: OutputField,
    engine_result: Any,
    backend: Backend,
) -> None:
    """Convert one field recipe to the moments the backend must evaluate."""
    if engine_result.slh.output_network is not None:
        raise NotImplementedError("Branched reference networks currently support stationary VNA measurements. "
                                  "Transient output fields require propagation through the output graph.")
    external = {channel.key: channel for channel in engine_result.slh.external_channels}
    channel = external.get(observable.exposure)
    if channel is None:
        raise ValueError(
            f"Unknown output exposure {observable.exposure!r}. "
            f"Available exposures: {list(external)}."
        )
    if has_filter(channel.reference.outbound) and (
        engine_result.resolved_frame.mode == "lab" or channel.collapse.frame_frequency is None
    ):
        raise ValueError(
            f"Output plane {observable.exposure!r} has an outbound filter, but a lab-frame "
            "channel has no carrier at which to evaluate transient output. Simulate in a "
            "rotating frame at the readout carrier."
        )

    coupling = channel.coupling
    flat_ops.append(backend.from_canonical_operator(coupling))
    meta.append(
        OutputMeta(
            key=observable.exposure,
            observable=observable,
            role="amplitude",
        )
    )

    flat_ops.append(collapse_number_operator(coupling, backend, tag=f"output_flux:{observable.exposure}"))
    meta.append(
        OutputMeta(
            key=observable.exposure,
            observable=observable,
            role="flux",
        )
    )


def collapse_number_operator(coupling: CanonicalOperator, backend: Backend, *, tag: str) -> Any:
    """Build the backend-native ``L†L`` operator used for collapse and output fluxes."""
    values = coupling.to_dense()
    xp = backend.array_module
    number = xp.conj(xp.swapaxes(values, -1, -2)) @ values
    return backend.from_canonical_operator(
        CanonicalOperator.from_dense(
            number,
            dims=coupling.dims,
            basis=coupling.basis,
            subsystem_labels=coupling.subsystem_labels,
            tag=tag,
        )
    )
