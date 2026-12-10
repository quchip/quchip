"""Demodulate the expectations of a solve and rebuild its output fields at their reference planes."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from quchip.backend import SolverResult
from quchip.engine.ir import ResolvedFrame
from quchip.engine.observables import BandMeta, EOpKey, OutputMeta
from quchip.engine.reference import carrier_transfer, time_shift
from quchip.observables import OutputField
from quchip.results.results import ObservableTrace, OutputFieldTrace
from quchip.utils.constants import TWO_PI
from quchip.utils.jax_utils import array_namespace as _array_namespace, squared_magnitude


def recombine_expect(
    flat_expect: Sequence[Any],
    meta_list: Sequence[BandMeta],
    tlist: Sequence[float] | Any,
    frame_freqs: Mapping[str, float],
    *,
    direction: str = "demodulate",
) -> tuple[dict[EOpKey, Any], dict[EOpKey, Any]]:
    """Recombine flattened expectations into ``(band_sum, phase_corrected)`` dicts.

    For each band with weight ``w`` on device(s) with demodulation
    frequency ``ω_demod``, the correction factor is

    .. math::
        \\exp\\!\\big(\\pm i \\cdot 2\\pi \\cdot \\omega_{\\text{demod}}
                              \\cdot w \\cdot t \\big),

    with the sign selected by *direction*. ``"demodulate"`` (``+1``) moves the
    expectation from the simulation's rotating frame back to the control frame,
    and ``"remodulate"`` (``−1``) does the reverse.

    Returns two dicts: ``band_sum`` is the raw sum over bands for each key (no
    phase correction), and ``phase_corrected`` is the physically meaningful
    expectation in the control frame.
    """
    if direction not in ("demodulate", "remodulate"):
        raise ValueError(f"direction must be 'demodulate' or 'remodulate', got {direction!r}")
    if len(flat_expect) != len(meta_list):
        raise ValueError(
            f"flat_expect and meta_list must have the same length, got {len(flat_expect)} and {len(meta_list)}"
        )

    sign = +1 if direction == "demodulate" else -1
    sample = flat_expect[0] if flat_expect else tlist
    xp = _array_namespace(sample)
    times = xp.asarray(tlist, dtype=float)

    _AccKey = tuple[EOpKey, int | None]
    band_sum_acc: dict[_AccKey, Any] = {}
    corrected_acc: dict[_AccKey, Any] = {}
    _has_sub: dict[EOpKey, bool] = {}

    for series, meta in zip(flat_expect, meta_list):
        values = xp.asarray(series, dtype=complex)
        # Leading axes, such as the runs of a stochastic solve, share the time axis.
        if values.shape[-1:] != times.shape:
            raise ValueError(f"Expectation series shape {values.shape} does not end with tlist shape {times.shape}")

        acc_key: _AccKey = (meta.key, meta.sub_index)
        if meta.sub_index is not None:
            _has_sub[meta.key] = True

        if acc_key not in band_sum_acc:
            band_sum_acc[acc_key] = xp.zeros_like(values, dtype=complex)
            corrected_acc[acc_key] = xp.zeros_like(values, dtype=complex)

        band_sum_acc[acc_key] += values

        if isinstance(meta.weight, int):
            if not isinstance(meta.device_labels, str):
                raise ValueError("Single-device weight requires string device label")
            omega_eff = frame_freqs[meta.device_labels] * meta.weight
        else:
            if not isinstance(meta.device_labels, tuple) or len(meta.device_labels) != 2:
                raise ValueError("Two-device weight requires 2-tuple device labels")
            label_a, label_b = meta.device_labels
            w_a, w_b = meta.weight
            omega_eff = frame_freqs[label_a] * w_a + frame_freqs[label_b] * w_b

        phase = xp.exp(sign * 1j * TWO_PI * omega_eff * times)
        corrected_acc[acc_key] += phase * values

    band_sum: dict[EOpKey, Any] = {}
    phase_corrected: dict[EOpKey, Any] = {}

    for (orig_key, sub_idx), bs_arr in band_sum_acc.items():
        pc_arr = corrected_acc[(orig_key, sub_idx)]
        if orig_key in _has_sub:
            if orig_key not in band_sum:
                band_sum[orig_key] = []
                phase_corrected[orig_key] = []
            band_sum[orig_key].append(bs_arr)
            phase_corrected[orig_key].append(pc_arr)
        else:
            band_sum[orig_key] = bs_arr
            phase_corrected[orig_key] = pc_arr

    return band_sum, phase_corrected


def build_observable_traces(
    solver_result: SolverResult,
    tlist: np.ndarray,
    *,
    dict_meta: list[BandMeta | OutputMeta],
    resolved_frame: ResolvedFrame,
    engine_result: Any,
) -> tuple[
    dict[EOpKey, ObservableTrace | list[ObservableTrace]],
    dict[EOpKey, OutputFieldTrace],
]:
    """Wrap solver expectations into phase-corrected :class:`ObservableTrace` objects.

    Gets the flat per-band expectations from *solver_result* and calls
    :func:`recombine_expect` with the demodulation frequencies from
    *resolved_frame*. Returns a dict keyed by the user's original e_ops keys.
    Each value is an :class:`ObservableTrace`, or a list when the user supplied
    multiple operators for the same key.
    """
    raw_expect = solver_result.expect
    if isinstance(raw_expect, dict):
        flat_expect: Sequence[Any] = list(raw_expect.values())
    else:
        flat_expect = raw_expect or []
    ordinary_expect = [
        values
        for values, meta in zip(flat_expect, dict_meta, strict=True)
        if isinstance(meta, BandMeta)
    ]
    ordinary_meta = [meta for meta in dict_meta if isinstance(meta, BandMeta)]
    band_sum, phase_corrected = recombine_expect(
        flat_expect=ordinary_expect,
        meta_list=ordinary_meta,
        tlist=tlist,
        frame_freqs=resolved_frame.demod_freqs,
        direction="demodulate",
    )
    traces: dict[EOpKey, ObservableTrace | list[ObservableTrace]] = {}
    for key, values in phase_corrected.items():
        raw = band_sum[key]
        if isinstance(values, list):
            traces[key] = [
                ObservableTrace(values=value, raw=raw_value)
                for value, raw_value in zip(values, raw)
            ]
        else:
            traces[key] = ObservableTrace(values=values, raw=raw)
    return (
        traces,
        _build_output_traces(
            flat_expect,
            dict_meta,
            tlist=tlist,
            engine_result=engine_result,
        ),
    )


def _build_output_traces(
    flat_expect: Sequence[Any],
    meta_list: Sequence[BandMeta | OutputMeta],
    *,
    tlist: Any,
    engine_result: Any,
) -> dict[EOpKey, OutputFieldTrace]:
    """Reconstruct ``b_out = S b_in + L`` moments at reference planes."""
    output_pairs = [
        (values, meta)
        for values, meta in zip(flat_expect, meta_list, strict=True)
        if isinstance(meta, OutputMeta)
    ]
    if not output_pairs:
        return {}

    sample = output_pairs[0][0]
    xp = _array_namespace(sample)
    times = xp.asarray(tlist, dtype=float)
    external = engine_result.slh.external_channels
    exposure_index = {channel.key: index for index, channel in enumerate(external)}
    incident = [xp.zeros_like(times, dtype=complex) for _ in external]
    from quchip.declarative.signals import evaluate_signal_program

    for bound in engine_result.coherent_inputs:
        index = exposure_index.get(bound.exposure)
        if index is not None:
            incident[index] = incident[index] + evaluate_signal_program(
                bound.beta,
                times,
                xp=xp,
            )

    grouped: dict[EOpKey, dict[str, Any]] = {}
    specs: dict[EOpKey, OutputField] = {}
    for values, meta in output_pairs:
        grouped.setdefault(meta.key, {})[meta.role] = xp.asarray(values)
        specs[meta.key] = meta.observable

    traces: dict[EOpKey, OutputFieldTrace] = {}
    for key, moments in grouped.items():
        observable = specs[key]
        output_index = exposure_index[observable.exposure]
        channel = external[output_index]
        direct = xp.zeros_like(times, dtype=complex)
        for input_index, beta in enumerate(incident):
            direct = direct + xp.asarray(engine_result.slh.S[output_index, input_index]) * beta

        carrier = xp.exp(-1j * TWO_PI * xp.asarray(channel.carrier) * times)
        lowering = carrier * moments["amplitude"]
        field = direct + lowering

        number = xp.real(moments["flux"])
        boundary_flux = (
            squared_magnitude(direct)
            + 2.0 * xp.real(xp.conj(direct) * lowering)
            + number
        )
        factor = carrier_transfer(channel.reference.outbound, channel.carrier, xp)
        reported = factor * field
        reported_flux = squared_magnitude(factor) * boundary_flux
        outbound_shift = time_shift(channel.reference.outbound)
        traces[key] = OutputFieldTrace(
            exposure=observable.exposure,
            times=times,
            amplitude=_delay_trace(reported, times, outbound_shift, xp),
            photon_flux=_delay_trace(reported_flux, times, outbound_shift, xp),
            raw_amplitude=field,
            raw_photon_flux=boundary_flux,
        )
    return traces


def _delay_trace(values: Any, times: Any, delay: Any, xp: Any) -> Any:
    """Propagate one boundary trace to its reciprocal external reference plane."""
    from quchip.utils.jax_utils import maybe_concrete_scalar

    concrete = maybe_concrete_scalar(delay)
    if concrete is not None and concrete == 0.0:
        return values
    query = times - xp.asarray(delay)
    real = xp.interp(query, times, xp.real(values), left=0.0, right=0.0)
    if not xp.iscomplexobj(values):
        return real
    imag = xp.interp(query, times, xp.imag(values), left=0.0, right=0.0)
    return real + 1j * imag
