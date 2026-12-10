"""Plots of simulation results: populations and expectations.

These helpers turn a backend-agnostic
:class:`~quchip.results.results.SimulationResult` into Matplotlib figures,
independent of the solver backend.
"""
# Partial-trace, `expect`, and ket construction all go through `Backend`.

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from quchip.devices.base import BaseDevice
from quchip.utils.labeling import resolve_label
from quchip.viz._common import _basis_label, _reduce_result
from quchip.viz._style import _cyclic_colors, _quchip_style, _resolve_single_axes


def _state_colors(
    states: list[tuple[int, ...]],
    override: dict[tuple[int, ...], str] | None = None,
) -> dict[tuple[int, ...], Any]:
    """tab20 defaults with optional per-state overrides."""
    colors = _cyclic_colors(states, "tab20")
    if override:
        colors.update(override)
    return colors


def plot_populations(
    result: Any,
    *,
    trace_out: str | BaseDevice | list[str | BaseDevice] | None = None,
    computational: bool = False,
    ax: Any = None,
    linewidth: float = 2.5,
    legend: bool = True,
    colors: dict[tuple[int, ...], str] | None = None,
    threshold: float = 0.01,
) -> Figure:
    """Plot basis-state populations over time.

    The x-axis is time (ns) and the y-axis is the population
    ``p_n(t) = Tr(|n><n| rho(t))``. One line is drawn for each
    represented-basis ket ``|n> = |n_1 n_2 ...>`` of the retained subsystems.
    States whose peak population stays below *threshold* are hidden. Set
    *threshold* to ``0`` to show all states.

    Parameters
    ----------
    result : SimulationResult
        Output of :func:`quchip.dynamics.solve.simulate`.
    trace_out : device, label, or list thereof, optional
        Subsystems to partial-trace over before computing populations. Accepts
        device objects or their string labels. The solver call must use
        ``states="all"``.
    computational : bool
        When ``True``, restrict computational subsystems to their
        ``{|0>, |1>}`` subspace.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on. When ``None``, a new figure is created.
    linewidth : float
        Line width for all population traces.
    legend : bool
        Draw a legend of the visible states.
    colors : dict, optional
        Per-state colour overrides, keyed by the internal basis-state tuples.
        States not in the dict use a ``tab20`` cycle.
    threshold : float
        Populations whose maximum over time is below this value are omitted.

    Returns
    -------
    Figure
        The figure that holds the population-trace axes (``ax.figure`` when
        *ax* was given).

    Raises
    ------
    RuntimeError
        *trace_out* is given but no states were stored (pass
        ``states="all"`` to the solver).
    ValueError
        *trace_out* would remove all subsystems.
    """
    times, populations, _keep, _info = _reduce_result(result, trace_out, computational=computational)

    visible_states = [s for s in populations if np.max(populations[s]) >= threshold]
    if not visible_states:
        visible_states = list(populations)
    state_colors = _state_colors(visible_states, colors)

    with _quchip_style():
        fig, axis = _resolve_single_axes(ax)
        for state in visible_states:
            axis.plot(
                times, populations[state],
                label=_basis_label(state),
                linewidth=linewidth,
                color=state_colors[state],
            )

        axis.set_xlabel("Time (ns)")
        axis.set_ylabel("Population")
        axis.set_ylim(-0.02, 1.05)
        axis.set_title("State populations", fontfamily="sans-serif")
        if legend and visible_states:
            ncol = max(1, (len(visible_states) + 2) // 3)
            axis.legend(
                ncol=ncol, fontsize="small",
                loc="upper center", bbox_to_anchor=(0.5, 1.0),
                framealpha=0.8,
            )
        fig.tight_layout()
        return fig


def _resolved_candidate_keys(entry: Any) -> list[Any]:
    """Return exact-match candidate keys for *entry*, raw form first.

    The raw *entry* is always a candidate: it matches already-correct
    keys and any exotic hashable ``resolve_label`` cannot handle. A
    ``resolve_label``-resolved form is added when it applies cleanly:
    element-wise for tuples (so a device-object correlator key like
    ``(q0, q1)`` resolves to ``("q0", "q1")``), or directly otherwise.
    ``resolve_label`` raises ``TypeError`` on values it cannot resolve
    (e.g. the trailing integer of a ``(key, index)`` selector), and that
    candidate is skipped.
    """
    candidates = [entry]
    try:
        candidates.append(
            tuple(resolve_label(part) for part in entry) if isinstance(entry, tuple) else resolve_label(entry)
        )
    except TypeError:
        pass
    return candidates


def _collect_expectation_traces(
    result: Any,
    keys: list[Any] | None,
) -> list[tuple[str, np.ndarray]]:
    """Return ``(label, values)`` traces to plot from dict-form ``e_ops``.

    When *keys* is ``None`` every recorded trace is returned. Otherwise
    each entry is matched against the registered
    :attr:`~quchip.results.results.SimulationResult.observable_traces`
    keys first (see :func:`_resolved_candidate_keys`), including tuple
    entries, so a legitimate correlator key like ``("q0", "q1")`` is
    never misread as a list-trace selector. Only when a two-element
    tuple does not itself resolve to a registered key is it interpreted
    as a ``(key, index)`` pair selecting one element of a list-valued
    observable.

    Raises
    ------
    KeyError
        An entry in *keys* is neither a registered
        ``observable_traces`` key (raw or resolved) nor a valid
        ``(key, index)`` list-trace selector.
    """
    traces_dict = result.observable_traces
    traces: list[tuple[str, np.ndarray]] = []

    def _append(label: str, trace: Any) -> None:
        if isinstance(trace, list):
            for idx, tr in enumerate(trace):
                traces.append((f"{label}[{idx}]", np.asarray(tr.values)))
        else:
            traces.append((label, np.asarray(trace.values)))

    if keys is None:
        for key, trace in traces_dict.items():
            _append(str(key), trace)
        return traces

    for entry in keys:
        for candidate in _resolved_candidate_keys(entry):
            if candidate in traces_dict:
                _append(str(entry), traces_dict[candidate])
                break
        else:
            if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], int):
                key, index = entry
                traces.append((f"{key}[{index}]", np.asarray(result.expect(key, index=index))))
            else:
                raise KeyError(
                    f"{entry!r} is not a registered observable_traces key and not a "
                    "valid (key, index) list-trace selector"
                )
    return traces


def plot_expectation(
    result: Any,
    *,
    keys: list[Any] | None = None,
    ax: Any = None,
    linewidth: float = 2.5,
    legend: bool = True,
    real: bool = True,
) -> Figure:
    """Plot dict-form expectation values over time.

    The x-axis is time (ns). The y-axis is
    :attr:`~quchip.results.results.SimulationResult.observable_traces`
    ``[key].values``, the *post-processed* recorded trace for each observable
    ``O`` registered in the solver's ``e_ops`` dict, which is not always
    ``Tr(O rho(t))``.

    ``.values`` depends on how you requested the observable and can already
    include demodulation, phase correction, or band summation (see
    :class:`~quchip.results.results.ObservableTrace`). Its ``.raw`` field holds
    the unprocessed quantity. When *real* is ``True`` (the default), only
    ``Re`` of the trace is drawn. When *real* is ``False``, the real part
    (solid) and the imaginary part (dashed, lower alpha) are drawn in the same
    colour per key.

    Parameters
    ----------
    result : SimulationResult
        Output of :func:`quchip.dynamics.solve.simulate`, with ``e_ops`` passed
        as a dict.
    keys : list, optional
        Each entry is a bare key (``"cav"``) or a ``(key, index)`` tuple that
        selects one element of a list-valued observable. Entries are matched
        against the registered ``observable_traces`` keys first (see
        :func:`_collect_expectation_traces`). ``resolve_label`` resolves string
        keys and device/drive keys, so the two forms are interchangeable. The
        default is all registered traces.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on. When ``None``, a new figure is created.
    linewidth : float
        Line width for all traces.
    legend : bool
        Draw a legend of the plotted keys.
    real : bool
        When ``True``, draw only the real part of each trace. When ``False``,
        draw the real (solid) and imaginary (dashed) parts.

    Returns
    -------
    Figure
        The figure that holds the expectation-trace axes (``ax.figure`` when
        *ax* was given).

    Raises
    ------
    TypeError
        ``e_ops`` was not passed as a dict (``observable_traces`` is
        ``None``).
    KeyError
        An entry in *keys* does not resolve to a registered trace or a
        valid ``(key, index)`` selector.
    """
    if not isinstance(result.observable_traces, dict):
        raise TypeError("plot_expectation requires dict-form e_ops")

    traces = _collect_expectation_traces(result, keys)
    times = np.asarray(result.times, dtype=float)
    cmap = plt.get_cmap("tab10")

    with _quchip_style():
        fig, axis = _resolve_single_axes(ax)
        for idx, (label, values) in enumerate(traces):
            color = cmap(idx % cmap.N)
            axis.plot(
                times, np.real(values),
                label=label if real else f"Re({label})",
                linewidth=linewidth, color=color,
            )
            if not real:
                axis.plot(
                    times, np.imag(values), label=f"Im({label})",
                    linewidth=linewidth, color=color, linestyle="--", alpha=0.7,
                )

        axis.set_xlabel("Time (ns)")
        axis.set_ylabel("Expectation value")
        if legend and traces:
            axis.legend(fontsize="small", framealpha=0.8)
        axis.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig
