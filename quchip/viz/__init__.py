"""Lazy-loaded Matplotlib/pyvis visualization helpers, from the ``viz`` extra."""

from __future__ import annotations

from importlib import import_module

from quchip.utils.optional import import_optional

# Every module of this package imports Matplotlib, so one check gives every plot the install line.
import_optional("matplotlib", caller="quchip.viz", extra="viz", library="Matplotlib")

_LAZY_EXPORTS = {
    "plot_energy_levels": ("quchip.viz.chip", "plot_energy_levels"),
    "plot_expectation": ("quchip.viz.results", "plot_expectation"),
    "plot_graph": ("quchip.viz.chip", "plot_graph"),
    "plot_populations": ("quchip.viz.results", "plot_populations"),
    "plot_port_network": ("quchip.viz.network", "plot_port_network"),
    "plot_sequence": ("quchip.viz.control", "plot_sequence"),
    "plot_sparameters": ("quchip.viz.results", "plot_sparameters"),
    "plot_state": ("quchip.viz.results", "plot_state"),
    "plot_wavefunction": ("quchip.viz.device", "plot_wavefunction"),
    "plot_wigner": ("quchip.viz.results", "plot_wigner"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        return getattr(import_module(module_name), attr_name)
    raise AttributeError(f"module 'quchip.viz' has no attribute {name!r}")
