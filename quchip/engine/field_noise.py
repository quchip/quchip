"""Thermal input fields in the instantaneous network's physical channel basis."""

from typing import Any


def input_noise_matrix(slh: Any, xp: Any) -> Any:
    """Return normally ordered white input noise routed to the output basis."""
    occupations = xp.asarray([0.0 if c.input_occupation is None else c.input_occupation for c in slh.channels])
    scattering = xp.asarray(slh.S)
    return (scattering * occupations[None, :]) @ xp.conj(scattering.T)
