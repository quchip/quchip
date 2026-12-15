"""Tests for ChargeBasisTransmon — charge-basis transmon model."""

from __future__ import annotations

import pytest

from quchip.devices.transmon.charge_basis import ChargeBasisTransmon


def test_flux_coupling_channel_rejected_on_write():
    """coupling_channel='flux' also raises on a post-construction write."""
    q = ChargeBasisTransmon(E_C=0.25, E_J=20.0, coupling_channel="charge")
    with pytest.raises(ValueError, match="coupling_channel"):
        q.coupling_channel = "flux"


def test_from_frequency_roundtrip_in_transmon_regime():
    """In the transmon regime, from_frequency's Duffing inversion reproduces the requested 0→1 frequency within 1%."""
    freq_requested = 5.0
    anh_requested = -0.25
    q = ChargeBasisTransmon.from_frequency(freq=freq_requested, anharmonicity=anh_requested)
    freq_diagonalized = float(q.freq)
    assert abs(freq_diagonalized - freq_requested) / freq_requested < 0.01
