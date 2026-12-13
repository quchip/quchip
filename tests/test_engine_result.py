"""Contract tests for the Hamiltonian description IR types."""

from __future__ import annotations

import numpy as np
import pytest

import quchip.declarative.signals as sg
from quchip.algebra.canonical import CanonicalOperator


# Reconstruct the signal independently of the solver coefficient grid.
def _reconstruct_bands(signal: sg.SignalProgram, t: np.ndarray) -> np.ndarray:
    """Sum the decomposed bands ``Σ_k env_k(t)·exp(i·freq_k·t)`` over *t*."""
    total = np.zeros_like(np.asarray(t, dtype=complex))
    for band in sg.decompose_carrier_bands(signal):
        env = np.asarray(sg.evaluate_signal_program(band.envelope, t, xp=np), dtype=complex)
        total = total + np.broadcast_to(env.ravel(), (len(t),)) * np.exp(1j * band.freq * t)
    return total


def _contains_carrier(signal: sg.SignalProgram) -> bool:
    if isinstance(signal, sg.Carrier):
        return True
    children = getattr(signal, "children", None)
    if children is not None:
        return any(_contains_carrier(c) for c in children)
    child = getattr(signal, "child", None)
    return _contains_carrier(child) if child is not None else False


class TestCarrierBandDecomposition:
    """``decompose_carrier_bands`` must be exact and yield carrier-free envelopes."""

    def _signals(self) -> dict[str, sg.SignalProgram]:
        from quchip.control.envelopes import Gaussian, Square

        wd = 2 * np.pi * 5.0
        env = sg.EnvelopeRef(Square(duration=30.0, amplitude=0.02))
        # The real lab-frame charge-drive coefficient shape emitted by assembly:
        # Multiply(( RealPart(Multiply((line, Carrier(-w_d)))), phase=Carrier(0) )).
        line = sg.Scale(sg.Shift(sg.Window(env, 0.0, 30.0), 0.0), factor=np.exp(1j * 0.3))
        return {
            "carrier": sg.Carrier(freq=wd, sign=-1),
            "real_field": sg.RealPart(sg.Multiply((line, sg.Carrier(freq=wd, sign=-1)))),
            "conjugate": sg.Conjugate(sg.Multiply((line, sg.Carrier(freq=wd, sign=-1)))),
            "lab_full": sg.Multiply(
                (sg.RealPart(sg.Multiply((line, sg.Carrier(freq=wd, sign=-1)))), sg.Carrier(freq=0.0, sign=-1))
            ),
            "polar": sg.PolarScale(sg.Multiply((line, sg.Carrier(freq=wd, sign=-1))), 2.0, 0.7),
            "shifted_carrier": sg.Shift(
                sg.Multiply(
                    (sg.EnvelopeRef(Gaussian(duration=50.0, amplitude=0.005, sigmas=4)), sg.Carrier(freq=1.3, sign=-1))
                ),
                4.0,
            ),
            "nested": sg.RealPart(
                sg.Multiply(
                    (sg.Add((line, sg.Conjugate(line))), sg.Carrier(freq=wd, sign=-1), sg.Carrier(freq=0.2, sign=1))
                )
            ),
        }

    def test_reconstruction_is_exact(self) -> None:
        """Summing decomposed bands reproduces the original signal exactly."""
        t = np.linspace(0.0, 30.0, 257)
        for name, signal in self._signals().items():
            reference = np.asarray(sg.evaluate_signal_program(signal, t, xp=np), dtype=complex)
            np.testing.assert_allclose(
                _reconstruct_bands(signal, t),
                reference,
                rtol=0,
                atol=1e-12,
                err_msg=f"band reconstruction differs for {name!r}",
            )

    def test_band_envelopes_are_carrier_free(self) -> None:
        """Every decomposed band envelope holds no residual carrier."""
        for name, signal in self._signals().items():
            for band in sg.decompose_carrier_bands(signal):
                assert not _contains_carrier(band.envelope), f"band envelope still holds a carrier for {name!r}"


class TestCanonicalOperator:
    @pytest.mark.parametrize("layout", ["dense", "csr", "dia"])
    def test_diagonal_reads_each_layout_without_dense_materialization(self, layout, monkeypatch):
        """Canonical diagonal access is layout-native for dense, CSR, and DIA payloads."""
        matrix = np.array([[1.0, 2.0, 0.0], [3.0, 4.0, 5.0], [0.0, 6.0, 7.0]], dtype=complex)
        if layout == "dense":
            op = CanonicalOperator.from_dense(matrix, dims=(3,), subsystem_labels=("q",))
        elif layout == "csr":
            op = CanonicalOperator.from_csr(
                values=np.array([1, 2, 3, 4, 5, 6, 7], dtype=complex),
                indices=np.array([0, 1, 0, 1, 2, 1, 2]),
                indptr=np.array([0, 2, 5, 7]),
                shape=(3, 3),
                dims=(3,),
                subsystem_labels=("q",),
            )
        else:
            op = CanonicalOperator.from_dia(
                values=np.array([[0, 2, 5], [1, 4, 7], [3, 6, 0]], dtype=complex),
                offsets=np.array([1, 0, -1]),
                shape=(3, 3),
                dims=(3,),
                subsystem_labels=("q",),
            )

        monkeypatch.setattr(CanonicalOperator, "to_dense", lambda self: pytest.fail("densified"))

        np.testing.assert_allclose(op.diagonal(), np.diag(matrix))


class TestTermTypes:
    @pytest.mark.unit
    def test_matrix_without_t_names_the_rotating_terms(self):
        """matrix() without t names each time-dependent term and its rotation rate in GHz."""
        from quchip import Capacitive, Chip, DuffingTransmon, Resonator

        q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
        r = Resonator(freq=7.0, levels=4, label="r")
        chip = Chip([q, r], [Capacitive(q, r, g=0.05, label="qr")], frame="rotating")

        with pytest.raises(ValueError, match=r"f_\{coupling,0\} rotating at 2\.0\d* GHz") as exc_info:
            chip.hamiltonian().matrix()
        assert "f_{coupling,1}" in str(exc_info.value)
        assert "Pass t= in ns" in str(exc_info.value)
        assert "f_{coupling,0}" in chip.resolve().latex()
