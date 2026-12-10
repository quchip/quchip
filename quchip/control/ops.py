"""Control operations: the drive and field operations that a sequence schedules for the engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

if TYPE_CHECKING:
    from quchip.control.envelopes import Envelope

# ── Drive Operation ─────────────────────────────────────────────────


@dataclass(frozen=True)
class DriveOp:
    """Drive operation scheduled on a device or a modulable coupling.

    ``freq`` is in GHz. ``None`` selects flux drive (or baseband edge pump).
    ``start_time`` and ``phase_offset`` apply in the control frame.
    ``drive_label`` resolves the drive in the chip's control equipment (for
    example ``"charge_0"``). ``target_label`` resolves in the chip's device or
    coupling label space.

    ``frame`` names the device whose accumulated virtual-Z phase
    ``phase_offset`` includes, or is ``None``. The phase is already in
    ``phase_offset``, so the engine does not read ``frame``. ``detuning`` is a
    carrier offset in GHz, referenced to ``start_time``, or ``None`` for no
    offset.

    The pulse window keeps its absolute scheduled time. A solve can select a
    partial interval, and a window wholly outside it or touching only an
    endpoint contributes no evolution.
    """

    target_label: str
    envelope: Envelope
    freq: float | None = None
    start_time: float = 0.0
    phase_offset: float = 0.0
    drive_label: str = ""
    frame: str | None = None
    detuning: float | None = None


@dataclass(frozen=True)
class CoherentOp:
    """Coherent field operation scheduled on an external SLH exposure.

    The fields follow :class:`DriveOp`. ``frame`` is ``None`` unless the
    schedule names a device frame for this input.
    """

    coherent_input: Any
    envelope: Envelope
    freq: float | None = None
    start_time: float = 0.0
    phase_offset: float = 0.0
    frame: str | None = None
    detuning: float | None = None

    @property
    def exposure(self) -> str:
        """Return the external exposure receiving this incident field."""
        return self.coherent_input.exposure

    @property
    def target_label(self) -> str:
        """Alias the exposure for common solve-window diagnostics."""
        return self.exposure

    @property
    def drive_label(self) -> str:
        """Alias the endpoint label for common scheduling diagnostics."""
        return self.coherent_input.label


ControlOp: TypeAlias = DriveOp | CoherentOp
