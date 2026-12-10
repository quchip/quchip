"""Old path of :mod:`quchip.dynamics.vna`, kept so that saved results still load."""

from __future__ import annotations

from typing import Any

from quchip.utils.deprecation import warn_renamed


def __getattr__(name: str) -> Any:
    """Return ``PortTransfers`` by its name of quchip 0.5, with a warning, so that a saved result loads."""
    if name != "_PortTransfers":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import quchip.engine.port_response as new

    warn_renamed(f"{__name__}.{name}", f"{new.__name__}.PortTransfers", removal="0.7.0")
    return new.PortTransfers
