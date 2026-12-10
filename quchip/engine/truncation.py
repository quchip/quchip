"""Old path of :mod:`quchip.dynamics.truncation`, kept so that saved results and problems still load."""

from __future__ import annotations

from typing import Any

from quchip.utils.deprecation import warn_renamed

_MOVED_TO_DYNAMICS = frozenset({"BoundaryCheck", "TruncationPlan"})


def __getattr__(name: str) -> Any:
    """Return a name that moved to :mod:`quchip.dynamics.truncation`, with a ``DeprecationWarning``."""
    if name not in _MOVED_TO_DYNAMICS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import quchip.dynamics.truncation as new

    warn_renamed(f"{__name__}.{name}", f"{new.__name__}.{name}", removal="0.7.0")
    return getattr(new, name)
