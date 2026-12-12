"""Import paths kept for 0.5.0 extensions until quchip 0.7.0."""

import sys
import warnings
from importlib import import_module
from typing import Any

_ALIASES = {
    "quchip.engine.ir.Constant": ("quchip.declarative.signals.Constant", "0.7.0"),
    "quchip.engine.ir.DriveOp": ("quchip.control.ops.DriveOp", "0.7.0"),
    "quchip.engine.ir.SolveProblem": ("quchip.dynamics.problems.SolveProblem", "0.7.0"),
}


def ir_attribute(name: str) -> Any:
    """Resolve a former name of the engine on first use and cache it on the importing module."""
    old = f"quchip.engine.ir.{name}"
    if old not in _ALIASES:
        raise AttributeError(f"module 'quchip.engine.ir' has no attribute {name!r}")
    new, removal = _ALIASES[old]
    module, attribute = new.rsplit(".", 1)
    target = getattr(import_module(module), attribute)
    warnings.warn(
        f"{old} is deprecated and will be removed in {removal}. Use {new}.",
        DeprecationWarning,
        stacklevel=2,
    )
    setattr(sys.modules["quchip.engine.ir"], name, target)
    return target
