"""Import of the optional libraries, with one error message for a missing one."""

from __future__ import annotations

import importlib
from types import ModuleType


def missing_extra_message(caller: str, library: str, extra: str, note: str = "") -> str:
    """Return the message for a call whose optional library is missing.

    Parameters
    ----------
    caller : str
        What was called, such as ``"to_scqubits()"``.
    library : str
        Library that the call needs.
    extra : str
        Extra of quchip that installs the library.
    note : str, default=""
        Text that follows the install line.
    """
    return f'{caller} needs {library}. Install it with: pip install "quchip[{extra}]"{note}'


def import_optional(
    module: str,
    *,
    caller: str,
    extra: str,
    library: str | None = None,
    note: str = "",
) -> ModuleType:
    """Import and return an optional module, or raise ``ImportError`` with the install line.

    The error names what was called, the library that it needs and the
    command that installs it, as in ``pip install "quchip[scqubits]"``. The
    quotes keep a shell such as zsh from reading the brackets as a pattern.

    Parameters
    ----------
    module : str
        Dotted name of the module to import.
    caller : str
        What was called, such as ``"to_scqubits()"``.
    extra : str
        Extra of quchip that installs the library.
    library : str or None, default=None
        Name of the library in the message, or ``None`` for the first part
        of ``module``.
    note : str, default=""
        Text that follows the install line.

    Raises
    ------
    ImportError
        The import of ``module`` fails. The original error is its cause.
    """
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        name = module.partition(".")[0] if library is None else library
        raise ImportError(missing_extra_message(caller, name, extra, note)) from exc
