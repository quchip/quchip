"""Warnings for deprecated public names."""

import warnings


def warn_renamed(old: str, new: str, *, removal: str) -> None:
    """Warn that quchip ``removal`` removes ``old``, which ``new`` replaces."""
    warnings.warn(
        f"{old} is deprecated; use {new}. The old name will be removed in quchip {removal}.",
        DeprecationWarning,
        stacklevel=3,
    )


def warn_unused(old: str, *, removal: str) -> None:
    """Warn that quchip ``removal`` removes ``old``, which has no replacement."""
    warnings.warn(
        f"{old} is deprecated and has no replacement. The name will be removed in quchip {removal}.",
        DeprecationWarning,
        stacklevel=3,
    )
