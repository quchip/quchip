"""Tests for the StateVersioned mutation-tracking mixin."""

from __future__ import annotations

import pytest

from quchip.utils.state_versioning import StateVersioned


pytestmark = pytest.mark.unit


class _RaisingHook(StateVersioned):
    """Raises from ``_on_attr_set`` once construction has finished."""

    def __init__(self, value: float) -> None:
        self.value = value

    def _on_attr_set(self, name: str) -> None:
        if self._tracking_enabled:
            raise RuntimeError("hook failure")


def test_raising_hook_still_bumps_version():
    """A raising _on_attr_set hook leaves the attribute mutated and state_version bumped."""
    obj = _RaisingHook(1.0)
    with pytest.raises(RuntimeError):
        obj.value = 2.0
    assert obj.value == 2.0
    assert obj.state_version == 1
