"""Registry and dispatch contract of the interop authoring surface."""
from __future__ import annotations

import pytest

from quchip.interop.base import ModelMapping, export_object


pytestmark = pytest.mark.unit


class _FakeDevice:
    pass


def test_export_requires_target_and_rejects_duplicates():
    """export_model overrides require a target, and duplicate (library, target) pairs raise at definition."""
    class ExpMapping(ModelMapping):
        library = "fakelib"
        target = _FakeDevice

        def export_model(self, device, **opts):
            return "exported"

    assert export_object(_FakeDevice(), "fakelib") == "exported"
    with pytest.raises(LookupError):
        export_object(object(), "fakelib")
    with pytest.raises(TypeError):  # duplicate (library, target)
        class ExpMapping2(ModelMapping):
            library = "fakelib"
            target = _FakeDevice

            def export_model(self, device, **opts):
                return "boom"
    with pytest.raises(TypeError):  # export override without target
        class NoTarget(ModelMapping):
            library = "fakelib2"

            def export_model(self, device, **opts):
                return None


def test_invalid_export_declaration_leaves_no_ghost_import_registration():
    """A class with a valid source but an invalid export declaration registers neither side."""
    with pytest.raises(TypeError, match="target"):
        # source alone would register on the import side if validated non-atomically.
        class GhostMapping(ModelMapping):
            source = "fakemod.GhostSource"

            def export_model(self, device, **opts):
                return None  # no 'target' set: export declaration is invalid

    # The rejected class left the source free, so a valid mapping can take it.
    class ValidMapping(ModelMapping):
        source = "fakemod.GhostSource"

        def import_model(self, obj, **opts):
            return "valid"
