"""Check 0.5.0 imports and their migration instructions."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from quchip._compat import _ALIASES
from tests import test_public_api as api

pytestmark = pytest.mark.unit


def test_each_compatibility_import_warns_once_and_gives_the_current_object(monkeypatch):
    """Check both attribute lookup and an explicit from-import, including the replacement and expiry."""
    from quchip import Chip, Resonator, Square, build_problem
    from quchip.engine import ir

    names = ("Constant", "DriveOp", "SolveProblem")
    assert set(_ALIASES) == {f"quchip.engine.ir.{name}" for name in names}
    for name in names:
        assert name not in ir.__all__
        monkeypatch.delitem(vars(ir), name, raising=False)
    try:
        with warnings.catch_warnings(record=True) as reports:
            warnings.simplefilter("always", DeprecationWarning)
            from quchip.engine.ir import Constant, DriveOp, SolveProblem

            objects = (Constant, DriveOp, SolveProblem)
            for name, obj in zip(names, objects, strict=True):
                old = f"quchip.engine.ir.{name}"
                assert obj is getattr(ir, name) is api.resolve(_ALIASES[old][0])
        notices = [report for report in reports if report.category is DeprecationWarning]
        assert len(notices) == len(names)
        for old, (target, removal) in _ALIASES.items():
            notice, = [warning for warning in notices if old in str(warning.message)]
            assert removal == "0.7.0" and all(word in str(notice.message) for word in (target, removal))
            assert notice.filename == __file__
        assert Constant(0.25j).evaluate(0.0, xp=np) == 0.25j
        pulse = DriveOp(target_label="r", drive_label="iq", envelope=Square(2.0, amplitude=0.02j))
        assert pulse.target_label == "r" and pulse.drive_label == "iq"
        chip = Chip([Resonator(freq=5.0, levels=2, label="r")], frame="lab")
        assert isinstance(build_problem(chip, [], np.array([0.0, 0.25])), SolveProblem)
        with pytest.raises(AttributeError, match="DoesNotExist"):
            getattr(ir, "DoesNotExist")
    finally:
        for name in names:
            vars(ir).pop(name, None)


def test_every_release_import_still_works_or_has_migration_instructions(monkeypatch):
    """Read the public import record of 0.5.0. The current record has a separate import test."""
    tests = Path(__file__).parent
    monkeypatch.setattr(api, "RECORD", tests / "public_api_0_5_0.txt")
    old = api.read_record()
    assert len(old) == 380
    current = {entry.path: entry for entry in api.ENTRIES}
    notes = (tests.parent / "CHANGELOG.md").read_text(encoding="utf-8").split("\n## [0.5.1]")[0]
    documented = set(re.findall(r"`(quchip(?:\.\w+)+)(?:\([^`]*\))?`", notes))
    missing = []
    for entry in old:
        path = entry.path
        if path in _ALIASES:
            continue
        if path in current and api.extra_missing(current[path]):
            continue
        try:
            api.resolve(path)
        except (AttributeError, ImportError):
            if path not in documented:
                missing.append(path)
    assert not missing, f"Missing names without migration notes: {missing}"
