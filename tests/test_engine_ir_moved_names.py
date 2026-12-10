"""The names that moved out of quchip.engine.ir still load from there, with a warning."""

import importlib
import pickle

import pytest

import quchip.engine.ir as ir
from quchip.control import ops
from quchip.declarative import signals

pytestmark = pytest.mark.unit

MOVED = {
    **{name: signals for name in sorted(ir._MOVED_TO_SIGNALS)},
    **{name: ops for name in sorted(ir._MOVED_TO_CONTROL_OPS)},
}


@pytest.mark.parametrize("name", sorted(MOVED))
def test_old_path_warns_and_returns_the_moved_object(name):
    """Each moved name read from quchip.engine.ir warns with its new path and is the object of the new module."""
    new = MOVED[name]
    message = rf"quchip\.engine\.ir\.{name} is deprecated; use {new.__name__}\.{name}\..*0\.7\.0"
    with pytest.warns(DeprecationWarning, match=message):
        value = getattr(ir, name)
    assert value is getattr(new, name)


def test_star_import_keeps_the_moved_names():
    """A star import of quchip.engine.ir still gives the moved public names."""
    namespace: dict = {}
    with pytest.warns(DeprecationWarning):
        exec("from quchip.engine.ir import *", namespace)
    for name in ir.__all__:
        module = MOVED.get(name, ir)
        assert namespace[name] is getattr(module, name), name


def test_pickle_that_names_the_old_path_loads(monkeypatch):
    """A pickle of a signal node made before the move, which names quchip.engine.ir, loads as the moved class."""
    monkeypatch.setattr(signals.Constant, "__module__", "quchip.engine.ir")
    with pytest.warns(DeprecationWarning):
        data = pickle.dumps(signals.Constant(0.5))
    monkeypatch.undo()
    assert b"quchip.engine.ir" in data
    with pytest.warns(DeprecationWarning):
        loaded = pickle.loads(data)
    assert type(loaded) is signals.Constant and loaded == signals.Constant(0.5)


def test_unknown_name_raises_attribute_error():
    """A name that never was in quchip.engine.ir raises AttributeError and no warning."""
    with pytest.raises(AttributeError, match="no attribute 'NotAName'"):
        importlib.import_module("quchip.engine.ir").NotAName
