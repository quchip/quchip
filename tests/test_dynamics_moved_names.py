"""The names that moved to quchip.dynamics still load from their old paths, with a warning."""

import importlib
import pickle

import pytest

import quchip.analysis as analysis
import quchip.engine as engine
from quchip.dynamics import problems, solve, truncation, vna
from quchip.engine.port_response import PortTransfers

pytestmark = pytest.mark.unit

OLD_MODULES = {"quchip.analysis": vna, "quchip.engine": solve, "quchip.engine.truncation": truncation}


@pytest.mark.parametrize("old, name", [(old, name) for old in OLD_MODULES
                                       for name in sorted(importlib.import_module(old)._MOVED_TO_DYNAMICS)])
def test_old_path_warns_and_returns_the_moved_object(old, name):
    """Each moved name read from its old module warns with its new path and is the object of the new module."""
    new = OLD_MODULES[old]
    message = rf"{old}\.{name} is deprecated; use {new.__name__}\.{name}\..*0\.7\.0"
    with pytest.warns(DeprecationWarning, match=message):
        value = getattr(importlib.import_module(old), name)
    assert value is getattr(new, name)


@pytest.mark.parametrize("name", sorted(engine._MOVED_TO_PROBLEMS))
def test_old_engine_path_of_a_solve_request_warns_and_returns_the_moved_object(name):
    """Each solve request read from quchip.engine warns with its path in quchip.dynamics.problems and is that class."""
    message = rf"quchip\.engine\.{name} is deprecated; use quchip\.dynamics\.problems\.{name}\..*0\.7\.0"
    with pytest.warns(DeprecationWarning, match=message):
        value = getattr(engine, name)
    assert value is getattr(problems, name)


def test_star_import_of_the_engine_keeps_the_moved_names():
    """A star import of quchip.engine still gives the solve calls, as the objects of quchip.dynamics.solve."""
    namespace: dict = {}
    with pytest.warns(DeprecationWarning):
        exec("from quchip.engine import *", namespace)
    moved = {**dict.fromkeys(engine._MOVED_TO_DYNAMICS, solve), **dict.fromkeys(engine._MOVED_TO_PROBLEMS, problems)}
    for name in engine.__all__:
        module = moved.get(name, engine)
        assert namespace[name] is getattr(module, name), name


def test_pickle_of_a_truncation_plan_that_names_the_old_path_loads(monkeypatch):
    """A pickled truncation plan of a saved result, which names quchip.engine.truncation, loads as the moved class."""
    plan = truncation.TruncationPlan(checks=(), unavailable=(), dims=(2,), labels=("q",), frame_frequencies={})
    monkeypatch.setattr(truncation.TruncationPlan, "__module__", "quchip.engine.truncation")
    with pytest.warns(DeprecationWarning):
        data = pickle.dumps(plan)
    monkeypatch.undo()
    assert b"quchip.engine.truncation" in data
    with pytest.warns(DeprecationWarning):
        loaded = pickle.loads(data)
    assert type(loaded) is truncation.TruncationPlan and loaded == plan


def test_star_import_of_the_analysis_keeps_the_moved_names():
    """A star import of quchip.analysis still gives VNA and PortTone, as the objects of quchip.dynamics.vna."""
    namespace: dict = {}
    with pytest.warns(DeprecationWarning):
        exec("from quchip.analysis import *", namespace)
    for name in analysis.__all__:
        module = vna if name in analysis._MOVED_TO_DYNAMICS else analysis
        assert namespace[name] is getattr(module, name), name


def test_pickle_of_port_transfers_that_names_the_old_path_loads():
    """The port transfers of a saved resonance result, which name quchip.analysis.vna._PortTransfers, load."""
    transfers = PortTransfers(chip=None, labels=("feed",))
    # Protocol 0 writes the class path as text, so it can be set to the path of quchip 0.5.
    new, old = b"cquchip.engine.port_response\nPortTransfers\n", b"cquchip.analysis.vna\n_PortTransfers\n"
    data = pickle.dumps(transfers, protocol=0)
    assert new in data
    data = data.replace(new, old)
    with pytest.warns(DeprecationWarning, match=r"quchip\.engine\.port_response\.PortTransfers"):
        loaded = pickle.loads(data)
    assert type(loaded) is PortTransfers and loaded == transfers


def test_unknown_name_of_an_old_module_raises_attribute_error():
    """A name that never was in quchip.engine.truncation raises AttributeError and no warning."""
    with pytest.raises(AttributeError, match="no attribute 'NotAName'"):
        importlib.import_module("quchip.engine.truncation").NotAName
