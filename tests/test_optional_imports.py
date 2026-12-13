"""Check the one error that a call raises when its optional library is missing."""

from __future__ import annotations

import importlib
import re
import sys

import pytest


pytestmark = pytest.mark.unit


def _block(monkeypatch: pytest.MonkeyPatch, *blocked: str) -> None:
    """Make importlib.import_module fail for the named modules."""
    real_import_module = importlib.import_module

    def fake_import_module(name: str, package: str | None = None):
        if name in blocked:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import_module)


def test_adapter_hints_use_the_shared_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scqubits and qutip-qip adapters raise the shared message when their library is missing."""
    from quchip.interop.qutip_qip import to_qutip_qip
    from quchip.interop.scqubits import from_scqubits, to_scqubits

    _block(monkeypatch, "scqubits", "qutip_qip")

    for call, name in ((from_scqubits, "from_scqubits()"), (to_scqubits, "to_scqubits()")):
        hint = f'{name} needs scqubits. Install it with: pip install "quchip[scqubits]"'
        with pytest.raises(ImportError, match=re.escape(hint)):
            call(object())
    with pytest.raises(
        ImportError,
        match=re.escape('to_qutip_qip() needs qutip-qip. Install it with: pip install "quchip[qutip-qip]"\n'),
    ):
        to_qutip_qip(object())


def test_root_name_of_a_missing_extra_raises_the_install_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """A root name whose library is missing raises ImportError with the install line of its extra."""
    import quchip

    monkeypatch.setitem(sys.modules, "qutip", None)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    for name, line in (("simulate", 'quchip.simulate needs QuTiP. Install it with: pip install "quchip[dynamics]"'),
                       ("plot_populations", 'quchip.plot_populations needs Matplotlib. Install it with: '
                                            'pip install "quchip[viz]"')):
        with pytest.raises(ImportError, match=re.escape(line)):
            getattr(quchip, name)
    assert {"simulate", "plot_populations", "to_scqubits"} <= set(dir(quchip))
    with pytest.raises(AttributeError):
        getattr(quchip, "no_such_name")
