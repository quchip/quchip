"""Checks that every name of the public API record in tests/public_api.txt still imports."""

from __future__ import annotations

import ast
import importlib
from collections import defaultdict
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

pytestmark = pytest.mark.unit

RECORD = Path(__file__).with_name("public_api.txt")
DEEP_PATHS = "deep paths"
FIRST_USE = "first-use"
# The module that each extra installs, to tell a missing library from a lost name.
EXTRA_MODULES = {
    "dynamics": "qutip",
    "dynamiqs": "dynamiqs",
    "qutip-qip": "qutip_qip",
    "scqubits": "scqubits",
    "viz": "matplotlib",
}
ROOT_SOURCE = Path(__file__).resolve().parents[1] / "quchip" / "__init__.py"


@dataclass(frozen=True)
class Entry:
    """One line of the record."""

    section: str
    name: str
    first_use: bool
    extra: str | None
    line: int

    @property
    def path(self) -> str:
        """The full dotted path of the entry."""
        return self.name if self.section == DEEP_PATHS else f"{self.section}.{self.name}"


def read_record() -> list[Entry]:
    """Parse the record into entries, rejecting unknown tags and repeated names."""
    entries: list[Entry] = []
    section = None
    seen: set[str] = set()
    for number, raw in enumerate(RECORD.read_text().splitlines(), start=1):
        text = raw.split("#", 1)[0].strip()
        if not text:
            continue
        if text.startswith("[") and text.endswith("]"):
            section = text[1:-1]
            continue
        assert section is not None, f"public_api.txt:{number}: a name before the first section"
        name, *tags = text.split()
        extra = None
        for tag in tags:
            if tag.startswith("extra="):
                extra = tag.removeprefix("extra=")
                assert extra in EXTRA_MODULES, f"public_api.txt:{number}: unknown extra {extra!r}"
            else:
                assert tag == FIRST_USE, f"public_api.txt:{number}: unknown tag {tag!r}"
        deep_first_use = section == DEEP_PATHS and FIRST_USE in tags
        assert not deep_first_use, f"public_api.txt:{number}: a deep path takes no first-use tag"
        entry = Entry(section, name, FIRST_USE in tags, extra, number)
        assert entry.path not in seen, f"public_api.txt:{number}: {entry.path} is recorded twice"
        seen.add(entry.path)
        entries.append(entry)
    return entries


ENTRIES = read_record()
MODULES = sorted({entry.section for entry in ENTRIES} - {DEEP_PATHS})


def extra_missing(entry: Entry) -> bool:
    """Whether the optional library that the entry needs is absent from this install."""
    return entry.extra is not None and find_spec(EXTRA_MODULES[entry.extra]) is None


def resolve(path: str) -> Any:
    """Follow a dotted path from the root, preferring an attribute to a submodule of the same name."""
    parts = path.split(".")
    value: Any = importlib.import_module(parts[0])
    for depth, part in enumerate(parts[1:], start=2):
        # A package attribute can shadow a submodule, as quchip.analysis.effective_hamiltonian does.
        value = getattr(value, part) if hasattr(value, part) else importlib.import_module(".".join(parts[:depth]))
    return value


def import_section(module_name: str) -> ModuleType | None:
    """Import a recorded module, or return None when it fails because the extra of each of its names is missing."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        if all(extra_missing(entry) for entry in ENTRIES if entry.section == module_name):
            return None
        raise


def test_each_recorded_module_exports_exactly_its_recorded_names():
    """The __all__ of the root and of each public subpackage matches the record, with no repeats.

    A name whose extra is missing is left out of __all__, so that a star import works on every install.
    """
    problems = []
    for module_name in MODULES:
        module = import_section(module_name)
        if module is None:
            continue
        exported = list(module.__all__)
        section = [entry for entry in ENTRIES if entry.section == module_name]
        recorded = {entry.name for entry in section}
        available = {entry.name for entry in section if not extra_missing(entry)}
        repeated = sorted({name for name in exported if exported.count(name) > 1})
        problems += [f"{module_name}: {name} is repeated in __all__" for name in repeated]
        unrecorded = sorted(set(exported) - recorded)
        problems += [f"[{module_name}] {name} is exported but not recorded" for name in unrecorded]
        lost = sorted(available - set(exported))
        problems += [f"[{module_name}] {name} is recorded but no longer exported" for name in lost]
    assert not problems, "\n".join(problems)


def test_first_use_tags_match_how_each_module_binds_its_names():
    """A name tagged first-use is resolved by a module __getattr__; every other name is bound at import."""
    problems = []
    for entry in ENTRIES:
        if entry.section == DEEP_PATHS:
            continue
        module = import_section(entry.section)
        if module is None or entry.name not in module.__all__:
            continue  # The export check reports it.
        bound = entry.name in vars(module)
        if entry.first_use and bound:
            problems.append(f"public_api.txt:{entry.line}: {entry.path} is bound at import, drop first-use")
        if not entry.first_use and not bound:
            problems.append(f"public_api.txt:{entry.line}: {entry.path} resolves on first use, add first-use")
    assert not problems, "\n".join(problems)


def test_every_recorded_name_resolves_and_one_name_means_one_object():
    """Each recorded path imports, and every path with the same final name gives the same object."""
    problems = []
    objects: dict[str, dict[str, Any]] = defaultdict(dict)
    for entry in ENTRIES:
        try:
            value = resolve(entry.path)
        except ImportError:
            if extra_missing(entry):
                continue  # Checked as far as this install allows.
            problems.append(f"public_api.txt:{entry.line}: {entry.path} does not import")
            continue
        except AttributeError:
            problems.append(f"public_api.txt:{entry.line}: {entry.path} does not exist")
            continue
        objects[entry.path.rsplit(".", 1)[-1]][entry.path] = value
    for name, by_path in sorted(objects.items()):
        if len({id(value) for value in by_path.values()}) > 1:
            problems.append(f"{name} names different objects at {', '.join(sorted(by_path))}")
    assert not problems, "\n".join(problems)


def _root_imports() -> dict[str, str]:
    """Return each name that quchip/__init__.py imports with from-import, at run time or for type checkers."""
    sources: dict[str, str] = {}
    tree = ast.parse(ROOT_SOURCE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("quchip"):
            for alias in node.names:
                sources[alias.asname or alias.name] = node.module
    return sources


def test_each_root_name_is_the_object_that_the_root_imports():
    """Each recorded root name, bound at import or on first use, is the object of the module that the root names."""
    import quchip

    sources = _root_imports()
    problems = []
    for entry in ENTRIES:
        if entry.section != "quchip" or entry.name == "__version__" or extra_missing(entry):
            continue
        if entry.name in vars(quchip) and entry.name not in sources:
            continue  # Defined in the root module itself, such as enable_compilation_cache.
        if entry.name not in sources:
            problems.append(f"{entry.name}: the root imports it from no module")
            continue
        if getattr(quchip, entry.name) is not getattr(importlib.import_module(sources[entry.name]), entry.name):
            problems.append(f"{entry.name}: not the object of {sources[entry.name]}")
    assert not problems, "\n".join(problems)


def test_first_use_names_match_the_type_checking_imports_and_dir():
    """The first-use table, the imports for type checkers and dir() of the root hold the same names of the extras."""
    import quchip

    type_checking: dict[str, str] = {}
    for node in ast.parse(ROOT_SOURCE.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            for statement in node.body:
                assert isinstance(statement, ast.ImportFrom) and statement.module
                type_checking.update({alias.name: statement.module for alias in statement.names})
    table = {name: module for name, (module, _) in quchip._SOURCES.items()}
    assert table == type_checking
    assert set(table) <= set(dir(quchip))
    recorded = {entry.name: entry.extra for entry in ENTRIES if entry.section == "quchip" and entry.first_use}
    assert {name: extra for name, (_, extra) in quchip._SOURCES.items()} == recorded
