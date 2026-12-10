"""Checks that every name of the public API record in tests/public_api.txt still imports."""

from __future__ import annotations

import importlib
import warnings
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
EXTRA_MODULES = {"dynamiqs": "dynamiqs", "qutip-qip": "qutip_qip", "scqubits": "scqubits", "viz": "pyvis"}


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
        # A package attribute can shadow a submodule, as quchip.analysis.effective_hamiltonian does. A moved name
        # warns at its old path, which the tests of each alias check.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            value = getattr(value, part) if hasattr(value, part) else importlib.import_module(".".join(parts[:depth]))
    return value


def test_each_recorded_module_exports_exactly_its_recorded_names():
    """The __all__ of the root and of each public subpackage matches the record, with no repeats."""
    problems = []
    for module_name in MODULES:
        module = importlib.import_module(module_name)
        exported = list(module.__all__)
        recorded = {entry.name for entry in ENTRIES if entry.section == module_name}
        repeated = sorted({name for name in exported if exported.count(name) > 1})
        problems += [f"{module_name}: {name} is repeated in __all__" for name in repeated]
        unrecorded = sorted(set(exported) - recorded)
        problems += [f"[{module_name}] {name} is exported but not recorded" for name in unrecorded]
        lost = sorted(recorded - set(exported))
        problems += [f"[{module_name}] {name} is recorded but no longer exported" for name in lost]
    assert not problems, "\n".join(problems)


def test_first_use_tags_match_how_each_module_binds_its_names():
    """A name tagged first-use is resolved by a module __getattr__; every other name is bound at import."""
    problems = []
    for entry in ENTRIES:
        if entry.section == DEEP_PATHS:
            continue
        module: ModuleType = importlib.import_module(entry.section)
        if entry.name not in module.__all__:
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
