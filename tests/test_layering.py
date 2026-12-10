"""Check the import layering of quchip against the planned package layout.

The package splits into a core, which holds the chip description, its
resolution and the statics, and extras, which hold the solvers, the result
types, the plots and the adapters. This module reads the imports of every
module under quchip/ with ast and applies these rules:

1. A core package imports no extras package and no optional library, at module
   level or inside a function.
2. The description packages (utils, algebra, declarative, devices, control,
   chip) import none of engine, analysis, transformations and inverse_design,
   and engine imports none of the other three.
3. A facade module holds the verbs that a user calls on a chip, a sequence, a
   device or a result. It can import an upper package inside a function, which
   is the exception to rules 1, 2 and 5.
4. No package imports a private name of another package: a name or a module
   that starts with one underscore.
5. Among the extras, backend, results and dynamics import each other, gateset
   also imports those three, viz also imports results, and the qutip-qip
   adapter also imports gateset and the packages under it.
6. A one-release alias is the other exception to rules 1 and 2: a module
   __getattr__ that returns a moved name. layering_aliases.txt lists each one.

An import under TYPE_CHECKING loads nothing, so only rule 4 applies to it.

PACKAGE_OF_TREE and PACKAGE_OF_MODULE give the package that each module
belongs to in the planned layout, so the rules hold before the files move. A
module that splits counts for the package where its file stays.
layering_known.txt lists the violations that exist today. Run this file as a
script to print the counts.
"""

from __future__ import annotations

import ast
import re
import sys
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
KNOWN_FILE = TESTS / "layering_known.txt"
ALIASES_FILE = TESTS / "layering_aliases.txt"
CORE_ONLY_FILE = TESTS / "core_only.txt"
BLOCKER_FILE = TESTS / "block_extras.py"

DESCRIPTION = frozenset({"utils", "algebra", "declarative", "devices", "control", "chip"})
UPPER = frozenset({"engine", "analysis", "transformations", "inverse_design"})
# The root modules and the adapter base belong to the core, and rule 2 does not name them.
ROOT_MODULES = frozenset({"root", "sweep", "simulators", "approximations", "cutoff", "observables", "noise"})
CORE = DESCRIPTION | UPPER | ROOT_MODULES | {"interop"}
# Each extras package with the other extras packages that it can import (rule 5).
EXTRAS: dict[str, frozenset[str]] = {
    "backend": frozenset({"results", "dynamics"}),
    "results": frozenset({"backend", "dynamics"}),
    "dynamics": frozenset({"backend", "results"}),
    "gateset": frozenset({"backend", "results", "dynamics"}),
    "viz": frozenset({"results"}),
    "interop.scqubits": frozenset(),
    "interop.qutip_qip": frozenset({"gateset", "backend", "results", "dynamics"}),
    "interop.stim": frozenset(),
    "interop.qiskit": frozenset(),
}
OPTIONAL_LIBRARIES = frozenset(
    "qutip dynamiqs equinox loky matplotlib pyvis scqubits qutip_qip stim qiskit qiskit_aer".split()
)
FACADES = frozenset(
    {
        "quchip",
        "quchip.chip.chip",
        "quchip.chip.describe",
        "quchip.control.sequence",
        "quchip.devices.base",
        "quchip.results.results",
        "quchip.algebra.context",
        "quchip.gateset.gateset",
    }
)

# A package whose modules all belong to one package of the planned layout.
PACKAGE_OF_TREE = {
    "quchip.utils": "utils",
    "quchip.algebra": "algebra",
    "quchip.declarative": "declarative",
    "quchip.devices": "devices",
    "quchip.control": "control",
    "quchip.transformations": "transformations",
    "quchip.chip.transformations": "transformations",
    "quchip.inverse_design": "inverse_design",
    "quchip.backend": "backend",
    "quchip.results": "results",
    "quchip.dynamics": "dynamics",
    "quchip.gateset": "gateset",
    "quchip.viz": "viz",
    "quchip.interop.scqubits": "interop.scqubits",
    "quchip.interop.qutip_qip": "interop.qutip_qip",
    "quchip.interop.stim": "interop.stim",
    "quchip.interop.qiskit": "interop.qiskit",
}


def _rows(prefix: str, package: str, names: str) -> dict[str, str]:
    """Return one table row per module name, all in one package."""
    return {f"{prefix}.{name}" if name != "__init__" else prefix: package for name in names.split()}


# The modules of chip/, engine/, analysis/ and interop/ are placed one by one,
# because these packages split. A new module there needs a row. The rows also
# hold the modules that later work adds.
PACKAGE_OF_MODULE = {
    "quchip": "root",
    "quchip.sweep": "sweep",
    "quchip.simulators": "simulators",
    "quchip.approximations": "approximations",
    "quchip.cutoff": "cutoff",
    "quchip.observables": "observables",
    "quchip.noise": "noise",
    **_rows(
        "quchip.chip",
        "chip",
        "__init__ chip coupling_base couplings describe effective partition port_network ports serialization states"
        " layouts gates noise gate_level gate_table",
    ),
    **_rows("quchip.chip", "analysis", "analysis sw"),
    **_rows("quchip.chip", "transformations", "retarget"),
    **_rows("quchip.chip", "engine", "observables"),
    **_rows(
        "quchip.engine",
        "engine",
        "__init__ approximations assembly bands basis dressing excitation field_noise frames output_network"
        " pulse_space reference sectors slh solver_hints ir linear_response port_response routes states observables"
        " network local",
    ),
    **_rows(
        "quchip.engine",
        "dynamics",
        "problem sampling monitoring truncation partitioned steady_state sector_stationary conditional_response"
        " field_statistics input_output",
    ),
    **_rows(
        "quchip.analysis",
        "analysis",
        "__init__ cross_resonance dispersive_readout effective_hamiltonian chip_analysis sw",
    ),
    **_rows("quchip.analysis", "dynamics", "vna measurement"),
    **_rows("quchip.interop", "interop", "__init__ base eigenbasis"),
}

KINDS = ("module", "function", "typing")
RULES = ("core-imports-extra", "lower-imports-upper", "extra-imports-extra", "private-name")


@dataclass(frozen=True)
class Import:
    """One imported name: where it is, what it reads and when it runs."""

    importer: str
    module: str  # absolute dotted name of the module that the statement names
    name: str | None  # the name after "import" of a from-import
    kind: str  # "module", "function" or "typing"
    in_module_getattr: bool
    line: int

    @property
    def target(self) -> str:
        """Return the module that the import loads, which is a submodule for "from package import module"."""
        if self.name is not None and f"{self.module}.{self.name}" in quchip_modules():
            return f"{self.module}.{self.name}"
        return self.module


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _literal_import(node: ast.Call) -> str | None:
    """Return the module of import_module("...") or __import__("...") with a literal argument."""
    func = node.func
    called = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
    if called in ("import_module", "__import__") and node.args:
        first = node.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            return first.value
    return None


def imports_in(source: str, module: str, *, is_package: bool = False) -> list[Import]:
    """Return every import of one source text, with relative imports resolved against its module name.

    A module named by a variable, as in import_module(name), is not found.
    """
    package = module if is_package else module.rpartition(".")[0]
    found: list[Import] = []

    def visit(node: ast.AST, kind: str, in_getattr: bool, top: bool) -> None:
        if isinstance(node, ast.Import):
            found.extend(Import(module, alias.name, None, kind, in_getattr, node.lineno) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parent = package.split(".")[: len(package.split(".")) - node.level + 1]
                base = ".".join([*parent, base] if base else parent)
            found.extend(Import(module, base, alias.name, kind, in_getattr, node.lineno) for alias in node.names)
        elif isinstance(node, ast.Call) and (literal := _literal_import(node)) is not None:
            found.append(Import(module, literal, None, kind, in_getattr, node.lineno))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            in_getattr = in_getattr or (top and getattr(node, "name", None) == "__getattr__")
            kind = "function"
        if isinstance(node, ast.If) and kind == "module" and _is_type_checking(node.test):
            for child in node.body:
                visit(child, "typing", in_getattr, False)
            for child in node.orelse:
                visit(child, kind, in_getattr, False)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, kind, in_getattr, isinstance(node, ast.Module))

    visit(ast.parse(source), "module", False, False)
    return found


@lru_cache(maxsize=None)
def quchip_modules() -> dict[str, Path]:
    """Return the path of every module under quchip/, by dotted name."""
    modules = {}
    for path in sorted((ROOT / "quchip").rglob("*.py")):
        parts = path.relative_to(ROOT).with_suffix("").parts
        modules[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return modules


@lru_cache(maxsize=None)
def quchip_imports() -> tuple[Import, ...]:
    """Return the imports of every module under quchip/."""
    return tuple(
        found
        for module, path in quchip_modules().items()
        for found in imports_in(path.read_text(encoding="utf-8"), module, is_package=path.name == "__init__.py")
    )


def package_of(module: str) -> str | None:
    """Return the package of the planned layout that holds a quchip module, or None when no row places it."""
    if module in PACKAGE_OF_MODULE:
        return PACKAGE_OF_MODULE[module]
    parts = module.split(".")
    for end in range(len(parts), 1, -1):
        if (package := PACKAGE_OF_TREE.get(".".join(parts[:end]))) is not None:
            return package
    return None


def is_extra(target: str) -> bool:
    """Return whether a module is an optional library or belongs to an extras package of quchip."""
    if target.split(".")[0] != "quchip":
        return target.split(".")[0] in OPTIONAL_LIBRARIES
    return package_of(target) in EXTRAS


def private_name(found: Import) -> str | None:
    """Return the dotted path of the first private name that an import of quchip reads, or None."""
    parts = found.target.split(".")
    for end, part in enumerate(parts[1:], start=2):
        if part.startswith("_") and not part.endswith("__"):
            return ".".join(parts[:end])
    name = found.name
    if name is not None and found.target == found.module and name.startswith("_") and not name.endswith("__"):
        return f"{found.module}.{name}"
    return None


@lru_cache(maxsize=None)
def aliases() -> tuple[tuple[str, str, str, str], ...]:
    """Return the rows of layering_aliases.txt: old module, name, new module, removal release."""
    rows = []
    for line in _data_lines(ALIASES_FILE):
        old, name, new, removal = line.split()
        rows.append((old, name, new, removal))
    return tuple(rows)


def _data_lines(path: Path) -> list[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line and not line.startswith("#")]


def _excused(found: Import) -> bool:
    """Return whether rule 3 or rule 6 allows an import that rule 1, 2 or 5 forbids."""
    if found.kind == "function" and found.importer in FACADES:
        return True
    return found.in_module_getattr and any(
        found.importer == old and found.module == new and found.name in (None, name) for old, name, new, _ in aliases()
    )


def violations(imports: tuple[Import, ...] | None = None) -> set[str]:
    """Return the forbidden imports as lines of the form "rule kind importer -> imported"."""
    lines = set()
    for found in quchip_imports() if imports is None else imports:
        source = package_of(found.importer)
        in_quchip = found.target.split(".")[0] == "quchip"
        target = package_of(found.target) if in_quchip else None
        if in_quchip and target is None:
            continue  # "import quchip.missing" fails at run time, and the table test covers a real module.
        rule = None
        if found.kind != "typing" and not _excused(found):
            if source in CORE and is_extra(found.target):
                rule = "core-imports-extra"
            elif (source in DESCRIPTION and target in UPPER) or (source == "engine" and target in UPPER - {"engine"}):
                rule = "lower-imports-upper"
            elif source in EXTRAS and target in EXTRAS and target != source and target not in EXTRAS[source]:
                rule = "extra-imports-extra"
        if rule is not None:
            lines.add(f"{rule} {found.kind} {found.importer} -> {found.target}")
        if in_quchip and target != source and (private := private_name(found)) is not None:
            lines.add(f"private-name {found.kind} {found.importer} -> {private}")
    return lines


def _bound_names(module: str) -> set[str]:
    """Return the names that a module binds at module level when it runs."""
    names = set()

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        typing_only = isinstance(node, ast.If) and _is_type_checking(node.test)
        for child in node.orelse if typing_only else ast.iter_child_nodes(node):
            visit(child)

    visit(ast.parse(quchip_modules()[module].read_text(encoding="utf-8")))
    return names


def test_every_module_has_a_package():
    """Every module under quchip/ has a row in the package table, so a new file is placed on purpose."""
    unplaced = [module for module in quchip_modules() if package_of(module) is None]
    assert not unplaced, f"add a row to PACKAGE_OF_MODULE for: {unplaced}"
    split_packages = ("chip", "engine", "analysis", "interop")
    assert all(package_of(f"quchip.{package}.unplaced") is None for package in split_packages)
    packages = set(PACKAGE_OF_TREE.values()) | set(PACKAGE_OF_MODULE.values())
    assert packages == CORE | set(EXTRAS)
    assert FACADES - {"quchip.algebra.context"} <= set(quchip_modules())


def test_imports_follow_the_layering_rules():
    """The forbidden imports under quchip/ are exactly the lines of layering_known.txt."""
    known = _data_lines(KNOWN_FILE)
    assert known == sorted(set(known)), "layering_known.txt must be sorted, with no repeated line"
    line_form = re.compile(rf"({'|'.join(RULES)}) ({'|'.join(KINDS)}) quchip[\w.]* -> [\w.]+")
    assert all(line_form.fullmatch(line) for line in known), "a line is: rule kind importer -> imported"
    found = violations()
    new = sorted(found - set(known))
    gone = sorted(set(known) - found)
    message = ["new forbidden imports (remove them, do not list them):", *new] if new else []
    message += ["these imports are gone, so delete their lines from layering_known.txt:", *gone] if gone else []
    assert not message, "\n".join(message)


def test_aliases_load_their_target_only_on_a_moved_name():
    """Each listed alias is a moved name behind a module __getattr__ that no quchip module reads from its old path."""
    rows = aliases()
    assert list(rows) == sorted(set(rows)), "layering_aliases.txt must be sorted, with no repeated line"
    modules = quchip_modules()
    for old, name, new, removal in rows:
        row = f"{old} {name} {new} {removal}"
        assert re.fullmatch(r"\d+\.\d+(\.\d+)?", removal), f"{row}: the last field is the removal release"
        assert old in modules and new in modules, f"{row}: both modules must exist"
        old_names = _bound_names(old)
        # Python calls a module __getattr__ only for a name that the module does not bind. An import of
        # quchip, or a read of a name that stayed, therefore never reaches the import of the new module.
        assert "__getattr__" in old_names and name not in old_names, f"{row}: the old module must not bind the name"
        assert name in _bound_names(new), f"{row}: the new module does not define the name"
    moved = {(old, name) for old, name, _, _ in rows}
    users = [f"{i.importer}:{i.line}" for i in quchip_imports() if (i.module, i.name) in moved]
    assert not users, f"quchip modules import a moved name from its old path: {users}"


def test_scanner_tells_the_three_kinds_of_import():
    """The scanner resolves relative imports and separates module-level, function-level and typing imports."""
    source = """
from typing import TYPE_CHECKING
import qutip.core as core
from . import sibling
from ..engine.ir import _Private
if TYPE_CHECKING:
    from quchip.results import Result
else:
    import loky
class Model:
    def solve(self):
        from quchip.backend import get_default_backend
        return importlib.import_module("quchip.viz.chip")
def __getattr__(name):
    from quchip.dynamics.problems import SolveProblem
"""
    found = {(i.module, i.name, i.kind, i.in_module_getattr) for i in imports_in(source, "quchip.chip.example")}
    assert found == {
        ("typing", "TYPE_CHECKING", "module", False),
        ("qutip.core", None, "module", False),
        ("quchip.chip", "sibling", "module", False),
        ("quchip.engine.ir", "_Private", "module", False),
        ("quchip.results", "Result", "typing", False),
        ("loky", None, "module", False),
        ("quchip.backend", "get_default_backend", "function", False),
        ("quchip.viz.chip", None, "function", False),
        ("quchip.dynamics.problems", "SolveProblem", "function", True),
    }
    in_package = imports_in("from .chip import Chip", "quchip.chip", is_package=True)
    assert [(i.module, i.name) for i in in_package] == [("quchip.chip.chip", "Chip")]


def test_rules_flag_each_forbidden_import(monkeypatch):
    """Each rule flags its import, and only a facade function or a listed alias can import an upper package."""

    def lines(importer: str, source: str) -> set[str]:
        return violations(tuple(imports_in(source, importer)))

    extra = "from quchip.backend.qutip import QuTiPBackend"
    assert lines("quchip.engine.bands", extra) == {
        "core-imports-extra module quchip.engine.bands -> quchip.backend.qutip"
    }
    assert lines("quchip.sweep", "def f():\n    import qutip") == {"core-imports-extra function quchip.sweep -> qutip"}
    assert lines("quchip.chip.chip", f"def f():\n    {extra}") == set()
    assert lines("quchip.chip.chip", extra) == {"core-imports-extra module quchip.chip.chip -> quchip.backend.qutip"}
    assert lines("quchip.engine.bands", f"from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    {extra}") == set()
    upper = "from quchip.analysis.cross_resonance import analyze_cr_susceptibility"
    assert lines("quchip.devices.qubit", upper) == {
        "lower-imports-upper module quchip.devices.qubit -> quchip.analysis.cross_resonance"
    }
    assert lines("quchip.engine.bands", upper) == {
        "lower-imports-upper module quchip.engine.bands -> quchip.analysis.cross_resonance"
    }
    assert lines("quchip.inverse_design.fit", upper) == set()
    assert lines("quchip.viz.chip", "import quchip.gateset.gateset") == {
        "extra-imports-extra module quchip.viz.chip -> quchip.gateset.gateset"
    }
    assert lines("quchip.gateset.cache", "import quchip.results.results") == set()
    assert lines("quchip.engine.bands", "from quchip.utils.values import _as_float\nfrom ._hidden import x") == {
        "private-name module quchip.engine.bands -> quchip.utils.values._as_float"
    }
    alias = "def __getattr__(name):\n    from quchip.dynamics.problems import SolveProblem"
    flagged = {"core-imports-extra function quchip.engine.ir -> quchip.dynamics.problems"}
    # The example runs against its own alias lists, so that a real row of layering_aliases.txt does not excuse it.
    monkeypatch.setattr(sys.modules[__name__], "aliases", lambda: ())
    assert lines("quchip.engine.ir", alias) == flagged
    row = ("quchip.engine.ir", "SolveProblem", "quchip.dynamics.problems", "0.7.0")
    monkeypatch.setattr(sys.modules[__name__], "aliases", lambda: (row,))
    assert lines("quchip.engine.ir", alias) == set()
    assert lines("quchip.engine.ir", alias.replace("SolveProblem", "simulate")) == flagged
    assert lines("quchip.engine.ir", alias.replace("__getattr__", "build")) == flagged
    assert lines("quchip.results.channel", "if TYPE_CHECKING:\n    from quchip.backend._dims import Dims") == {
        "private-name typing quchip.results.channel -> quchip.backend._dims"
    }


def test_core_only_lane_imports_no_extras():
    """Each test module of the core-only lane exists and imports no extras package and no optional library."""
    listed = _data_lines(CORE_ONLY_FILE)
    assert listed and listed == sorted(set(listed)), "core_only.txt must be sorted, with no repeated line"
    found = []
    for entry in listed:
        path = ROOT / entry
        assert path.is_file() and path.parent.is_relative_to(TESTS), f"{entry}: not a test module"
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        imports = imports_in(path.read_text(encoding="utf-8"), module)
        found += [f"{entry}:{i.line} -> {i.target}" for i in imports if i.kind != "typing" and is_extra(i.target)]
    assert not found, "remove these modules from core_only.txt or move the imports out:\n" + "\n".join(found)


def test_blocker_blocks_the_optional_libraries():
    """block_extras.py blocks exactly the optional libraries, read without importing it, since an import blocks them."""
    tree = ast.parse(BLOCKER_FILE.read_text(encoding="utf-8"))
    values = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "BLOCKED" for t in node.targets)
    ]
    assert len(values) == 1
    assert set(ast.literal_eval(values[0])) == OPTIONAL_LIBRARIES


def report() -> str:
    """Return the counts of the known violations and of the import graph between the packages of today."""

    def today(module: str) -> str:
        return (module.split(".") + ["quchip"])[1]

    out = ["known violations by rule and kind:"]
    counts = Counter(tuple(line.split()[:2]) for line in violations())
    for rule in sorted({rule for rule, _ in counts}):
        by_kind = ", ".join(f"{counts[rule, kind]} {kind}" for kind in KINDS if counts[rule, kind])
        out.append(f"  {rule}: {sum(n for (r, _), n in counts.items() if r == rule)} ({by_kind})")
    internal = [i for i in quchip_imports() if i.target in quchip_modules() and i.target != i.importer]
    levels = (("module level", KINDS[:1]), ("module and function level", KINDS[:2]), ("all three kinds", KINDS))
    for label, kinds in levels:
        edges = {(today(i.importer), today(i.target)) for i in internal if i.kind in kinds}
        pairs = sorted({tuple(sorted(edge)) for edge in edges if edge[0] != edge[1] and edge[::-1] in edges})
        out.append(f"pairs of packages that import each other, {label}: {len(pairs)}")
        out.extend(f"  {a} <-> {b}" for a, b in pairs)
    graph: dict[str, set[str]] = {module: set() for module in quchip_modules()}
    for i in internal:
        if i.kind == "module":
            graph[i.importer].add(i.target)
    out.append(f"modules in an import cycle at module level: {len(_in_cycles(graph))}")
    private = [i for i in internal if today(i.importer) != today(i.target) and private_name(i) is not None]
    by_kind = Counter(i.kind for i in private)
    out.append(f"imports of a private name across the packages of today: {len(private)} " + str(dict(by_kind)))
    return "\n".join(out)


def _in_cycles(graph: dict[str, set[str]]) -> set[str]:
    """Return the nodes that reach themselves along the edges of a graph."""

    def reach(start: str) -> set[str]:
        seen: set[str] = set()
        stack = list(graph[start])
        while stack:
            node = stack.pop()
            if node not in seen:
                seen.add(node)
                stack.extend(graph[node])
        return seen

    return {node for node in graph if node in reach(node)}


if __name__ == "__main__":
    sys.stdout.write(report() + "\n")
