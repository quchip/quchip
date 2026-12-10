"""Check parameter descriptions on the supported user-facing Python surface.

Run with the docs extra installed. This checks structure, not scientific
accuracy: units, options, defaults, shapes, and references still need review.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import re
from collections.abc import Iterator
from typing import Any

from sphinx.ext.napoleon import Config
from sphinx.ext.napoleon.docstring import NumpyDocstring


# The API reference shows what a user calls, and this check reads the same
# names. They are the exports of the root and of the user packages, the types
# that public calls return without a re-export, and the quchip base classes of
# all of these. The adapters of an extra are read from their own packages,
# since the root lists them only when their library is installed. docs/conf.py
# builds the reference from reference_names(), so a module that only quchip
# reads has no page there.
PUBLIC_MODULES = (
    "quchip", "quchip.analysis", "quchip.approximations",
    "quchip.chip", "quchip.control", "quchip.declarative", "quchip.devices",
    "quchip.gateset", "quchip.inverse_design",
    "quchip.interop", "quchip.interop.qutip_qip", "quchip.interop.scqubits",
    "quchip.results", "quchip.transformations", "quchip.viz",
)
RETURNED_TYPES = (
    "quchip.sweep.SpectrumSweepResult",
    "quchip.control.batch.BatchAxis",
    "quchip.control.batch.ZippedBatchAxis",
    "quchip.control.batch.PulseHandle",
    "quchip.control.batch.DelayHandle",
    "quchip.control.field.CoherentInput",
    "quchip.engine.excitation.ExcitationStructure",
    "quchip.engine.excitation.ExcitationTerm",
    "quchip.engine.routes.SolveRoute",
    "quchip.engine.ir.ResolvedFrame",
    "quchip.chip.port_network.FieldTerminal",
    "quchip.chip.port_network.SLHComponent",
    "quchip.chip.port_network.IncludedNetwork",
    "quchip.observables.OutputField",
    "quchip.backend.containers.LinearResponseSolverResult",
    "quchip.backend.containers.PreparedStationary",
    "quchip.algebra.array.ArrayOperator",
)
# Names that the reference shows because the docstring of a shown name links
# to them. This check does not read their parameters: each is documented for
# quchip's own use, and the methods of ChipAnalysis leave the parameters to the
# methods of Chip that call them.
LINKED_NAMES = (
    "quchip.analysis.chip_analysis.ChipAnalysis",
    "quchip.algebra.array.ArrayAlgebra",
    "quchip.algebra.containers.EigensystemData",
    "quchip.algebra.protocol.OperatorAlgebra",
    "quchip.analysis.chip_analysis.kerr_entry",
    "quchip.backend.containers.CoherenceResponseSolverResult",
    "quchip.backend.containers.EagerBatch",
    "quchip.backend.containers.SolverResult",
    "quchip.backend.protocol.Backend",
    "quchip.chip.effective.OperatorProjection",
    "quchip.chip.states.normalize_device_state_mapping",
    "quchip.control.batch.axis_metadata",
    "quchip.control.field.ControlEndpoint",
    "quchip.control.ops.CoherentOp",
    "quchip.control.ops.DriveOp",
    "quchip.declarative.dissipation.CollapseContribution",
    "quchip.declarative.expr.ParameterNamespace",
    "quchip.declarative.parameters.constructor_field",
    "quchip.declarative.parameters.parameter_fields",
    "quchip.declarative.signals.SignalNode",
    "quchip.declarative.signals.SignalProgram",
    "quchip.dynamics.observables.build_observable_traces",
    "quchip.dynamics.problems.CoherenceResponseProblem",
    "quchip.dynamics.problems.SolveBatch",
    "quchip.dynamics.problems.SolveProblem",
    "quchip.dynamics.states.LabelTargets",
    "quchip.engine.basis.BasisRecord",
    "quchip.engine.dressing.assign_rowwise_greedy",
    "quchip.engine.dressing.gauge_phases",
    "quchip.engine.dressing.label_eigensystem",
    "quchip.engine.dressing.materialize_dressed_result",
    "quchip.engine.frames.FramePlan",
    "quchip.engine.frames.resolve_frame",
    "quchip.engine.ir.EngineResult",
    "quchip.engine.ir.ResolvedSLH",
    "quchip.engine.pulse_space.PulseSpace",
    "quchip.engine.routes.Workflow",
    "quchip.engine.sectors.SectorModel",
    "quchip.gateset.blocks.ComputationalBlock",
    "quchip.gateset.calibration.error_generator",
    "quchip.gateset.native.ResolvedKnob",
    "quchip.results.receiver.validate_samples",
    "quchip.transformations.active_patch.active_labels",
    "quchip.transformations.eliminate_device.reduce_device",
    "quchip.utils.labeling.LabelKeyedDict",
    "quchip.utils.labeling.bare_label_from_mapping",
    "quchip.utils.labeling.resolve_label",
)
# Modules that the reference shows in full: the constants of the root, and the
# processor of qutip-qip, which the docs build reads through a mocked import.
REFERENCE_EXTRA_MODULES = ("quchip.utils.constants", "quchip.interop.qutip_qip.processor")


def documented_fields(doc: str) -> tuple[set[str], set[str]]:
    """Read nonempty parameter and attribute descriptions using Sphinx's parser."""
    rendered = str(NumpyDocstring(doc, config=Config(napoleon_use_ivar=True)))
    params, attributes = set(), set()
    # Field bodies may wrap onto subsequent indented lines.
    pattern = r"^:(param|ivar) ([^:]+):([^\n]*(?:\n[ \t]+[^\n]*)*)"
    for kind, name, body in re.findall(pattern, rendered, flags=re.MULTILINE):
        if body.strip():
            target = params if kind == "param" else attributes
            target.update(part.strip().lstrip("\\*") for part in name.split(","))
    return params, attributes


def public_objects() -> Iterator[tuple[str, Any]]:
    """Yield exports and explicitly listed returned types, deduplicated by identity."""
    seen = set()
    for module_name in PUBLIC_MODULES:
        module = importlib.import_module(module_name)
        for name in module.__all__:
            obj = getattr(module, name)
            if id(obj) not in seen:
                seen.add(id(obj))
                yield f"{module_name}.{name}", obj
    for path in RETURNED_TYPES:
        module_name, name = path.rsplit(".", 1)
        obj = getattr(importlib.import_module(module_name), name)
        if id(obj) not in seen:
            seen.add(id(obj))
            yield path, obj


def reference_names() -> dict[str, set[str]]:
    """Return the names that the reference shows, by the module that defines each.

    These are the checked objects, the linked types, and the public quchip base
    classes of both, whose pages hold the methods that a subclass inherits.
    """
    linked = [getattr(importlib.import_module(path.rsplit(".", 1)[0]), path.rsplit(".", 1)[1]) for path in LINKED_NAMES]
    names: dict[str, set[str]] = {}
    for obj in [obj for _, obj in public_objects()] + linked:
        if inspect.ismodule(obj):
            names.setdefault(obj.__name__, set())
            continue
        if not (inspect.isclass(obj) or inspect.isfunction(obj)) or not obj.__module__.startswith("quchip"):
            continue
        for item in getattr(obj, "__mro__", (obj,)):
            path = f"{item.__module__}.{item.__qualname__}"
            if path.startswith("quchip") and not any(part.startswith("_") for part in path.split(".")):
                names.setdefault(item.__module__, set()).add(item.__qualname__)
    return names


def reference_modules(names: dict[str, set[str]]) -> set[str]:
    """Return the modules that the reference shows, with the packages that contain them."""
    modules = set(names) | set(REFERENCE_EXTRA_MODULES)
    return {".".join(part[:end]) for part in (m.split(".") for m in modules) for end in range(1, len(part) + 1)}


def check_callable(name: str, obj: Any) -> dict[str, Any] | None:
    """Compare a callable's real signature with its authored descriptions."""
    if inspect.isclass(obj) and getattr(obj, "_is_protocol", False):
        return None  # Protocols describe structural interfaces, not constructors.
    try:
        signature = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    parameters = {
        key: value for key, value in signature.parameters.items()
        if key not in {"self", "cls"} and not key.startswith("_")
    }
    doc = inspect.getdoc(obj) or ""
    documented, attributes = documented_fields(doc)
    if inspect.isclass(obj):
        documented |= attributes
    missing = sorted(set(parameters) - documented)
    accepts_keywords = any(p.kind == p.VAR_KEYWORD for p in parameters.values())
    # Expanded keyword descriptions are valid when **kwargs accepts them.
    extra = sorted(documented - set(parameters)) if not accepts_keywords else []
    if inspect.isclass(obj):
        extra = sorted(set(extra) - attributes)
    if not missing and not extra:
        return None
    return {"name": name, "file": inspect.getsourcefile(obj), "missing": missing, "extra": extra}


def audit() -> tuple[int, list[dict[str, Any]]]:
    """Check public callables and inherited methods once per implementation."""
    issues = []
    checked = 0
    seen_methods = set()
    for name, obj in public_objects():
        if not (inspect.isclass(obj) or inspect.isfunction(obj)):
            continue
        if not getattr(obj, "__module__", "").startswith("quchip"):
            continue  # Re-exported typing aliases do not define quchip callables.
        checked += 1
        issue = check_callable(name, obj)
        if issue:
            issues.append(issue)
        if not inspect.isclass(obj):
            continue
        for member_name, member in inspect.getmembers(obj, inspect.isroutine):
            if member_name.startswith("_") or not getattr(member, "__module__", "").startswith("quchip"):
                continue
            identity = (member.__module__, member.__qualname__)
            if identity in seen_methods:
                continue
            seen_methods.add(identity)
            checked += 1
            issue = check_callable(f"{name}.{member_name}", member)
            if issue:
                issues.append(issue)
    return checked, issues


def main() -> int:
    """Print missing or obsolete entries and fail when any remain."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print the complete report as JSON.")
    parser.add_argument("--path", help="Only report files containing this path fragment.")
    args = parser.parse_args()
    checked, issues = audit()
    if args.path:
        issues = [issue for issue in issues if args.path in (issue["file"] or "")]
    if args.json:
        print(json.dumps({"checked": checked, "issues": issues}, indent=2))
    else:
        for issue in issues:
            print(f"{issue['name']}: missing={issue['missing']}, obsolete={issue['extra']}")
        print(f"{checked} public callables inspected; {len(issues)} with parameter-documentation gaps.")
    return bool(issues)


if __name__ == "__main__":
    raise SystemExit(main())
