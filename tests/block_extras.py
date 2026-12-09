"""Make the optional libraries fail to import, so a test run shows what quchip does without them.

Load this plugin with `python -m pytest -p tests.block_extras`. It runs before pytest reads
conftest.py and the test modules, and it makes an import of each library in BLOCKED raise
ModuleNotFoundError even when the library is installed. importlib.util.find_spec() returns None
for a blocked library, as it does for one that is not installed. The core-only lane of CI uses it
with the modules of core_only.txt.
"""

from __future__ import annotations

import importlib
import sys

import pytest

# The optional libraries of quchip. test_layering.py checks that OPTIONAL_LIBRARIES holds the same names.
BLOCKED = (
    "dynamiqs",
    "equinox",
    "loky",
    "matplotlib",
    "pyvis",
    "qiskit",
    "qiskit_aer",
    "qutip",
    "qutip_qip",
    "scqubits",
    "stim",
)

_loaded = sorted(name for name in BLOCKED if sys.modules.get(name) is not None)
if _loaded:
    raise pytest.UsageError(f"block_extras loaded after these libraries were imported: {_loaded}")

# Python raises ModuleNotFoundError for a name whose sys.modules entry is None, and for its submodules.
for _name in BLOCKED:
    sys.modules[_name] = None  # type: ignore[assignment]


def pytest_configure(config: pytest.Config) -> None:
    """Stop the run when a blocked library still imports."""
    for name in sorted(BLOCKED):
        try:
            importlib.import_module(name)
        except ImportError:
            continue
        raise pytest.UsageError(f"block_extras did not block {name}")


def pytest_report_header(config: pytest.Config) -> str:
    """Name the blocked libraries in the header of the run."""
    return "blocked optional libraries: " + ", ".join(BLOCKED)
