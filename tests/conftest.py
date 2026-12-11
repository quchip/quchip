"""Shared fixtures for the quchip test suite."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

import quchip.backend as backend_module
from quchip.backend import reset_default_backend
from quchip.utils.labeling import reset_label_counters

if TYPE_CHECKING:
    from quchip.backend.qutip import QuTiPBackend


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIZ_FILES = {
    "test_viz_chip_control.py",
    "test_viz_results_device.py",
}


@pytest.fixture(autouse=True)
def _clean_backend_state():
    """Reset module-level backend state after every test for isolation."""
    yield
    reset_default_backend()
    # The default is the shared QuTiP instance, and a test can patch one of its attributes. Drop
    # it, so that the next test gets a new one, as it did when the default was its own instance.
    for backend_class in [cls for cls in backend_module._class_instances if cls.__name__ == "QuTiPBackend"]:
        del backend_module._class_instances[backend_class]


@pytest.fixture(autouse=True)
def _reset_labels():
    """Reset auto-label counters before every test so tests are order-independent."""
    reset_label_counters()
    yield


@pytest.fixture
def backend() -> QuTiPBackend:
    """Return a fresh QuTiPBackend instance for each test."""
    from quchip.backend.qutip import QuTiPBackend

    return QuTiPBackend()


@pytest.fixture
def jax_arrays():
    """Return a minimal backend that hands each matrix over as a JAX array, for extensions under jax.grad."""
    import jax.numpy as jnp

    class JaxArrays:
        @staticmethod
        def from_array(value, *, dims):
            _ = dims
            return jnp.asarray(value)

        @staticmethod
        def to_array(value):
            return jnp.asarray(value)

    return JaxArrays()


@pytest.fixture
def scqubits_mhz():
    """Set scqubits' global energy unit to MHz for one test and restore the previous unit."""
    scqubits = pytest.importorskip("scqubits")
    previous = scqubits.get_units()
    scqubits.set_units("MHz")
    yield
    scqubits.set_units(previous)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Assign one suite to each test, retain the location markers, and run release checks only on request."""
    for item in items:
        suites = {name for name in ("unit", "e2e", "validation", "release") if item.get_closest_marker(name)}
        if len(suites) > 1:
            raise pytest.UsageError(f"Conflicting test suites for {item.nodeid}: {sorted(suites)}")
        if not suites:
            item.add_marker(pytest.mark.e2e)

        rel_path = Path(str(item.fspath)).resolve().relative_to(PROJECT_ROOT)
        filename = rel_path.name

        if "physics_sentinel" in rel_path.parts:
            item.add_marker(pytest.mark.physics_sentinel)
            continue

        if "examples" in rel_path.parts:
            item.add_marker(pytest.mark.examples)
            continue

        if "extended" in rel_path.parts:
            item.add_marker(pytest.mark.extended)
            if filename in VIZ_FILES:
                item.add_marker(pytest.mark.viz)
            continue

        item.add_marker(pytest.mark.core)

    # Release checks run only when a marker expression names them, as in `-m release`.
    if "release" not in config.getoption("markexpr"):
        release_items = [item for item in items if item.get_closest_marker("release")]
        if release_items:
            config.hook.pytest_deselected(items=release_items)
            items[:] = [item for item in items if not item.get_closest_marker("release")]
