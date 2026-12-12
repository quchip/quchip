"""Saved chips keep their type keys across releases and class moves."""

from __future__ import annotations

import importlib
import importlib.util
import json
import shutil
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from quchip import Chip
from quchip.control.envelopes import Envelope
from quchip.declarative.dynamics import TimeCoefficient
from quchip.devices.base import BaseDevice

pytestmark = pytest.mark.unit

DATA = Path(__file__).parent / "data" / "chips"
RELEASES = ("v0.4.0", "v0.5.0")
CHIP_FILES = ("controls", "circuits", "feedline", "eliminated")
# Keys that an older release wrote and that now load a class saved under a new key.
RENAMED = {"quchip.extensions.envelopes.CosineEnvelope": "quchip.control.envelopes.CosineEnvelope"}
# Classes that moved after 0.5.0: the path in 0.5.0 to the path now. A move keeps the key of a class.
MOVED = {
    "quchip.chip.transformations.eliminate_device._MediatedExchange":
        "quchip.transformations.eliminate_device._MediatedExchange",
}


def _load_writer() -> ModuleType:
    spec = importlib.util.spec_from_file_location("write_chips", DATA / "write_chips.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


writer = _load_writer()


def _renamed(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: RENAMED.get(item, item) if key == "type" else _renamed(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_renamed(item) for item in value]
    return value


def _load_component(data: dict[str, Any]) -> Any:
    root = TimeCoefficient if data["type"] in TimeCoefficient._registry else Envelope
    return root.from_dict(data)


@pytest.mark.parametrize("release", RELEASES)
@pytest.mark.parametrize("name", CHIP_FILES)
def test_saved_chip_loads_and_saves_the_same_dict(release: str, name: str) -> None:
    """A chip saved by an earlier release loads and saves the dict that it was loaded from."""
    data = json.loads((DATA / release / f"{name}.json").read_text())
    assert Chip.from_dict(data).to_dict() == _renamed(data)


@pytest.mark.parametrize("release", RELEASES)
def test_saved_components_load_and_save_the_same_dicts(release: str) -> None:
    """Envelopes and time coefficients saved by an earlier release load and save the same dicts."""
    saved = json.loads((DATA / release / "components.json").read_text())
    assert [_load_component(data).to_dict() for data in saved] == _renamed(saved)


def test_shipped_classes_save_the_same_text_as_the_release() -> None:
    """Every shipped class that a saved chip or component list holds writes the text that 0.5.0 wrote."""
    chips = writer.chips()
    for name in ("controls", "circuits", "feedline"):
        assert writer.dumps(chips[name].to_dict()) == (DATA / "v0.5.0" / f"{name}.json").read_text()
    saved = json.loads((DATA / "v0.5.0" / "eliminated.json").read_text())
    current = chips["eliminated"].to_dict()
    assert [coupling["type"] for coupling in current["couplings"]] == [c["type"] for c in saved["couplings"]]
    components = writer.dumps([component.to_dict() for component in writer.components()])
    assert components == (DATA / "v0.5.0" / "components.json").read_text()


def test_registries_hold_the_keys_of_the_release() -> None:
    """Each registry maps the keys of 0.5.0 to the quchip classes that held them."""
    # Other tests register their own classes, so compare the quchip entries only.
    shipped = {
        root: {key: name for key, name in keys.items() if name.split(".")[0] == "quchip"}
        for root, keys in writer.type_keys().items()
    }
    release = json.loads((DATA / "v0.5.0" / "type_keys.json").read_text())
    expected = {root: {key: MOVED.get(name, name) for key, name in keys.items()} for root, keys in release.items()}
    assert shipped == expected


def test_every_shipped_class_fixes_its_type_key() -> None:
    """Each quchip class in a registry sets type_key, so that a move does not change its saved type."""
    unfixed = [
        f"{cls.__module__}.{cls.__qualname__}"
        for root in writer.ROOTS
        for cls in root._registry.values()
        if cls.__module__.split(".")[0] == "quchip" and cls._fixed_type_key is None
    ]
    assert unfixed == []


_MODE_SOURCE = """
from typing import Any

from quchip.declarative import DeviceModel, Scalar, parameter


class Mode(DeviceModel{keywords}):
    freq: Scalar = parameter(positive=True)

    def local_hamiltonian(self, op: Any, p: Any) -> Any:
        return p.freq * op.n
"""


@pytest.fixture
def module_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Write a device class into a package on the path, and drop it from the registry afterwards."""
    monkeypatch.syspath_prepend(str(tmp_path))
    written: list[str] = []
    registered: list[type] = []

    def place(package: str, keywords: str = "") -> type:
        folder = tmp_path / package
        folder.mkdir()
        (folder / "__init__.py").write_text("")
        (folder / "modes.py").write_text(textwrap.dedent(_MODE_SOURCE.format(keywords=keywords)))
        importlib.invalidate_caches()
        written.append(package)
        cls = importlib.import_module(f"{package}.modes").Mode
        registered.append(cls)
        return cls

    def remove(package: str) -> None:
        shutil.rmtree(tmp_path / package)
        for name in (package, f"{package}.modes"):
            sys.modules.pop(name, None)
        for key, cls in list(BaseDevice._registry.items()):
            if cls.__module__ == f"{package}.modes":
                del BaseDevice._registry[key]

    yield place, remove
    for package in written:
        if (tmp_path / package).exists():
            remove(package)


def _saved_chip(mode_cls: type) -> str:
    mode = mode_cls(freq=5.0, levels=3, label="m")
    return json.dumps(Chip([mode], label="moved").to_dict())


def test_class_with_a_type_key_loads_its_file_after_a_move(module_home: Any) -> None:
    """A device class with type_key loads a chip saved before it moved to another module."""
    place, remove = module_home
    old_cls = place("old_home", ', type_key="lab.Mode"')
    saved = _saved_chip(old_cls)
    remove("old_home")
    new_cls = place("new_home", ', type_key="lab.Mode"')

    chip = Chip.from_dict(json.loads(saved))
    assert type(chip.devices[0]) is new_cls
    assert json.dumps(chip.to_dict()) == saved


def test_type_alias_loads_the_file_of_a_class_that_had_no_key(module_home: Any) -> None:
    """A moved class without a key loads its old file only when it names the old path as an alias."""
    place, remove = module_home
    saved = _saved_chip(place("old_home"))
    assert json.loads(saved)["devices"][0]["type"] == "old_home.modes.Mode"
    remove("old_home")

    place("plain_home")
    with pytest.raises(ValueError, match="Unknown BaseDevice type 'old_home.modes.Mode'"):
        Chip.from_dict(json.loads(saved))

    new_cls = place("new_home", ', type_aliases=("old_home.modes.Mode",)')
    chip = Chip.from_dict(json.loads(saved))
    assert type(chip.devices[0]) is new_cls
    assert chip.to_dict()["devices"][0]["type"] == "new_home.modes.Mode"
