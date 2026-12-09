"""Registration and payload dispatch for serializable component families."""

from __future__ import annotations


import pytest

from quchip.utils.registry import Registrable


pytestmark = pytest.mark.unit


def test_unknown_type_lists_registered_choices():
    """An unknown type reports the available registered classes."""
    class Root(Registrable, registry_root=True):
        pass

    class Zeta(Root):
        pass

    class Alpha(Root):
        pass

    with pytest.raises(ValueError) as exc_info:
        Root.from_dict({"type": "nonexistent.Type"})
    message = str(exc_info.value)
    assert Alpha._type_key() in message
    assert Zeta._type_key() in message


def test_type_key_and_aliases_register_one_class():
    """A fixed type key is the saved type, each alias loads the class, and a subclass does not inherit the key."""
    class Root(Registrable, registry_root=True):
        pass

    class Fixed(Root, type_key="lab.Fixed", type_aliases=("lab.OldFixed",)):
        pass

    class Child(Fixed):
        pass

    assert Fixed().to_dict() == {"type": "lab.Fixed"}
    assert type(Root.from_dict({"type": "lab.OldFixed"})) is Fixed
    assert Child._type_key() == f"{__name__}.{Child.__qualname__}"
    assert Root._registry == {"lab.Fixed": Fixed, "lab.OldFixed": Fixed, Child._type_key(): Child}


def test_type_key_keywords_are_checked():
    """A registry root rejects a type key, and a key or an alias must be a non-empty string."""
    with pytest.raises(TypeError, match="cannot set type_key"):
        class BadRoot(Registrable, registry_root=True, type_key="lab.Root"):
            pass

    class Root(Registrable, registry_root=True):
        pass

    with pytest.raises(TypeError, match="type_key"):
        class EmptyKey(Root, type_key=""):
            pass
    with pytest.raises(TypeError, match="type_aliases"):
        class StringAlias(Root, type_aliases="lab.Old"):  # type: ignore[arg-type]
            pass
    assert Root._registry == {}
