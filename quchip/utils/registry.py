"""Subclass registration and serialization dispatch.

The definition ``class BaseThing(Registrable, registry_root=True)`` makes a
registry for that family. The registry excludes registry roots and abstract
classes. A concrete subclass registers under its type key, which
``to_dict`` writes and ``from_dict`` reads. The class keyword ``type_key``
fixes that key, so that a class can move to another module and still load its
saved files. Without it, the key is ``module.qualname``. The class keyword
``type_aliases`` adds former keys that also load the class.

``to_dict`` supplies the ``type`` tag. A registry root's ``from_dict`` finds
the concrete class and passes it the serialized data and all extra arguments.
Concrete classes implement ``from_dict`` or ``_from_dict_payload``. The default
``_from_dict_payload`` returns ``cls()``.
"""

from __future__ import annotations

from typing import Any, ClassVar


def _is_abstract(cls: type) -> bool:
    """Check for abstract methods before ``ABCMeta`` sets ``__abstractmethods__``.

    Registration runs inside ``__init_subclass__``, before that attribute exists.
    Inspect the most-derived definition of each abstract name in the MRO.
    """
    abstract_names = {
        name
        for klass in cls.__mro__
        for name, value in vars(klass).items()
        if getattr(value, "__isabstractmethod__", False)
    }
    for name in abstract_names:
        for klass in cls.__mro__:
            if name in vars(klass):
                if getattr(vars(klass)[name], "__isabstractmethod__", False):
                    return True
                break
    return False


class Registrable:
    """Mixin that owns a subclass registry and the shared (de)serialization rules."""

    #: Per-root mapping ``fully-qualified-name -> concrete subclass``. Installed
    #: fresh on each registry root; inherited (shared) by every subclass below it.
    _registry: ClassVar[dict[str, type["Registrable"]]]
    #: The class that declared the registry (``registry_root=True``). Used by
    #: :meth:`from_dict` to tell the dispatching root from a concrete leaf.
    _registry_root: ClassVar[type["Registrable"]]
    #: Key from the class keyword ``type_key``. Each class sets its own, so a
    #: subclass never inherits the key of its parent.
    _fixed_type_key: ClassVar[str | None] = None
    #: Former keys from the class keyword ``type_aliases``.
    _type_aliases: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(
        cls,
        *,
        registry_root: bool = False,
        type_key: str | None = None,
        type_aliases: tuple[str, ...] = (),
        **kwargs: Any,
    ) -> None:
        """Register *cls*, or start a new registry when *registry_root* is set.

        ``registry_root=True`` installs a new :attr:`_registry` on *cls* and
        excludes *cls* from that registry. Otherwise, a concrete subclass
        registers under its key (:meth:`_type_key`) and under each of
        *type_aliases*. Abstract subclasses are skipped.
        """
        super().__init_subclass__(**kwargs)
        if registry_root:
            if type_key is not None or type_aliases:
                raise TypeError(f"Registry root {cls.__qualname__} cannot set type_key or type_aliases.")
            cls._registry = {}
            cls._registry_root = cls
            return
        if type_key is not None and (not isinstance(type_key, str) or not type_key):
            raise TypeError(f"type_key of {cls.__qualname__} must be a non-empty string, got {type_key!r}.")
        if isinstance(type_aliases, str) or not all(isinstance(key, str) and key for key in type_aliases):
            raise TypeError(
                f"type_aliases of {cls.__qualname__} must be a tuple of non-empty strings, got {type_aliases!r}."
            )
        cls._fixed_type_key = type_key
        cls._type_aliases = tuple(type_aliases)
        # Abstract subclasses can't be instantiated → never serialized → skip.
        if _is_abstract(cls):
            return
        for key in (cls._type_key(), *cls._type_aliases):
            cls._registry[key] = cls

    @classmethod
    def _type_key(cls) -> str:
        """Return the registry key of *cls*, which is its serialization ``type``."""
        return cls._fixed_type_key or f"{cls.__module__}.{cls.__qualname__}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the type tag, and subclasses add their own fields."""
        return {"type": type(self)._type_key()}

    @classmethod
    def from_dict(cls, data: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        r"""Reconstruct the object from the output of :meth:`to_dict`.

        On the registry root, dispatch to the concrete subclass that
        ``data["type"]`` names, and send ``*args`` / ``**kwargs`` to it. On a
        concrete subclass, use :meth:`_from_dict_payload`. Concrete subclasses
        that serialize their own fields override this method directly.

        Parameters
        ----------
        data : dict
            Serialized definition that contains the type key.
        *args : object
            Additional positional arguments for reconstruction, for example coupling endpoints.
        **kwargs : object
            Keyword arguments for reconstruction that the registered class accepts.
        """
        if cls is cls._registry_root:
            type_key = str(data["type"])
            try:
                target_cls = cls._registry[type_key]
            except KeyError:
                raise ValueError(
                    f"Unknown {cls.__name__} type {type_key!r}. "
                    f"Registered types: {sorted(cls._registry)}"
                ) from None
            return target_cls.from_dict(data, *args, **kwargs)
        return cls._from_dict_payload(data, *args, **kwargs)

    @classmethod
    def _from_dict_payload(cls, data: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        """Reconstruct a concrete instance (default: parameter-less ``cls()``)."""
        return cls()
